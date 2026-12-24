"""Bounded one-hop citation discovery with auditable edges, never name inference."""
from __future__ import annotations

import logging
import json
import math
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import requests

from .author_watch import candidate_from_openalex, work_key
from .http_utils import DeferredRequest, request_with_retry

logger = logging.getLogger(__name__)


def wid(value):
    value = (value or "").rsplit("/", 1)[-1]
    return value if re.fullmatch(r"W\d+", value) else ""


def reference_ids(item):
    return {wid(x) for x in item.get("referenced_works", []) if wid(x)}


def evidence(item):
    return {"id": wid(item.get("id")), "title": item.get("display_name") or "Untitled",
            "url": item.get("doi") or item.get("id")}


def merge_candidates(works):
    """Merge provenance BEFORE DOI deduplication can discard a discovery route."""
    works = list(works)
    # The same AMiner paper can have a DOI in search but omit it in recommendation.
    aliases = {}
    for work in works:
        if work.extra.get("aminer_id") and work.doi:
            aliases.setdefault(work.extra["aminer_id"], set()).add(work_key(work))
    merged = {}
    def source_metadata(work):
        return {work.source: {"title": work.title, "doi": work.doi,
                "published": work.published.isoformat() if work.published else None,
                "year": work.extra.get("publication_year"), "venue": work.venue}}
    for work in works:
        ids = aliases.get(work.extra.get("aminer_id"), set())
        if not work.doi and len(ids) == 1:
            work = work.model_copy(update={"doi": next(iter(ids))})
        key = work_key(work)
        if key not in merged:
            saved = work.model_copy(deep=True)
            saved.extra.setdefault("provenance", [{"provider": work.source}])
            saved.extra.setdefault("external_ids", {work.source: work.identifier})
            saved.extra.setdefault("source_metrics", {work.source: dict(work.metrics)})
            saved.extra.setdefault("source_metadata", source_metadata(work))
            merged[key] = saved
            continue
        old = merged[key]
        extra = {**work.extra, **old.extra}
        for field in (
            "cites_seeds", "referenced_by", "co_cited_by_library", "cites_recent_library",
            "watched_authors", "provenance", "aminer_author_ids", "aminer_org_ids", "issns",
        ):
            rows = old.extra.get(field, []) + work.extra.get(field, [])
            if field == "provenance" and not work.extra.get(field):
                rows.append({"provider": work.source})
            extra[field] = list({json.dumps(row, sort_keys=True, ensure_ascii=False, default=str): row for row in rows}.values())
        extra["external_ids"] = {**work.extra.get("external_ids", {work.source: work.identifier}),
                                 **old.extra.get("external_ids", {old.source: old.identifier})}
        extra["source_metrics"] = {**work.extra.get("source_metrics", {work.source: dict(work.metrics)}),
                                   **old.extra.get("source_metrics", {old.source: dict(old.metrics)})}
        extra["source_metadata"] = {**work.extra.get("source_metadata", source_metadata(work)),
                                     **old.extra.get("source_metadata", source_metadata(old))}
        extra["aminer_facets"] = sorted(set(old.extra.get("aminer_facets", [])) | set(work.extra.get("aminer_facets", [])))
        extra["is_retracted"] = bool(old.extra.get("is_retracted") or work.extra.get("is_retracted"))
        extra["referenced_works"] = sorted(set(old.extra.get("referenced_works", [])) |
                                           set(work.extra.get("referenced_works", [])))
        extra["semantic_facets"] = sorted(set(old.extra.get("semantic_facets", [])) | set(work.extra.get("semantic_facets", [])))
        updates = {"authors": old.authors or work.authors, "venue": old.venue or work.venue,
                   "doi": old.doi or work.doi, "metrics": {**work.metrics, **old.metrics}}
        fields = dict(old.extra.get("field_sources", {}))
        use_abstract = work.abstract and (not old.abstract or (old.extra.get("abstract_is_partial")
                                                             and not work.extra.get("abstract_is_partial")))
        if use_abstract:
            updates["abstract"] = work.abstract
            extra["abstract_is_partial"] = bool(work.extra.get("abstract_is_partial"))
            extra["abstract_source"] = work.extra.get("abstract_source", work.source)
            fields["abstract"] = extra["abstract_source"]
        old_precision = old.extra.get("date_precision", "day")
        new_precision = work.extra.get("date_precision", "day")
        if old.published:
            extra["date_precision"] = old_precision
        extra["publication_year"] = old.extra.get("publication_year") or work.extra.get("publication_year")
        if work.published and (not old.published or (old_precision != "day" and new_precision == "day")):
            updates["published"] = work.published
            extra["date_precision"] = new_precision
            fields["published"] = work.source
        if extra.get("co_cited_by_library"):
            extra["co_citation_count"] = len(extra["co_cited_by_library"])
        extra["field_sources"] = fields
        merged[key] = old.model_copy(update={**updates, "extra": extra})
    return list(merged.values())


class CitationDiscovery:
    def __init__(self, settings, session):
        self.settings, self.session = settings, session
        self.config = settings.citation_watch
        self.requests = 0
        self.warnings = []
        self.seed_records = {}
        self.deferred = False
        self.incomplete = False

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)
            logger.warning(message)

    def query(self, filter_value, *, sort=None, max_pages=1):
        cursor = "*"
        seen = set()
        for page in range(max_pages):
            if self.deferred:
                break
            if self.requests >= self.config.max_requests:
                self.warn("引文扩展已达到本轮请求上限，覆盖不完整。")
                break
            params = {"filter": filter_value, "per-page": 100, "cursor": cursor,
                      "mailto": self.settings.sources.openalex.mailto,
                      "select": "id,doi,display_name,type,is_retracted,publication_date,referenced_works,abstract_inverted_index,authorships,primary_location,cited_by_count"}
            if sort:
                params["sort"] = sort
            self.requests += 1
            time.sleep(self.settings.sources.request_interval_seconds)
            try:
                data = request_with_retry(self.session, "GET", "https://api.openalex.org/works",
                                          params=params, timeout=30, attempts=2,
                                          logger=logger, context="Citation discovery").json()
                if (not isinstance(data, dict) or not isinstance(data.get("results"), list)
                        or not isinstance(data.get("meta", {}), dict)):
                    raise ValueError("Invalid OpenAlex citation response")
            except DeferredRequest:
                self.incomplete = True
                self.deferred = True
                self.warn("OpenAlex 引文通道暂缓，本期保留已获取的结果。")
                break
            except (requests.RequestException, ValueError):
                self.incomplete = True
                self.warn("部分引文 API 请求失败，本轮引文覆盖不完整；常规检索仍继续。")
                break
            rows = data.get("results", [])
            yield from (row for row in rows if isinstance(row, dict))
            meta = data.get("meta") or {}
            total = meta.get("count", 0)
            if len(rows) < 100 or (total and (page + 1) * 100 >= total):
                break
            nxt = meta.get("next_cursor")
            if page + 1 == max_pages or not nxt or nxt in seen:
                self.warn("部分引文查询触及分页上限或游标缺失，覆盖不完整。")
                break
            seen.add(cursor)
            cursor = nxt

    def resolve(self, ids, field="openalex"):
        result = []
        ids = list(dict.fromkeys(ids))
        for offset in range(0, len(ids), 20):
            result.extend(self.query(f"{field}:" + "|".join(ids[offset:offset + 20])))
        return result

    def fetch(self, dynamic_works=(), *, library_items=()):
        if not self.config.enabled:
            return []
        configured = {s.openalex_id for s in self.config.seeds}
        records = self.resolve(sorted(configured)) if configured else []
        valid = [r for r in records if candidate_from_openalex(r) is not None]
        self.seed_records = {wid(r.get("id")): r for r in valid if wid(r.get("id")) in configured}
        if configured - self.seed_records.keys():
            self.warn("部分种子未解析或已撤稿，已跳过这些种子，未将缺失结果视为零引用。")
        now = datetime.now(timezone.utc)
        since = now - timedelta(days=self.settings.sources.window_days)
        found = []
        seed_ids = sorted(self.seed_records)
        for offset in range(0, len(seed_ids), 6):
            group = seed_ids[offset:offset + 6]
            filt = (f"cites:{'|'.join(group)},from_publication_date:{since.date().isoformat()},"
                    f"to_publication_date:{now.date().isoformat()}")
            for raw in self.query(filt, sort="publication_date:desc", max_pages=self.config.max_pages):
                work = candidate_from_openalex(raw)
                matches = reference_ids(raw) & self.seed_records.keys()
                if work is None or not matches or not work.published or not since <= work.published <= now:
                    continue
                work.extra.update(discovery_route="citation_watch", referenced_works=sorted(reference_ids(raw)),
                                  cites_seeds=[evidence(self.seed_records[k]) for k in sorted(matches)])
                found.append(work)

        # Recent high-ranked candidates supply fresh reference lists, not unrestricted recursion.
        dois = ["https://doi.org/" + work_key(w) for w in dynamic_works if w.doi]
        parents = dict(self.seed_records)
        for raw in self.resolve(dois[:self.config.dynamic_seed_count], "doi") if dois else []:
            if candidate_from_openalex(raw) is not None:
                parents[wid(raw.get("id"))] = raw
        cited_by = defaultdict(list)
        for raw in parents.values():
            for ref in reference_ids(raw):
                if ref not in parents:
                    cited_by[ref].append(evidence(raw))
        # Shared references first; weekly rotation avoids permanently starving the long tail.
        ordered = sorted(cited_by, key=lambda key: (-len(cited_by[key]), key))
        cap = self.config.max_reference_candidates
        if len(ordered) > cap:
            self.warn("经典补漏候选超过上限：优先共享参考文献，其余按周轮换，非穷尽回溯。")
            priority = ordered[:cap // 2]
            tail = ordered[cap // 2:]
            start = (now.date().toordinal() // 7 * (cap - len(priority))) % len(tail)
            ordered = priority + (tail[start:] + tail[:start])[:cap - len(priority)]
        for raw in self.resolve(ordered):
            work = candidate_from_openalex(raw)
            ident = wid(raw.get("id"))
            if work is None or ident not in cited_by or not work.published or work.published > now:
                continue
            work.extra.update(discovery_route="citation_watch", referenced_by=cited_by[ident],
                              referenced_works=sorted(reference_ids(raw)))
            found.append(work)

        if library_items and getattr(self.config, "co_citation_bridge_enabled", True):
            found.extend(self._discover_library_bridges(library_items, now, since))

        logger.info("Citation discovery: %d seeds, %d parents, %d candidates, %d queries",
                    len(self.seed_records), len(parents), len(found), self.requests)
        return self.annotate(merge_candidates(found))

    def _discover_library_bridges(self, library_items, now: datetime, since: datetime) -> list:
        """ResearchRabbit/Inciteful-style 2-hop co-citation bridges over recent Zotero additions."""
        from .lineage import _norm_title_key, norm_doi
        from .utils import iso_to_datetime

        lib_list = list(library_items)
        if not lib_list:
            return []
        known_dois = {norm_doi(it.doi) for it in lib_list if getattr(it, "doi", None) and norm_doi(it.doi)}
        known_titles = {_norm_title_key(it.title) for it in lib_list if _norm_title_key(getattr(it, "title", ""))}
        cutoff = now - timedelta(days=int(getattr(self.config, "co_citation_recent_days", 180)))
        core_cols = set(getattr(self.settings.zotero.local, "core_collection_keys", None) or ())

        recent_seeds = []
        for it in lib_list:
            d = norm_doi(getattr(it, "doi", None))
            if not d or "|" in d or "," in d or not re.fullmatch(r"10\.\d{4,9}/\S+", d):
                continue
            added_raw = (getattr(it, "raw", None) or {}).get("data", {}).get("dateAdded")
            try:
                added_dt = iso_to_datetime(str(added_raw)) if added_raw else None
            except (ValueError, TypeError):
                added_dt = None
            if not added_dt:
                continue
            if added_dt.tzinfo is None:
                added_dt = added_dt.replace(tzinfo=timezone.utc)
            if added_dt < cutoff:
                continue
            is_core = int(bool(core_cols and (set(getattr(it, "collections", None) or ()) & core_cols)))
            recent_seeds.append(((is_core, added_dt.timestamp()), d, it))

        if len(recent_seeds) < int(getattr(self.config, "co_citation_min_shared", 3)):
            return []
        recent_seeds.sort(key=lambda row: row[0], reverse=True)
        max_seeds = int(getattr(self.config, "co_citation_max_library_seeds", 80))
        seed_dois = ["https://doi.org/" + d for _, d, _ in recent_seeds[:max_seeds]]

        seed_raws = []
        for offset in range(0, len(seed_dois), 40):
            if self.requests >= self.config.max_requests:
                break
            chunk = seed_dois[offset:offset + 40]
            seed_raws.extend(self.query("doi:" + "|".join(chunk)))

        lib_records = {}
        for raw in seed_raws:
            ident = wid(raw.get("id"))
            if ident:
                lib_records[ident] = raw
        if not lib_records:
            return []

        min_shared = int(getattr(self.config, "co_citation_min_shared", 3))
        co_cited: dict[str, list] = defaultdict(list)
        for lib_wid, raw in lib_records.items():
            ev = evidence(raw)
            for ref in reference_ids(raw):
                if ref not in lib_records and ref not in self.seed_records:
                    co_cited[ref].append(ev)

        bridge_ids = [
            ref for ref, citers in sorted(co_cited.items(), key=lambda kv: (-len(kv[1]), kv[0]))
            if len(citers) >= min_shared
        ][:25]

        bridges = []
        if bridge_ids and self.requests < self.config.max_requests:
            for raw in self.resolve(bridge_ids):
                work = candidate_from_openalex(raw)
                ident = wid(raw.get("id"))
                if work is None or ident not in co_cited or not work.published or work.published > now:
                    continue
                if norm_doi(work.doi) in known_dois or _norm_title_key(work.title) in known_titles:
                    continue
                citers = co_cited[ident]
                work.extra.update(
                    discovery_route="co_citation_bridge",
                    co_cited_by_library=citers,
                    co_citation_count=len(citers),
                    referenced_by=citers,
                    referenced_works=sorted(reference_ids(raw)),
                )
                bridges.append(work)

        # Forward co-citing bridge: recent papers citing >= 2 of the top recent library works.
        top_lib_ids = list(lib_records.keys())[:18]
        for offset in range(0, len(top_lib_ids), 6):
            if self.requests >= self.config.max_requests:
                break
            group = top_lib_ids[offset:offset + 6]
            filt = (f"cites:{'|'.join(group)},from_publication_date:{since.date().isoformat()},"
                    f"to_publication_date:{now.date().isoformat()}")
            for raw in self.query(filt, sort="publication_date:desc", max_pages=1):
                work = candidate_from_openalex(raw)
                matches = reference_ids(raw) & lib_records.keys()
                if work is None or len(matches) < 2 or not work.published or not since <= work.published <= now:
                    continue
                if norm_doi(work.doi) in known_dois:
                    continue
                cited_ev = [evidence(lib_records[k]) for k in sorted(matches)]
                work.extra.update(
                    discovery_route="co_citation_bridge",
                    cites_recent_library=cited_ev,
                    cites_seeds=[*(work.extra.get("cites_seeds") or []), *cited_ev],
                    referenced_works=sorted(reference_ids(raw)),
                )
                bridges.append(work)

        logger.info("Co-citation bridge discovery: %d recent library seeds -> %d bridge candidates",
                    len(lib_records), len(bridges))
        return bridges

    def annotate(self, works):
        result = []
        for work in works:
            extra = dict(work.extra)
            refs = {wid(x) for x in extra.get("referenced_works", []) if wid(x)}
            direct = refs & self.seed_records.keys()
            if direct:
                extra["cites_seeds"] = [evidence(self.seed_records[k]) for k in sorted(direct)]
            best = None
            for seed in self.seed_records.values():
                seed_refs = reference_ids(seed)
                shared = refs & seed_refs
                if len(shared) < 2:
                    continue
                score = len(shared) / math.sqrt(len(refs) * len(seed_refs))
                if best is None or score > best["score"]:
                    best = {"seed": evidence(seed), "count": len(shared), "score": score,
                            "reference_ids": sorted(shared)[:5]}
            if best:
                extra["bibliographic_coupling"] = best
            result.append(work.model_copy(update={"extra": extra}))
        return result


def citation_strength(extra):
    direct = bool(
        extra.get("cites_seeds")
        or extra.get("referenced_by")
        or extra.get("co_cited_by_library")
        or extra.get("cites_recent_library")
    )
    coupling = min(1.0, max(0.0, extra.get("bibliographic_coupling", {}).get("score", 0)))
    return min(1.0, (2 / 3 if direct else 0) + coupling / 3)


def recommendation_reasons(work):
    """Deterministic evidence, not an LLM-invented explanation or quality guarantee."""
    rows = []
    nearest = work.extra.get("nearest_library_work")
    if nearest:
        rows.append(f"库内相似论文：{nearest['title']}（相似度 {work.similarity:.3f}）")
    co_lib = work.extra.get("co_cited_by_library") or []
    co_lib_ids = {src.get("id") or src.get("title") for src in co_lib if isinstance(src, dict)}
    if co_lib:
        titles = "；".join(src["title"] for src in co_lib[:3])
        rows.append(f"共被引桥梁（被近半年新入库 {len(co_lib)} 篇文献共同引用）：{titles}")
    cites_lib = work.extra.get("cites_recent_library") or []
    cites_lib_ids = {src.get("id") or src.get("title") for src in cites_lib if isinstance(src, dict)}
    if cites_lib:
        titles = "；".join(src["title"] for src in cites_lib[:3])
        rows.append(f"前沿共施引桥梁（同时引用近半年新入库 {len(cites_lib)} 篇文献）：{titles}")
    for source in [s for s in work.extra.get("cites_seeds", []) if (s.get("id") or s.get("title")) not in cites_lib_ids][:3]:
        rows.append(f"引用重点论文：{source['title']} [{source['url']}]")
    for source in [s for s in work.extra.get("referenced_by", []) if (s.get("id") or s.get("title")) not in co_lib_ids][:3]:
        rows.append(f"被相关论文引用：{source['title']} [{source['url']}]")
    coupling = work.extra.get("bibliographic_coupling")
    if coupling:
        rows.append(f"与《{coupling['seed']['title']}》共享 {coupling['count']} 篇参考文献；归一化重合度 {coupling['score']:.3f}")
        rows.append("共享参考文献示例：" + ", ".join("https://openalex.org/" + k for k in coupling["reference_ids"]))
    return rows
