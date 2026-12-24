"""Transparent research facets, explicit feedback, diagnostics and opt-in proposals."""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from itertools import combinations
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Literal

from .utils import iso_to_datetime

from .author_watch import work_key
from .topic_matching import matches_any

logger = logging.getLogger(__name__)
RATINGS = {"direct": 1.0, "transferable": 0.8, "mechanism": 0.6, "irrelevant": -1.0}
RATING_NAMES = {"direct": "直接有用", "transferable": "方法可迁移", "mechanism": "机制参考", "irrelevant": "不相关",
                "later": "稍后看", "reading": "阅读中", "read": "已读", "reset": "撤销反馈"}


def normalize_doi(value):
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", (value or "").strip(), flags=re.I).casefold()


class FeedbackEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doi: str = ""
    work_id: str = ""
    rating: Literal["direct", "transferable", "mechanism", "irrelevant", "read", "later", "reading", "reset"]
    facets: list[str] = Field(default_factory=list, max_length=20)
    scope: str = ""
    reason: Literal["", "off_topic", "wrong_material", "wrong_conditions", "already_known", "metadata_error", "useful_method"] = ""
    applicability: Literal["auto", "approve", "hold"] = "auto"
    origin: Literal["explicit", "implicit"] = "explicit"

    @field_validator("doi")
    @classmethod
    def doi_valid(cls, value):
        value = normalize_doi(value)
        if not value:
            return ""
        if not re.fullmatch(r"10\.\d{4,9}/[^\s\"<>]+", value) or len(value) > 250:
            raise ValueError("Feedback requires a valid DOI")
        return value

    @field_validator("work_id")
    @classmethod
    def work_id_valid(cls, value):
        value = value.strip().casefold()
        if value and not re.fullmatch(r"aminer:[a-z0-9_-]{1,128}", value):
            raise ValueError("work_id must be a namespaced AMiner ID")
        return value

    @model_validator(mode="after")
    def identity_required(self):
        if not self.doi and not self.work_id:
            raise ValueError("Feedback requires a DOI or AMiner work_id")
        if self.applicability == "approve" and self.rating not in {"direct", "transferable", "mechanism"}:
            raise ValueError("Applicability approval requires a positive rating")
        return self


def facet_ids(work, config):
    """Every research direction the text actually evidences -- a multi-label answer.

    Directions are not mutually exclusive: TC4 is a material object, temperature is a
    loading condition, ductile fracture is a phenomenon, inverse identification is a
    method. One paper legitimately carries several, and a paper only has to sit on part
    of the research chain to be worth reading -- a good paper on parameter inversion,
    damage regularisation or a yield criterion qualifies on its own.

    `requires` makes a facet a conjunction where an OR over terms is too loose to state
    a fact; see ResearchFacet.requires.
    """
    text = work.title + " " + (work.abstract or "")
    return [f.id for f in config.facets
            if matches_any(text, f.terms)
            and (not f.requires or matches_any(text, f.requires))]


def feedback_key(entry):
    return (entry.doi or entry.work_id) + ("#" + entry.scope if entry.scope else "")


def work_feedback_ids(work):
    ids = [normalize_doi(work.doi)] if work.doi else []
    aminer_id = work.extra.get("aminer_id")
    if aminer_id and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", str(aminer_id)):
        ids.append("aminer:" + str(aminer_id).casefold())
    elif re.fullmatch(r"aminer:[a-zA-Z0-9_-]{1,128}", work.identifier or ""):
        ids.append(work.identifier.casefold())
    return ids


def load_feedback(base_dir, config, saved=()):
    """Only repository owner's explicit JSON feedback is accepted, never issue instructions."""
    entries = {feedback_key(entry): entry for entry in (FeedbackEntry.model_validate(row) for row in saved)}
    issues_path = Path(base_dir) / "data" / "feedback-issues.json"
    allowed = {f.id for f in config.facets}
    if issues_path.exists():
        pages = json.loads(issues_path.read_text(encoding="utf-8"))
        issues = [issue for page in pages for issue in page] if pages and isinstance(pages[0], list) else pages
        for issue in sorted(issues, key=lambda i: i.get("updated_at", "")):
            if not config.feedback_owner or issue.get("pull_request") or issue.get("user", {}).get("login", "").casefold() != config.feedback_owner.casefold():
                continue
            match = re.search(r"<!-- zotwatch-feedback-v[12] -->\s*```json\s*(.*?)\s*```", issue.get("body") or "", re.S)
            if not match:
                continue
            try:
                entry = FeedbackEntry.model_validate_json(match.group(1))
                if not set(entry.facets) <= allowed or (entry.scope and entry.scope not in allowed):
                    raise ValueError("Unknown feedback facet")
                entries.pop(feedback_key(entry), None)
                entries[feedback_key(entry)] = entry
            except ValueError:
                logger.warning("Ignored malformed feedback in issue #%s", issue.get("number"))
    path = Path(base_dir) / "config" / "feedback.yaml"
    if path.exists():
        for row in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("entries", []):
            entry = FeedbackEntry.model_validate(row)
            if not set(entry.facets) <= allowed or (entry.scope and entry.scope not in allowed):
                raise ValueError("Unknown facet in local feedback configuration")
            entries.pop(feedback_key(entry), None)
            entries[feedback_key(entry)] = entry  # Explicit local configuration takes precedence.
    return list(entries.values())


def implicit_zotero_feedback(library_items, sent_history, config, existing_entries=()):
    """Infer positive ('direct') feedback when a previously delivered DOI is later saved to Zotero.

    Explicit feedback always takes precedence, and only items carrying a Zotero dateAdded on or
    after the delivery date qualify so pre-existing library items cannot fabricate votes.
    """
    if not isinstance(sent_history, dict) or not sent_history:
        return []
    explicit_dois = {normalize_doi(e.doi) for e in (existing_entries or ()) if getattr(e, "doi", "")}
    allowed = {f.id for f in config.facets}
    inferred = []
    for item in library_items:
        doi = normalize_doi(getattr(item, "doi", None))
        if not doi or doi in explicit_dois:
            continue
        sent_raw = sent_history.get("work:" + doi)
        if not sent_raw:
            continue
        added_raw = (getattr(item, "raw", None) or {}).get("data", {}).get("dateAdded")
        if not added_raw:
            continue
        try:
            sent_dt = iso_to_datetime(str(sent_raw))
            added_dt = iso_to_datetime(str(added_raw))
        except (ValueError, TypeError):
            continue
        if not sent_dt or not added_dt:
            continue
        if sent_dt.tzinfo is None:
            sent_dt = sent_dt.replace(tzinfo=timezone.utc)
        if added_dt.tzinfo is None:
            added_dt = added_dt.replace(tzinfo=timezone.utc)
        if added_dt < sent_dt - timedelta(days=1):
            continue
        facets = [f for f in facet_ids(item, config) if f in allowed][:20]
        try:
            inferred.append(FeedbackEntry(doi=doi, rating="direct", facets=facets, reason="useful_method", origin="implicit"))
            explicit_dois.add(doi)
        except ValueError:
            continue
    return inferred


def save_feedback(base_dir, entry, config):
    entry = FeedbackEntry.model_validate(entry)
    if not set(entry.facets) <= {f.id for f in config.facets} or (entry.scope and entry.scope not in {f.id for f in config.facets}):
        raise ValueError("Unknown feedback facet")
    path = Path(base_dir) / "config" / "feedback.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {"entries": []}
    entries = [r for r in data.get("entries", []) if feedback_key(FeedbackEntry.model_validate(r)) != feedback_key(entry)]
    path.write_text(yaml.safe_dump({"entries": [*entries, entry.model_dump()]}, allow_unicode=True, sort_keys=False), encoding="utf-8")


class FeedbackModel:
    def __init__(self, entries, config):
        entries = list(entries)
        pairs = defaultdict(set)
        for entry in entries:
            if entry.doi and entry.work_id:
                pairs[entry.work_id].add(entry.doi)
        self.aliases = {key: next(iter(dois)) for key, dois in pairs.items() if len(dois) == 1}
        self.entries = {}
        for entry in entries:
            if not entry.doi and entry.work_id in self.aliases:
                entry = entry.model_copy(update={"doi": self.aliases[entry.work_id]})
            fkey = feedback_key(entry)
            existing = self.entries.get(fkey)
            if existing and getattr(existing, "origin", "explicit") == "explicit" and getattr(entry, "origin", "explicit") == "implicit":
                continue
            self.entries[fkey] = entry
        self.config = config
        explicit_votes = defaultdict(list)
        implicit_votes = defaultdict(list)
        for entry in self.entries.values():
            if entry.rating not in RATINGS:
                continue
            if RATINGS[entry.rating] < 0:
                continue
            if entry.reason in {"wrong_material", "wrong_conditions", "metadata_error", "already_known"}:
                continue  # Retrieval/data errors do not mean disinterest in the whole research direction.
            target_votes = implicit_votes if getattr(entry, "origin", "explicit") == "implicit" else explicit_votes
            for facet in ({entry.scope} if entry.scope else set(entry.facets)):
                target_votes[facet].append(RATINGS[entry.rating])
        # Explicit clicks keep absolute pseudo-count smoothing; implicit Zotero saves (when opted in)
        # are strictly mean-centered across all configured facets so they never inflate scores globally.
        exp_prefs = {f: sum(v) / (len(v) + 2) for f, v in explicit_votes.items()}
        imp_prefs: dict[str, float] = {}
        if implicit_votes:
            all_facet_ids = [f.id for f in getattr(config, "facets", [])] or list(implicit_votes.keys())
            raw_imp = {f: sum(implicit_votes.get(f, ())) / (len(implicit_votes.get(f, ())) + 4) for f in all_facet_ids}
            mean_imp = sum(raw_imp.values()) / max(len(raw_imp), 1)
            imp_prefs = {f: raw_imp[f] - mean_imp for f in all_facet_ids if abs(raw_imp[f] - mean_imp) > 1e-9}
        self.explicit_preferences = exp_prefs
        self.implicit_preferences = imp_prefs
        merged_keys = set(exp_prefs) | set(imp_prefs)
        self.preferences = {k: max(-1.0, min(1.0, exp_prefs.get(k, 0.0) + imp_prefs.get(k, 0.0))) for k in merged_keys}

    def entry_for(self, doi, scope=""):
        doi = normalize_doi(doi)
        return self.entries.get(doi + "#" + scope) or self.entries.get(doi)

    def entry_for_work(self, work, scope=""):
        ids = work_feedback_ids(work)
        for suffix in (["#" + scope, ""] if scope else [""]):
            for ident in ids:
                entry = self.entries.get(self.aliases.get(ident, ident) + suffix)
                if entry and (not entry.doi or not work.doi or entry.doi == normalize_doi(work.doi)):
                    return entry
        return None

    def reason_summary(self):
        counts = defaultdict(lambda: defaultdict(int))
        for entry in self.entries.values():
            if getattr(entry, "origin", "explicit") != "explicit":
                continue
            if entry.rating == "reset" or not entry.reason:
                continue
            for facet in ([entry.scope] if entry.scope else entry.facets or ["unscoped"]):
                counts[facet][entry.reason] += 1
        return {facet: dict(reasons) for facet, reasons in counts.items()}

    def is_positive(self, doi):
        return any(
            getattr(e, "origin", "explicit") == "explicit"
            and e.doi == normalize_doi(doi)
            and e.rating in {"direct", "transferable", "mechanism"}
            for e in self.entries.values()
        )

    def apply(self, works, thresholds):
        result = []
        for work in works:
            facets = facet_ids(work, self.config)
            primary = work.extra.get("primary_problem") or next(iter(facets), "")
            entry = self.entry_for_work(work, primary)
            global_entry = self.entry_for_work(work)
            has_explicit_entry = bool(entry and getattr(entry, "origin", "explicit") == "explicit")
            has_explicit_global = bool(global_entry and getattr(global_entry, "origin", "explicit") == "explicit")
            has_explicit_pref = primary in getattr(self, "explicit_preferences", {})

            exp_pref = self.explicit_preferences.get(primary, 0.0)
            if has_explicit_entry and entry.rating in RATINGS and (not entry.facets or primary in entry.facets or entry.scope == primary):
                exp_pref = (exp_pref + RATINGS[entry.rating]) / 2
            exp_delta = max(-1.0, min(1.0, exp_pref)) * self.config.feedback_max_adjustment
            exp_score = max(0.0, min(1.0, work.score + exp_delta))

            pref = self.preferences.get(primary, 0.0)
            if has_explicit_entry and entry.rating in RATINGS and (not entry.facets or primary in entry.facets or entry.scope == primary):
                pref = (pref + RATINGS[entry.rating]) / 2
            delta = max(-1.0, min(1.0, pref)) * self.config.feedback_max_adjustment
            score = max(0.0, min(1.0, work.score + delta))
            # Per 2026-10-05 policy: implicit relative adjustments only reorder within a band;
            # label transitions depend strictly on explicit-only score.
            if has_explicit_entry or has_explicit_pref:
                label = "must_read" if exp_score >= thresholds.must_read else "consider" if exp_score >= thresholds.consider else "ignore"
            else:
                label = work.label
            suppressed = bool(has_explicit_global and global_entry.rating != "reset" and
                              (global_entry.rating == "irrelevant" or global_entry.applicability == "hold"))
            if work.extra.get("semantic_gate_failed") or suppressed:
                label = "ignore"
            extra = {**work.extra, "research_facets": facets, "feedback_adjustment": delta,
                     "feedback_reason": entry.reason if has_explicit_entry and entry.rating != "reset" else "",
                     "feedback_applicability": entry.applicability if has_explicit_entry and entry.rating != "reset"
                         and (not entry.scope or entry.scope in facets) else "auto",
                     "feedback_read": bool(has_explicit_global and global_entry.rating == "read"),
                     "feedback_suppressed": suppressed,
                     "reading_state": global_entry.rating if has_explicit_global and global_entry.rating in {"later", "reading", "read"} else ""}
            result.append(work.model_copy(update={"score": score, "label": label, "extra": extra}))
        return sorted(result, key=lambda w: w.score, reverse=True)


def feedback_delivery_candidates(works):
    """Common delivery gate; publication corrections/retractions bypass this lane."""
    return [work for work in works if not work.extra.get("feedback_read")
            and not work.extra.get("feedback_suppressed")]


def feedback_links(work, config):
    ids = work_feedback_ids(work)
    if not ids or not config.feedback_repository:
        return []
    identity = {"doi": normalize_doi(work.doi)} if work.doi else {"work_id": ids[0]}
    if work.doi and len(ids) > 1:
        identity["work_id"] = ids[1]
    marker = "v2" if "work_id" in identity else "v1"
    links = []
    for rating, name in RATING_NAMES.items():
        payload = {**identity, "rating": rating, "facets": facet_ids(work, config)}
        body = "<!-- zotwatch-feedback-" + marker + " -->\n```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```\n公开反馈，请勿填写私人笔记。"
        query = urlencode({"title": "[ZotWatch feedback] " + name + " " + work.title[:90], "body": body})
        links.append({"name": name, "url": f"https://github.com/{config.feedback_repository}/issues/new?{query}"})
    for facet in [f for f in config.facets if f.id in facet_ids(work, config)][:2]:
        for rating in ("direct", "irrelevant", "reset"):
            payload = {**identity, "rating": rating, "scope": facet.id, "facets": [facet.id]}
            body = "<!-- zotwatch-feedback-" + marker + " -->\n```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```"
            query = urlencode({"title": "[ZotWatch feedback] " + facet.name + " " + RATING_NAMES[rating], "body": body})
            links.append({"name": facet.name + "：" + RATING_NAMES[rating], "url": f"https://github.com/{config.feedback_repository}/issues/new?{query}"})
    for name, rating, reason, decision in [("材料不符", "irrelevant", "wrong_material", "auto"),
        ("工况不符", "irrelevant", "wrong_conditions", "auto"),
        ("确认方法可迁移", "transferable", "useful_method", "approve"),
        ("暂缓自动推荐", "later", "", "hold")]:
        payload = {**identity, "rating": rating, "facets": facet_ids(work, config), "reason": reason, "applicability": decision}
        body = "<!-- zotwatch-feedback-v2 -->\n```json\n" + json.dumps(payload, ensure_ascii=False) + "\n```\n公开反馈，请勿填写私人笔记。"
        query = urlencode({"title": "[ZotWatch feedback] " + name + " " + work.title[:90], "body": body})
        links.append({"name": name, "url": f"https://github.com/{config.feedback_repository}/issues/new?{query}"})
    return links


class RetrievalWarnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        if record.name.startswith(("src.fetch_new", "src.discovery_health", "src.entity_tracking", "src.source_paging", "src.ingest_zotero_api", "src.author_watch", "src.citation_watch", "src.aminer", "src.score_rank")):
            # Avoid copying raw URLs, API parameters or credentials into a public report.
            text = record.getMessage().lower()
            if "retrying" in text:
                return  # A transient retry alone is not evidence of incomplete coverage.
            kind = "检索分页/候选数量达到上限" if any(k in text for k in ("cap", "上限", "pagination")) else "检索或同步出现故障/不完整响应"
            message = record.name + ": " + kind
            if message not in self.messages:
                self.messages.append(message)


def coverage_report(config, stages, warnings, state):
    counts = {stage: {f.id: 0 for f in config.facets} for stage in stages}
    for stage, works in stages.items():
        for work in {work_key(w): w for w in works}.values():
            for facet in facet_ids(work, config):
                counts[stage][facet] += 1
    previous = state.get("coverage", {})
    today = datetime.now(timezone.utc).date().isoformat()
    current, rows = {}, []
    for facet in config.facets:
        numbers = {stage: count[facet.id] for stage, count in counts.items()}
        old = previous.get(facet.id, {})
        zero = 0 if numbers.get("delivered") else old.get("zero_runs", 0) + int(old.get("date") != today)
        current[facet.id] = {"date": today, "zero_runs": zero}
        if warnings:
            status = "覆盖不完整，不能据此判断无新文献"
        elif not numbers.get("topic"):
            status = "有抓取命中但未通过主题筛选，建议复核" if numbers.get("raw") else "本轮候选集无命中（非全网无文献）"
        elif not numbers.get("dedup"):
            status = "命中文献已在库中或属于重复项"
        elif not numbers.get("delivered"):
            status = "有候选，受评分/日期/历史/反馈/名额限制"
        else:
            status = "本轮有推送"
        rows.append({"facet": facet.name, **numbers, "zero_runs": zero, "status": status})
    state["coverage"] = current
    return rows


def propose_tracking(works, config, settings, state, feedback):
    """Accumulate distinct papers per stable author ID; no automatic registry mutation."""
    observations = state.setdefault("research_observations", {})
    for work in works:
        if work.label == "ignore" or work.similarity < settings.citation_watch.min_similarity:
            continue
        entry = feedback.entry_for(work.doi, work.extra.get("primary_problem", ""))
        if entry and entry.rating == "irrelevant":
            continue
        rows = work.extra.get("openalex_authorships", [])
        if len(rows) > 30:
            continue
        key = work_key(work)
        prior = observations.get(key, {})
        observations[key] = {"title": work.title, "doi": work.doi, "url": work.url,
                             "openalex_id": work.identifier if re.search(r"(?:^|/)W\d+$", work.identifier) else "",
                             "authors": rows or prior.get("authors", []), "score": work.score,
                             "facets": facet_ids(work, config), "approved": bool(entry and entry.rating in {"direct", "transferable", "mechanism"}),
                             "seen": datetime.now(timezone.utc).isoformat()}
    # Bound state growth; retain the latest 500 distinct papers, not repeated-run counts.
    observations = dict(sorted(observations.items(), key=lambda kv: kv[1].get("seen", ""), reverse=True)[:500])
    state["research_observations"] = observations
    watched = {aid for a in settings.author_watch.authors if a.enabled for aid in a.openalex_ids}
    authors = defaultdict(list)
    for key, row in observations.items():
        entry = feedback.entries.get(normalize_doi(row.get("doi")))
        if entry and entry.rating == "irrelevant":
            continue
        for author in row["authors"]:
            aid = author.get("author_id", "")
            if re.fullmatch(r"A\d+", aid) and aid not in watched:
                authors[aid].append({"key": key, **row, "identity": author})
    # When an author was first observed, so a candidate can be reported as newly
    # emerging rather than merely accumulated over many issues.
    first_seen = state.setdefault("author_first_seen", {})
    now_iso = datetime.now(timezone.utc).isoformat()
    proposals = []
    for aid, papers in authors.items():
        papers = list({p["key"]: p for p in papers}.values())
        first_seen.setdefault(aid, now_iso)
        if len(papers) >= config.proposal_min_papers:
            since = iso_to_datetime(first_seen.get(aid)) or datetime.now(timezone.utc)
            age_days = max((datetime.now(timezone.utc) - since).days, 0)
            proposals.append({"kind": "作者候选", "id": aid, "name": papers[0]["identity"].get("name") or aid,
                              "papers": [{"title": p["title"], "url": p["url"], "doi": p["doi"]} for p in papers[:3]],
                              "count": len(papers), "age_days": age_days, "is_new": age_days <= 45,
                              "affiliation": papers[0]["identity"].get("affiliation", ""),
                              "facets": sorted({f for p in papers for f in p.get("facets", [])}),
                              "reason": "多篇不同的高相关论文；身份、机构和研究延续性仍待确认"})
    # Keep the ledger bounded alongside the observations it describes.
    if len(first_seen) > 2000:
        state["author_first_seen"] = dict(sorted(first_seen.items(), key=lambda kv: kv[1], reverse=True)[:2000])
    existing = {s.openalex_id for s in settings.citation_watch.seeds}
    for key, row in observations.items():
        entry = feedback.entries.get(normalize_doi(row.get("doi")))
        approved = feedback.is_positive(row.get("doi"))
        ident = row["openalex_id"].rsplit("/", 1)[-1]
        if approved and ident and ident not in existing:
            proposals.append({"kind": "种子候选", "id": ident, "name": row["title"], "count": 1,
                              "papers": [{"title": row["title"], "url": row["url"], "doi": row["doi"]}],
                              "reason": "你已明确标记有用；确认后才加入固定引文追踪"})
    proposals.sort(key=lambda p: (p["kind"] == "种子候选", p["count"]), reverse=True)
    return proposals[:config.proposal_limit]


def collaboration_groups(state, settings):
    groups = defaultdict(dict)
    names = {}
    watched = {aid for author in settings.author_watch.authors if author.enabled for aid in author.openalex_ids}
    for key, row in state.get("research_observations", {}).items():
        authors = {a.get("author_id"): a for a in row.get("authors", []) if re.fullmatch(r"A\d+", a.get("author_id", ""))}
        if len(authors) > 12:
            continue
        names.update({aid: a.get("name") or aid for aid, a in authors.items()})
        for pair in combinations(sorted(authors), 2):
            if set(pair) & watched:
                groups[pair][key] = {"title": row["title"], "url": row.get("url")}
    result = [{"ids": list(pair), "names": [names[a] for a in pair], "count": len(papers),
               "papers": list(papers.values())[:3], "new_collaborator": bool(set(pair) - watched)}
              for pair, papers in groups.items() if len(papers) >= 2]
    return sorted(result, key=lambda r: (-r["count"], r["ids"]))[:5]
