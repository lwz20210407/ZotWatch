from __future__ import annotations

import html
import json
import logging
import re
import time
from pathlib import Path
from typing import Iterable, List, Tuple
from urllib.parse import quote

import requests

from .fetch_new import _looks_like_metric_spam
from .lineage import norm_doi
from .method_compare import safe_url
from .models import CandidateWork, RankedWork
from .research_features import facet_ids
from .settings import Settings
from .topic_matching import canonical_venue_name, research_priority

logger = logging.getLogger(__name__)

DOI_URL_RE = re.compile(r"^https?://(dx\.)?doi\.org/", re.IGNORECASE)
TAG_RE = re.compile(r"<[^>]+>")
VALID_DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s\"<>]+$")
MIN_ABSTRACT_CHARS = 80
MAX_ABSTRACT_CACHE = 2000
S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
EPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"


def _clean_abstract_text(raw: object) -> str:
    text = html.unescape(TAG_RE.sub(" ", str(raw or "")))
    text = re.sub(r"^\s*(?:abstract|summary)\s*[:.\-—]?\s*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return "" if _looks_like_metric_spam(text) else text


def _load_abstract_cache(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_abstract_cache(path: Path | None, cache: dict) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if len(cache) > MAX_ABSTRACT_CACHE:
            ordered = sorted(
                cache.items(),
                key=lambda kv: float((kv[1] or {}).get("ts", 0.0)) if isinstance(kv[1], dict) else 0.0,
                reverse=True,
            )[:MAX_ABSTRACT_CACHE]
            cache = dict(ordered)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.debug("Could not save free-abstract cache: %s", exc)


def _priority_tuple(work: CandidateWork, settings: Settings, tracked_venues: set[str]) -> Tuple[int, int, int]:
    watched = int(bool(work.extra.get("watched_authors") or work.extra.get("watched_entities") or work.extra.get("cites_seeds")))
    _, mult = research_priority(work, settings.scoring)
    in_venue = int(canonical_venue_name(work.venue) in tracked_venues) if work.venue else 0
    facets = len(facet_ids(work, settings.research)) if settings.research.enabled else 0
    return (watched, int(mult >= 1.0) + in_venue, facets)


def _s2_batch_recover(session: requests.Session, dois: List[str], timeout: float = 15.0) -> tuple[dict[str, dict], set[str]]:
    """Query Semantic Scholar's free batch endpoint for exact DOI matches.

    Returns `(recovered_map, checked_dois)` where `checked_dois` records chunks that
    actually received HTTP 200 so transient 429/cooldowns never poison negative cache.
    """
    recovered: dict[str, dict] = {}
    checked: set[str] = set()
    for start in range(0, len(dois), 100):
        chunk = dois[start:start + 100]
        try:
            resp = session.post(
                S2_BATCH_URL,
                params={"fields": "title,abstract,externalIds,openAccessPdf"},
                json={"ids": [f"DOI:{d}" for d in chunk]},
                timeout=timeout,
            )
            if resp.status_code != 200:
                logger.debug("Semantic Scholar batch returned HTTP %s", resp.status_code)
                break
            rows = resp.json()
            if not isinstance(rows, list):
                break
        except (requests.RequestException, ValueError) as exc:
            logger.debug("Semantic Scholar batch recovery unavailable: %s", exc)
            break
        checked.update(chunk)
        for requested_doi, row in zip(chunk, rows):
            if not isinstance(row, dict):
                continue
            ext = row.get("externalIds") or {}
            returned_doi = norm_doi(ext.get("DOI")) if isinstance(ext, dict) else ""
            if returned_doi and returned_doi != requested_doi:
                continue
            abstract = _clean_abstract_text(row.get("abstract"))
            oa_raw = ((row.get("openAccessPdf") or {}).get("url") or "") if isinstance(row.get("openAccessPdf"), dict) else ""
            oa_pdf = oa_raw if (isinstance(oa_raw, str) and safe_url(oa_raw)) else ""
            if len(abstract) >= MIN_ABSTRACT_CHARS or oa_pdf:
                recovered[requested_doi] = {
                    "abstract": abstract if len(abstract) >= MIN_ABSTRACT_CHARS else "",
                    "source": "Semantic Scholar",
                    "oa_pdf_url": oa_pdf,
                }
    return recovered, checked


def _openalex_batch_recover(session: requests.Session, dois: List[str], settings: Settings) -> dict[str, str]:
    recovered: dict[str, str] = {}
    usable = [d for d in dois if "|" not in d and "," not in d]
    for start in range(0, len(usable), 40):
        chunk = usable[start:start + 40]
        params = {
            "filter": "doi:" + "|".join("https://doi.org/" + d for d in chunk),
            "per-page": len(chunk),
            "select": "doi,abstract_inverted_index",
            "mailto": settings.sources.openalex.mailto,
        }
        try:
            resp = session.get("https://api.openalex.org/works", params=params, timeout=15)
            if resp.status_code != 200:
                break
            results = (resp.json() or {}).get("results") or []
        except Exception as exc:
            logger.debug("OpenAlex batch abstract lookup skipped: %s", exc)
            break
        for item in results:
            if not isinstance(item, dict):
                continue
            d = norm_doi(item.get("doi"))
            ab = _clean_abstract_text(_extract_openalex_abstract(item))
            if d and len(ab) >= MIN_ABSTRACT_CHARS:
                recovered[d] = ab
    return recovered


def _europepmc_recover(session: requests.Session, dois: List[str], max_items: int = 12) -> dict[str, str]:
    recovered: dict[str, str] = {}
    for doi in dois[:max_items]:
        try:
            resp = session.get(
                EPMC_SEARCH_URL,
                params={"query": f'DOI:"{doi}"', "resultType": "core", "format": "json", "pageSize": 1},
                timeout=8,
            )
            if resp.status_code != 200:
                break
            results = (((resp.json() or {}).get("resultList") or {}).get("result")) or []
        except (requests.RequestException, ValueError):
            break
        for item in results:
            if not isinstance(item, dict):
                continue
            if norm_doi(item.get("doi")) != doi:
                continue
            ab = _clean_abstract_text(item.get("abstractText"))
            if len(ab) >= MIN_ABSTRACT_CHARS:
                recovered[doi] = ab
                break
    return recovered


def recover_missing_abstracts(
    works: Iterable[CandidateWork],
    settings: Settings,
    *,
    session: requests.Session | None = None,
    cache_path: Path | str | None = None,
    limit: int | None = None,
) -> tuple[list[CandidateWork], dict]:
    """Recover missing abstracts BEFORE embedding/ranking using free multi-source APIs.

    Elsevier and Springer papers frequently arrive from Crossref/OpenAlex with empty
    abstracts, causing vector similarity and method comparison to judge them on titles
    alone. Only exact DOI matches are accepted; any network failure leaves the candidate
    list intact.
    """
    items = list(works)
    cap = settings.research.pre_rank_abstract_limit if limit is None else int(limit)
    stats = {"missing_with_doi": 0, "cache_hits": 0, "queried": 0, "filled": 0, "by_source": {}}
    if not items or cap <= 0 or not getattr(settings.research, "pre_rank_abstract_recovery", True):
        return items, stats

    http = session or requests.Session()
    http.headers.setdefault("User-Agent", "ZotWatcher/0.1 metadata enrichment")
    cpath = Path(cache_path) if cache_path else None
    cache = _load_abstract_cache(cpath)
    now = time.time()
    tracked_venues = {
        canonical_venue_name(v)
        for v in [*(settings.sources.tracked_venues or []), *(settings.scoring.whitelist_venues or [])]
        if canonical_venue_name(v)
    }

    bare_indices: list[tuple[Tuple[int, int, int], int, str]] = []
    updates_by_idx: dict[int, tuple[str, str, str]] = {}
    for idx, work in enumerate(items):
        if len((work.abstract or "").strip()) >= MIN_ABSTRACT_CHARS:
            continue
        doi = norm_doi(work.doi)
        if not doi or not VALID_DOI_RE.match(doi):
            continue
        stats["missing_with_doi"] += 1
        cached = cache.get(doi)
        if isinstance(cached, dict):
            age = now - float(cached.get("ts") or 0.0)
            cached_ab = str(cached.get("abstract") or "")
            if len(cached_ab) >= MIN_ABSTRACT_CHARS and age <= 60 * 86400:
                updates_by_idx[idx] = (cached_ab, str(cached.get("source") or "cache"), str(cached.get("oa_pdf_url") or ""))
                stats["cache_hits"] += 1
                continue
            if not cached_ab and age <= 7 * 86400:
                continue
        bare_indices.append((_priority_tuple(work, settings, tracked_venues), idx, doi))

    bare_indices.sort(key=lambda row: (row[0], -row[1]), reverse=True)
    selected = bare_indices[:cap]
    target_dois = list(dict.fromkeys(doi for _, _, doi in selected))
    stats["queried"] = len(target_dois)

    if target_dois:
        # 1. OpenAlex batch lookup for candidates that did not originate from OpenAlex.
        non_oa_dois = list(dict.fromkeys(
            doi for _, idx, doi in selected if (items[idx].source or "").lower() != "openalex"
        ))
        oa_hits = _openalex_batch_recover(http, non_oa_dois, settings) if non_oa_dois and settings.sources.openalex.enabled else {}
        resolved_map: dict[str, tuple[str, str, str]] = {
            d: (ab, "OpenAlex", "") for d, ab in oa_hits.items()
        }

        # 2. Semantic Scholar Graph Batch API (single POST per 100 DOIs).
        remaining = [d for d in target_dois if d not in resolved_map]
        s2_checked: set[str] = set()
        if remaining:
            s2_hits, s2_checked = _s2_batch_recover(http, remaining)
            for d, payload in s2_hits.items():
                if payload.get("abstract"):
                    resolved_map[d] = (payload["abstract"], payload["source"], payload.get("oa_pdf_url") or "")
                elif payload.get("oa_pdf_url"):
                    # Keep OA PDF URL even when abstract was empty.
                    resolved_map[d] = ("", "", payload["oa_pdf_url"])

        # 3. EuropePMC fallback for top remaining bare candidates.
        still_missing = [d for d in target_dois if not (resolved_map.get(d) or ("",))[0]]
        if still_missing:
            epmc_hits = _europepmc_recover(http, still_missing, max_items=12)
            for d, ab in epmc_hits.items():
                oa_pdf = (resolved_map.get(d) or ("", "", ""))[2]
                resolved_map[d] = (ab, "EuropePMC", oa_pdf)

        for _, idx, doi in selected:
            if doi in resolved_map:
                ab, src, oa_pdf = resolved_map[doi]
                cache[doi] = {"abstract": ab, "source": src, "oa_pdf_url": oa_pdf, "ts": now}
                if ab or oa_pdf:
                    updates_by_idx[idx] = (ab, src, oa_pdf)
            elif doi in s2_checked:
                cache[doi] = {"abstract": "", "source": "", "oa_pdf_url": "", "ts": now}
        _save_abstract_cache(cpath, cache)

    if not updates_by_idx:
        return items, stats

    out: list[CandidateWork] = []
    for idx, work in enumerate(items):
        if idx not in updates_by_idx:
            out.append(work)
            continue
        ab, src, oa_pdf = updates_by_idx[idx]
        extra = dict(work.extra)
        updates: dict[str, object] = {}
        if len(ab) >= MIN_ABSTRACT_CHARS:
            updates["abstract"] = ab
            extra["abstract_filled_from"] = src
            stats["filled"] += 1
            stats["by_source"][src] = stats["by_source"].get(src, 0) + 1
        if oa_pdf and not extra.get("oa_pdf_url"):
            extra["oa_pdf_url"] = oa_pdf
        updates["extra"] = extra
        out.append(work.model_copy(update=updates))
    return out, stats


def enrich_ranked_works(works: Iterable[RankedWork], settings: Settings, session=None) -> list[RankedWork]:
    session = session or requests.Session()
    session.headers.update({"User-Agent": "ZotWatcher/0.1 metadata enrichment"})
    works_list = list(works)
    missing_dois = [
        norm_doi(w.doi)
        for w in works_list
        if not (w.abstract or "").strip() and w.doi and VALID_DOI_RE.match(norm_doi(w.doi))
    ]
    s2_fallback, _ = _s2_batch_recover(session, list(dict.fromkeys(missing_dois))) if missing_dois else ({}, set())
    still_missing = [d for d in dict.fromkeys(missing_dois) if not (s2_fallback.get(d) or {}).get("abstract")]
    epmc_fallback = _europepmc_recover(session, still_missing, max_items=10) if still_missing else {}

    enriched = []
    for work in works_list:
        updates: dict[str, object] = {}
        extra = dict(work.extra)
        openalex_data = None
        if work.doi and (not work.abstract or _is_doi_url(work.url)):
            openalex_data = _fetch_openalex_by_doi(session, work.doi, settings)
        if not work.abstract and openalex_data:
            abstract = _extract_openalex_abstract(openalex_data)
            if abstract:
                updates["abstract"] = abstract
                extra["abstract_filled_from"] = "OpenAlex"
        doi_norm = norm_doi(work.doi)
        if not work.abstract and "abstract" not in updates and doi_norm:
            s2_row = s2_fallback.get(doi_norm) or {}
            if s2_row.get("abstract"):
                updates["abstract"] = s2_row["abstract"]
                extra["abstract_filled_from"] = "Semantic Scholar"
            elif doi_norm in epmc_fallback:
                updates["abstract"] = epmc_fallback[doi_norm]
                extra["abstract_filled_from"] = "EuropePMC"
            if s2_row.get("oa_pdf_url") and not extra.get("oa_pdf_url"):
                extra["oa_pdf_url"] = s2_row["oa_pdf_url"]
        landing_url = _best_landing_url(session, work, openalex_data)
        if landing_url:
            updates["url"] = landing_url
        if extra != work.extra:
            updates["extra"] = extra
        enriched.append(work.model_copy(update=updates) if updates else work)
    return enriched


def _best_landing_url(
    session: requests.Session,
    work: RankedWork,
    openalex_data: dict | None,
) -> str | None:
    if work.url and not _is_doi_url(work.url):
        return work.url

    if openalex_data:
        primary_location = openalex_data.get("primary_location") or {}
        landing_page = primary_location.get("landing_page_url")
        if landing_page and not _is_doi_url(landing_page):
            return landing_page

    if work.doi:
        resolved = _resolve_doi(session, work.doi)
        if resolved:
            return resolved

    return work.url


def _fetch_openalex_by_doi(
    session: requests.Session,
    doi: str,
    settings: Settings,
) -> dict | None:
    doi_value = doi.strip()
    if doi_value.lower().startswith("http"):
        doi_url = doi_value
    else:
        doi_url = f"https://doi.org/{doi_value}"
    url = f"https://api.openalex.org/works/{quote(doi_url, safe=':/')}"
    params = {"mailto": settings.sources.openalex.mailto}
    try:
        response = session.get(url, params=params, timeout=20)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        logger.debug("OpenAlex enrichment failed for DOI %s: %s", doi, exc)
        return None


def _resolve_doi(session: requests.Session, doi: str) -> str | None:
    doi_value = doi.strip()
    url = doi_value if doi_value.lower().startswith("http") else f"https://doi.org/{doi_value}"
    try:
        response = session.get(url, allow_redirects=True, timeout=20, stream=True)
        response.close()
    except requests.RequestException as exc:
        logger.debug("DOI resolution failed for %s: %s", doi, exc)
        return None
    if response.url and not _is_doi_url(response.url):
        return response.url
    return None


def _extract_openalex_abstract(item: dict) -> str | None:
    abstract = item.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        cleaned = abstract.strip()
        return None if _looks_like_metric_spam(cleaned) else cleaned
    inverted = item.get("abstract_inverted_index")
    if not isinstance(inverted, dict) or not inverted:
        return None
    try:
        size = max(pos for positions in inverted.values() for pos in positions) + 1
    except ValueError:
        return None
    tokens = ["" for _ in range(size)]
    for word, positions in inverted.items():
        for pos in positions:
            if 0 <= pos < size:
                tokens[pos] = word
    text = " ".join(filter(None, tokens)).strip()
    if not text or _looks_like_metric_spam(text):
        return None
    return text


def _is_doi_url(url: str | None) -> bool:
    return bool(url and DOI_URL_RE.match(url))


__all__ = ["enrich_ranked_works", "recover_missing_abstracts"]
