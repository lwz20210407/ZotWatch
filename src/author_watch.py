"""Identifier-based author discovery, provenance labels and report selection."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List

import requests

from .models import CandidateWork, RankedWork
from .settings import AuthorWatchConfig, Settings
from .source_paging import iter_works
from .discovery_health import Results

logger = logging.getLogger(__name__)


def work_key(work: CandidateWork) -> str:
    if work.doi:
        return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", work.doi.strip(), flags=re.I).casefold().rstrip(" .;")
    return work.identifier.casefold().strip()


def authorship_identifiers(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"author_id": (a.get("author", {}).get("id") or "").rsplit("/", 1)[-1],
         "name": a.get("author", {}).get("display_name") or "",
         "institution_ids": [i["id"].rsplit("/", 1)[-1] for i in a.get("institutions", []) if i.get("id")]}
        for a in item.get("authorships", [])
    ]


def mark_watched_authors(work: CandidateWork, config: AuthorWatchConfig) -> CandidateWork:
    # Recompute on every run so disabling an author also clears old cache labels.
    extra = {k: v for k, v in work.extra.items() if k != "watched_authors"}
    matches = []
    if config.enabled:
        identities = [i for i in extra.get("openalex_authorships", []) if isinstance(i, dict)]
        # Pass 1: authors verified directly (unconditional ID or explicit institution match).
        verified_ids = set()
        direct_matches = {}
        for tracked in config.authors:
            if not tracked.enabled:
                continue
            for identity in identities:
                aid = identity.get("author_id")
                if aid not in tracked.openalex_ids:
                    continue
                inst_ids = identity.get("institution_ids", [])
                if not tracked.institution_ids or (inst_ids and set(tracked.institution_ids).intersection(inst_ids)):
                    verified_ids.add(aid)
                    direct_matches[tracked.name] = {"name": tracked.name, "author_id": aid, "reason": tracked.reason}
                    break
        # Pass 2: rescue missing early-view affiliations ONLY when coauthoring with an already-verified scholar.
        for tracked in config.authors:
            if not tracked.enabled:
                continue
            if tracked.name in direct_matches:
                matches.append(direct_matches[tracked.name])
                continue
            if not tracked.institution_ids or not (verified_ids - set(tracked.openalex_ids)):
                continue
            for identity in identities:
                aid = identity.get("author_id")
                if aid in tracked.openalex_ids and not identity.get("institution_ids", []):
                    matches.append({"name": tracked.name, "author_id": aid, "reason": tracked.reason})
                    break
    if matches:
        extra["watched_authors"] = matches
    return work.model_copy(update={"extra": extra})


def _abstract(item: Dict[str, Any]) -> str | None:
    inverted = item.get("abstract_inverted_index") or {}
    words = [(position, word) for word, positions in inverted.items() for position in positions]
    return " ".join(word for _, word in sorted(words)) or None


def candidate_from_openalex(item: Dict[str, Any]) -> CandidateWork | None:
    title = item.get("display_name") or ""
    if not title or item.get("is_retracted") or item.get("type") in {"dataset", "supplementary-material", "peer-review"}:
        return None
    location = item.get("primary_location") or {}
    source = location.get("source") or {}
    try:
        published = datetime.fromisoformat(item["publication_date"]).replace(tzinfo=timezone.utc)
    except (KeyError, ValueError, TypeError):
        published = None
    return CandidateWork(
        source="openalex", identifier=item.get("id") or item.get("doi") or title,
        title=title, abstract=_abstract(item),
        authors=[a.get("author", {}).get("display_name", "") for a in item.get("authorships", [])],
        doi=item.get("doi"), url=location.get("landing_page_url") or item.get("doi") or item.get("id"),
        published=published, venue=source.get("display_name"),
        metrics={"cited_by": float(item.get("cited_by_count") or 0)},
        extra={"openalex_authorships": authorship_identifiers(item), "discovery_route": "author_watch",
               "openalex_source_id": (source.get("id") or "").rsplit("/", 1)[-1],
               "issns": source.get('issn') or [],
               "referenced_works": item.get("referenced_works") or [], "work_type": item.get("type")},
    )


def _select_polled_author_ids(config: AuthorWatchConfig, since: datetime) -> tuple[List[str], List[str]]:
    """Return (core_ids, active_extended_ids) for this run.

    `core` authors are polled every run against `since`. `extended` authors (senior or
    low-frequency classic scholars) are split deterministically across even/odd ISO weeks
    and queried with an extra 14-day lookback so biweekly rotation never misses a paper.
    """
    if not config.enabled:
        return [], []
    core_ids: set[str] = set()
    extended_groups: List[List[str]] = []
    for author in config.authors:
        if not author.enabled:
            continue
        if getattr(author, "tier", "core") == "extended":
            extended_groups.append(list(author.openalex_ids))
        else:
            core_ids.update(author.openalex_ids)
    parity = (since.date().toordinal() // 7) % 2
    extended_ids = sorted({
        aid
        for idx, group in enumerate(extended_groups)
        if idx % 2 == parity
        for aid in group
    } - core_ids)
    return sorted(core_ids), extended_ids


def fetch_author_works(session: requests.Session, settings: Settings, since: datetime) -> List[CandidateWork]:
    results = Results()
    from datetime import timedelta

    config = settings.author_watch
    core_ids, extended_ids = _select_polled_author_ids(config, since)
    seen_keys: set[str] = set()
    # Batch stable IDs, not names; other coauthors cannot create a name-match false positive.
    cohorts = [(core_ids, since, "core"), (extended_ids, since - timedelta(days=14), "extended")]
    batch_no = 0
    for ids, cohort_since, tier_name in cohorts:
        for start in range(0, len(ids), 10):
            batch_no += 1
            batch = ids[start:start + 10]
            params = {
                "filter": f"authorships.author.id:{'|'.join(batch)},from_publication_date:{cohort_since.date().isoformat()}",
                "sort": "publication_date:desc", "per-page": settings.sources.page_size,
                "mailto": settings.sources.openalex.mailto,
            }
            with results.batch():
                for item in iter_works(session, "https://api.openalex.org/works", params, provider="openalex",
                                       max_pages=config.max_pages, interval_seconds=settings.sources.request_interval_seconds,
                                       logger=logger, context=f"Author watch {tier_name} batch {batch_no}"):
                    work = candidate_from_openalex(item)
                    if work is None:
                        continue
                    work = mark_watched_authors(work, config)
                    if work.extra.get("watched_authors"):
                        key = work_key(work)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            results.append(work)
            if results.failure == "deferred":
                return results
    logger.info("Author watch fetched %d works from %d core + %d biweekly extended identifiers",
                len(results), len(core_ids), len(extended_ids))
    return results


def author_news(works: List[RankedWork], config: AuthorWatchConfig) -> List[RankedWork]:
    if not config.enabled or config.max_report_items == 0:
        return []
    candidates = [w for w in works if w.extra.get("watched_authors")
                  and not w.extra.get("semantic_gate_failed")
                  and not w.extra.get("feedback_suppressed") and not w.extra.get("feedback_read")
                  and not (w.label == "ignore" and w.extra.get("priority_multiplier", 1.0) <= 0.70)]
    candidates.sort(key=lambda w: (w.published.timestamp() if w.published else 0, w.score), reverse=True)
    seen, result = set(), []
    for work in candidates:
        key = work_key(work)
        if key not in seen:
            seen.add(key)
            result.append(work)
    return result[:config.max_report_items]


def merge_report_works(recommended: List[RankedWork], watched: List[RankedWork]) -> List[RankedWork]:
    seen, result = set(), []
    for work in [*recommended, *watched]:
        key = work_key(work)
        if key not in seen:
            seen.add(key)
            result.append(work)
    return result
