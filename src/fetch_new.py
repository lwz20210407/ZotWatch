from __future__ import annotations

import logging
import json
import hashlib
import html
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import feedparser
import requests

from .http_utils import DeferredRequest, request_with_retry
from .discovery_health import RECORD_ERRORS, Results, run_route
from .utils import atomic_json
from .author_watch import authorship_identifiers, candidate_from_openalex, fetch_author_works, mark_watched_authors, work_key
from .network_budget import BudgetSession
from .aminer_source import AMinerSource, align_identities
from .citation_watch import merge_candidates
from .models import CandidateWork
from .source_paging import crossref_publication_date, crossref_publication_date_precise, iter_works
from .settings import Settings
from .topic_matching import matches_any, matches_groups
from .utils import ensure_isoformat, iso_to_datetime, utc_now
from .entity_tracking import load_registry, mark_entities, fetch_entities

logger = logging.getLogger(__name__)
ARXIV_REQUEST_DELAY_SECONDS = 3.1
ARXIV_MAX_RESULTS = 50


class CandidateFetcher:
    def __init__(self, settings: Settings, base_dir: Path):
        self.settings = settings
        self.session = BudgetSession(Path(base_dir) / "data" / "network-state", settings.network)
        self.session.headers.update({"User-Agent": "ZotWatcher/0.1 (https://github.com/Yorks0n/ZotWatch)"})
        self.base_dir = Path(base_dir)
        try:
            self.tracked_entities = load_registry(self.base_dir)['entries']
        except (OSError, ValueError, TypeError):
            logger.warning('Entity registry invalid; existing sources continue without entity tracking')
            self.tracked_entities = []
        self.cache_path = self.base_dir / "data" / "cache" / "candidate_cache.json"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.base_dir / "data" / "profile.json"
        self.top_venues = self._load_top_venues()

    def fetch_all(self) -> List[CandidateWork]:
        self.health = {}
        baseline = self._fetch_existing()
        self.aminer_candidates = []
        self.aminer_summary = {"enabled": self.settings.sources.aminer.enabled}
        if not self.settings.sources.aminer.enabled:
            return baseline
        source = None
        try:
            source = AMinerSource(self.settings, self.base_dir / "data" / "cache" / "aminer", feedback=getattr(self, "feedback", None), entities=getattr(self, 'tracked_entities', []))
            self.aminer_candidates = source.fetch()
            self.aminer_candidates = align_identities(self.aminer_candidates, baseline)
            if self.settings.sources.aminer.mode == "live":
                self.aminer_candidates = source.resolve_dates(self.aminer_candidates, self.session)
            aminer_topic = self._filter_by_topic(self.aminer_candidates)
            source.record_topic_results(aminer_topic)
            self.aminer_summary.update(source.stats, mode=self.settings.sources.aminer.mode)
            combined = self._filter_by_topic(merge_candidates([*baseline, *self.aminer_candidates]))
        except (requests.RequestException, ValueError, *RECORD_ERRORS, OSError):
            logger.warning("AMiner discovery failed; existing sources continue")
            stats = source.stats if source is not None else {}
            self.aminer_summary.update(stats, mode=self.settings.sources.aminer.mode)
            if not self.aminer_summary.get("warnings"):
                self.aminer_summary["warnings"] = ["source_processing_failure"]
            aminer_topic, combined = [], baseline
        warnings = self.aminer_summary.get("warnings") or []
        limited = warnings and all(str(w).endswith("_cap") for w in warnings)
        self.health["AMiner (" + self.settings.sources.aminer.mode + ")"] = {
            "state": "capped" if limited else ("partial" if aminer_topic else "failed") if warnings else "ok",
            "count": len(aminer_topic),
        }
        self.discovery_comparison = {"baseline": baseline, "aminer": aminer_topic,
                                     "combined": combined}
        # AMiner candidates never enter the legacy aggregate cache; disabling the source is immediate.
        return combined if self.settings.sources.aminer.mode == "live" else baseline

    def _fetch_existing(self) -> List[CandidateWork]:
        now = datetime.now(timezone.utc)
        since = now - timedelta(days=self.settings.sources.window_days)
        self.health = {}
        semantic, watched, entity_works = [], [], []
        if self.settings.sources.openalex.enabled:
            if self.settings.research.enabled and self.settings.research.semantic_enabled:
                semantic, _ = self._run_fetch_source("OpenAlex semantic", lambda: self._fetch_semantic(since))
            if self.settings.author_watch.enabled:
                watched, _ = self._run_fetch_source(
                    "OpenAlex authors", lambda: fetch_author_works(self.session, self.settings, since))
            if getattr(self, "tracked_entities", []):
                entity_works, _ = self._run_fetch_source("OpenAlex entities", lambda: fetch_entities(
                    self.session, self.settings, self.tracked_entities, since,
                    self.base_dir / 'data/cache/entity-tracking', per_run=self.settings.network.entities_per_run))
        watched = merge_candidates([*watched, *entity_works])
        stale_candidates: List[CandidateWork] | None = None
        try:
            cached = self._load_cache()
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            logger.warning("Invalid candidate cache ignored")
            cached = None
        if cached:
            fetched_at, candidates = cached
            age = datetime.now(timezone.utc) - fetched_at
            if timedelta(0) <= age <= timedelta(days=min(8, self.settings.sources.window_days)):
                stale_candidates = candidates
            if stale_candidates and age <= timedelta(hours=12):
                self.health["Candidate cache"] = {"state": "fresh", "count": len(candidates)}
                logger.info(
                    "Using cached candidate list from %s (age %.1f hours)",
                    fetched_at.isoformat(),
                    age.total_seconds() / 3600,
                )
                return self._filter_by_topic(merge_candidates([*semantic, *watched, *candidates]))
            logger.info(
                "Candidate cache is stale (age %.1f hours); refreshing",
                age.total_seconds() / 3600,
            )
        results: List[CandidateWork] = [*semantic, *watched]
        enabled_sources = 0
        failed_sources = 0

        if self.settings.sources.public_api.enabled:
            public_sources = self._enabled_public_sources()
            if public_sources:
                enabled_sources += 1
                source_results, failed = self._run_fetch_source(
                    "Public candidate API",
                    lambda: self._fetch_public_candidates(since, now, public_sources),
                )
                results.extend(source_results)
                failed_sources += int(failed)
        else:
            if self.settings.sources.openalex.enabled:
                enabled_sources += 1
                source_results, failed = self._run_fetch_source("OpenAlex", lambda: self._fetch_openalex(since))
                results.extend(source_results)
                failed_sources += int(failed)
            if self.settings.sources.crossref.enabled:
                enabled_sources += 1
                source_results, failed = self._run_fetch_source("Crossref", lambda: self._fetch_crossref(since))
                results.extend(source_results)
                failed_sources += int(failed)
            if self.settings.sources.arxiv.enabled:
                enabled_sources += 1
                source_results, failed = self._run_fetch_source("arXiv", self._fetch_arxiv)
                results.extend(source_results)
                failed_sources += int(failed)
            if self.settings.sources.biorxiv.enabled:
                enabled_sources += 1
                source_results, failed = self._run_fetch_source(
                    "bioRxiv",
                    lambda: self._fetch_biorxiv(self.settings.sources.biorxiv.from_days_ago),
                )
                results.extend(source_results)
                failed_sources += int(failed)
            if self.settings.sources.medrxiv.enabled:
                enabled_sources += 1
                source_results, failed = self._run_fetch_source(
                    "medRxiv",
                    lambda: self._fetch_biorxiv(self.settings.sources.medrxiv.from_days_ago, medrxiv=True),
                )
                results.extend(source_results)
                failed_sources += int(failed)

        if self.settings.sources.crossref.enabled:
            top_venue_results, failed = self._run_fetch_source(
                "Crossref tracked/top venues",
                lambda: self._fetch_crossref_top_venues(since),
            )
            results.extend(top_venue_results)
            failed_sources += int(failed)
            enabled_sources += 1

        if stale_candidates and (failed_sources or any(v["state"] not in {"ok", "capped"} for v in self.health.values())):
            self.health["Candidate cache"] = {"state": "fallback", "count": len(stale_candidates)}
            logger.warning("Supplementing partial retrieval with %d cached works", len(stale_candidates))
            results.extend(stale_candidates)
        results = self._filter_by_topic(merge_candidates(results))
        logger.info("Fetched %d candidate works", len(results))
        if results and enabled_sources and all(row["state"] in {"ok", "capped"} for row in self.health.values()):
            self._save_cache(results)
        elif failed_sources:
            logger.warning("Incomplete discovery; preserving last complete candidate cache")
        return results

    def _run_fetch_source(self, source_name: str, fetcher) -> tuple[List[CandidateWork], bool]:
        return run_route(self.health, source_name, fetcher)

    def _enabled_public_sources(self) -> List[str]:
        source_flags = (
            ("openalex", self.settings.sources.openalex.enabled),
            ("crossref", self.settings.sources.crossref.enabled),
            ("arxiv", self.settings.sources.arxiv.enabled),
            ("biorxiv", self.settings.sources.biorxiv.enabled),
            ("medrxiv", self.settings.sources.medrxiv.enabled),
        )
        return [name for name, enabled in source_flags if enabled]

    def _fetch_public_candidates(
        self,
        since: datetime,
        until: datetime,
        public_sources: List[str],
    ) -> List[CandidateWork]:
        config = self.settings.sources.public_api
        url = f"{config.base_url.rstrip('/')}/public-candidates-v1"
        api_key = config.api_key()
        headers = {
            "apikey": api_key,
        }
        include_preprints = any(source in {"arxiv", "biorxiv", "medrxiv"} for source in public_sources)
        offset = 0
        results: List[CandidateWork] = []

        while True:
            params = {
                "sources": ",".join(public_sources),
                "since": since.isoformat(),
                "until": until.isoformat(),
                "include_preprints": str(include_preprints).lower(),
                "limit": config.page_size,
                "offset": offset,
            }
            logger.info(
                "Fetching public candidates from Supabase (sources=%s, since=%s, offset=%d, limit=%d)",
                ",".join(public_sources),
                since.date(),
                offset,
                config.page_size,
            )
            resp = request_with_retry(
                self.session,
                "GET",
                url,
                params=params,
                headers=headers,
                timeout=config.timeout_seconds,
                logger=logger,
                context=f"Public candidate fetch offset {offset}",
            )
            payload = resp.json() or {}
            items = payload.get("data") or []
            paging = payload.get("paging") or {}

            for item in items:
                candidate = self._candidate_from_public_api(item)
                if candidate:
                    results.append(candidate)

            next_offset = paging.get("next_offset")
            if next_offset is None or next_offset == offset or not items:
                break
            offset = int(next_offset)

        logger.info("Fetched %d public candidates from Supabase", len(results))
        return results

    def _candidate_from_public_api(self, item: dict) -> CandidateWork | None:
        title = _clean_title(item.get("title"))
        if not title:
            return None
        authors = item.get("authors") or []
        if not isinstance(authors, list):
            authors = [str(authors)]
        metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else {}
        extra = {
            "candidate_type": item.get("candidate_type"),
            "candidate_group": item.get("candidate_group"),
            "updated_at": item.get("updated_at"),
            "public_id": item.get("id"),
        }
        return CandidateWork(
            source=item.get("source") or "public-api",
            identifier=item.get("source_identifier") or item.get("id") or title,
            title=title,
            abstract=item.get("abstract"),
            authors=[str(author).strip() for author in authors if str(author).strip()],
            doi=item.get("doi"),
            url=item.get("url"),
            published=_parse_date(item.get("published_at")),
            venue=item.get("venue"),
            metrics={str(key): float(value) for key, value in metrics.items() if _is_number(value)},
            extra={key: value for key, value in extra.items() if value is not None},
        )

    def _load_top_venues(self) -> List[str]:
        if not self.profile_path.exists():
            return []
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load profile when reading top venues: %s", exc)
            return []
        venues: List[str] = []
        for entry in data.get("top_venues", []):
            name = entry.get("venue") if isinstance(entry, dict) else None
            if name:
                venues.append(name)
        if venues:
            unique = list(dict.fromkeys(venues))
        else:
            unique = []
        if unique:
            logger.info("Loaded %d top venues from profile", len(unique))
        return unique[:20]

    def _load_cache(self):
        if not getattr(self, "cache_path", None) or not self.cache_path.exists():
            return None
        try:
            payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read candidate cache: %s", exc)
            return None
        if payload.get("config_fingerprint") != self._cache_fingerprint():
            return None
        fetched_at = _ensure_aware(iso_to_datetime(payload.get("fetched_at")))
        if not fetched_at:
            return None
        items = payload.get("candidates", [])
        candidates: List[CandidateWork] = []
        for item in items:
            published = item.get("published")
            if published:
                item["published"] = _ensure_aware(iso_to_datetime(published))
            candidates.append(CandidateWork(**item))
        return fetched_at, candidates

    def _save_cache(self, candidates: List[CandidateWork]) -> None:
        if not getattr(self, "cache_path", None):
            return
        payload = {
            "fetched_at": ensure_isoformat(utc_now()),
            "config_fingerprint": self._cache_fingerprint(),
            "candidates": [self._serialize_candidate(c) for c in candidates],
        }
        try:
            atomic_json(self.cache_path, payload)
        except Exception as exc:
            logger.warning("Failed to write candidate cache: %s", exc)

    def _cache_fingerprint(self):
        # AMiner has its own cache and is always joined AFTER the legacy cache read.
        cfg = self.settings.sources.model_dump(exclude={"aminer"})
        cfg["author_watch"] = self.settings.author_watch.model_dump()
        cfg["entities"] = getattr(self, "tracked_entities", [])
        cfg["facets"] = [f.model_dump() for f in self.settings.research.facets]
        return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _serialize_candidate(candidate: CandidateWork) -> dict:
        data = candidate.dict()
        data["published"] = ensure_isoformat(candidate.published)
        return data

    def _fetch_openalex(self, since: datetime) -> List[CandidateWork]:
        results = Results()
        url = "https://api.openalex.org/works"
        for query in self._scheduled_queries("openalex"):
            if isinstance(self.session, BudgetSession) and self.session.remaining() < 0.02:
                results.capped = True
                logger.warning("OpenAlex topic budget cap reached; reserve retained for citation/version metadata")
                break
            params = {
                "filter": f"from_publication_date:{since.date().isoformat()}",
                "search": query,
                "sort": "publication_date:desc",
                "per-page": self.settings.sources.page_size,
                "mailto": self.settings.sources.openalex.mailto,
            }
            logger.info("Fetching OpenAlex works for query '%s' since %s", query, since.date())
            with results.batch():
                for item in iter_works(
                    self.session, url, params, provider="openalex",
                    max_pages=self.settings.sources.query_max_pages,
                    interval_seconds=self.settings.sources.request_interval_seconds,
                    logger=logger, context=f"openalex query {query}",
                ):
                    title = _clean_title(item.get("display_name"))
                    if not title:
                        continue
                    work_id = item.get("id") or item.get("ids", {}).get("openalex")
                    primary_location = item.get("primary_location") or {}
                    source_info = primary_location.get("source") or {}
                    landing_page = primary_location.get("landing_page_url")
                    results.append(
                        CandidateWork(
                            source="openalex",
                            identifier=work_id or item.get("doi") or title,
                            title=title,
                            abstract=_extract_openalex_abstract(item),
                            authors=[auth.get("author", {}).get("display_name", "") for auth in item.get("authorships", [])],
                            doi=item.get("doi"),
                            url=source_info.get("url") or landing_page,
                            published=_parse_date(item.get("publication_date")),
                            venue=source_info.get("display_name"),
                            metrics={"cited_by": float(item.get("cited_by_count", 0))},
                            extra={"concepts": [c.get("display_name") for c in item.get("concepts", [])], "query": query,
                                   "openalex_authorships": authorship_identifiers(item), "is_retracted": bool(item.get("is_retracted")),
                                   "openalex_source_id": (source_info.get('id') or '').rsplit('/', 1)[-1], 'issns': source_info.get('issn') or [],
                                   "referenced_works": item.get("referenced_works") or [], "work_type": item.get("type")},
                        )
                    )
            if results.failure == "deferred":
                return results
        return results

    def _fetch_crossref(self, since: datetime) -> List[CandidateWork]:
        results = Results()
        url = "https://api.crossref.org/works"
        for query in self._scheduled_queries("crossref"):
            params = {
                "filter": f"from-pub-date:{since.date().isoformat()}",
                "query.bibliographic": query,
                "sort": "relevance",
                "order": "desc",
                "rows": self.settings.sources.page_size,
                "mailto": self.settings.sources.crossref.mailto,
            }
            logger.info("Fetching Crossref works for query '%s' since %s", query, since.date())
            with results.batch():
                for item in iter_works(
                    self.session, url, params, provider="crossref",
                    max_pages=self.settings.sources.query_max_pages,
                    interval_seconds=self.settings.sources.request_interval_seconds,
                    logger=logger, context=f"crossref query {query}",
                ):
                    title = _clean_title((item.get("title") or [""])[0])
                    if not title:
                        continue
                    doi = item.get("DOI")
                    authors = [
                        " ".join(filter(None, [p.get("given"), p.get("family")])).strip()
                        for p in item.get("author", [])
                    ]
                    # Keep the precision alongside the date: Crossref year-only records
                    # are stored as YYYY-01-01, and the report must not print that as a
                    # full date the publisher never stated.
                    published, precision = crossref_publication_date_precise(item)
                    results.append(
                        CandidateWork(
                            source="crossref",
                            identifier=doi or item.get("URL", "unknown"),
                            title=title,
                            abstract=_clean_crossref_abstract(item.get("abstract")),
                            authors=[a for a in authors if a],
                            doi=doi,
                            url=item.get("URL"),
                            published=published,
                            venue=(item.get("container-title") or [None])[0],
                            metrics={"is-referenced-by": float(item.get("is-referenced-by-count", 0))},
                            extra={"type": item.get("type"), "query": query, "issns": item.get('ISSN') or [],
                                   "date_precision": precision},
                        )
                    )
            if results.failure == "deferred":
                return results
        return results

    def _topic_queries(self) -> List[str]:
        queries = [query.strip() for query in self.settings.sources.queries if query.strip()]
        return queries or ["titanium alloy plasticity fracture"]

    def _scheduled_queries(self, provider):
        queries = self._topic_queries()
        if isinstance(self.session, BudgetSession):
            limit = self.settings.network.topic_queries_per_run
            # OpenAlex has its own cap: with an API key its budget is 10x the keyless
            # one, while Crossref stays slow (~6 s a query) whatever we pay.
            if provider == "openalex" and self.settings.network.openalex_topic_queries_per_run:
                limit = self.settings.network.openalex_topic_queries_per_run
            if limit < len(queries):
                logger.warning("%s topic rotation coverage cap: %d/%d queries this run", provider, limit, len(queries))
            return self.session.iter_rotation("topics_" + provider, queries, limit)
        return queries

    def _fetch_semantic(self, since):
        results = Results()
        if not self.settings.sources.openalex.enabled:
            return results
        for facet in self.settings.research.facets:
            if not facet.semantic_query:
                continue
            params = {"search.semantic": facet.semantic_query[:2000], "per-page": 50,
                      # Live API rejects from_publication_date for semantic search despite broad docs.
                      # Retrieve by supported publication_year; the final pipeline applies exact dates.
                      "filter": f"publication_year:{since.year}-{datetime.now(timezone.utc).year}",
                      "mailto": self.settings.sources.openalex.mailto}
            try:
                response = request_with_retry(self.session, "GET", "https://api.openalex.org/works",
                    params=params, timeout=30, logger=logger, context="Semantic discovery " + facet.id)
                rows = response.json().get("results")
                if not isinstance(rows, list):
                    raise ValueError("Invalid OpenAlex semantic response")
                if len(rows) == 50:
                    logger.warning("Semantic coverage cap: top 50 annual matches for %s, not exhaustive recent coverage", facet.id)
                for raw in rows:
                    work = candidate_from_openalex(raw)
                    if work:
                        work.extra.update(discovery_route="semantic", semantic_facets=[facet.id])
                        results.append(work)
            except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
                results.failed(exc)
                logger.warning("Semantic discovery incomplete for %s; other routes continue", facet.id)
                if isinstance(exc, DeferredRequest):
                    break
        results[:] = merge_candidates(results)
        return results

    def _filter_by_topic(self, candidates: List[CandidateWork]) -> List[CandidateWork]:
        # Preserve distinct raw candidates for facet coverage diagnostics, including rejected ones.
        if not hasattr(self, "coverage_raw"):
            self.coverage_raw = {}
        self.coverage_raw.update({work_key(work): work for work in candidates})
        include = [term for term in self.settings.sources.include_keywords if term.strip()]
        required_groups = [
            [term for term in group if term.strip()]
            for group in self.settings.sources.required_keyword_groups
        ]
        required_any_group_sets = [
            [[term for term in group if term.strip()] for group in group_set]
            for group_set in self.settings.sources.required_any_group_sets
        ]
        required_any_group_sets = [
            [group for group in group_set if group]
            for group_set in required_any_group_sets
        ]
        required_any_group_sets = [group_set for group_set in required_any_group_sets if group_set]
        exclude = [term for term in self.settings.sources.exclude_keywords if term.strip()]
        anchor = [term for term in self.settings.sources.mechanics_anchor_keywords if term.strip()]
        required_groups = [group for group in required_groups if group]
        kept: List[CandidateWork] = []
        for candidate in candidates:
            if candidate.extra.get("work_type", candidate.extra.get("type")) in {"dataset", "supplementary-material", "peer-review"}:
                continue
            if candidate.extra.get("is_retracted") or re.search(r"\b(?:retracted|retraction)\b|撤稿", candidate.title, re.I):
                continue
            candidate = mark_watched_authors(candidate, self.settings.author_watch)
            candidate = mark_entities(candidate, getattr(self, 'tracked_entities', []))
            haystack = " ".join(
                part for part in [candidate.title, candidate.abstract] if part
            )
            if exclude and matches_any(haystack, exclude):
                continue
            # A semantic facet hit skips the keyword group sets on purpose: that is how
            # cross-circle discovery finds work the keywords cannot name. But the hit
            # itself is weaker than it looks. Facet queries are sentences, so OpenAlex
            # returns the sentence's neighbours -- and a facet phrased around
            # microstructure returns characterisation papers that share no research
            # object with this project. Every such paper was skipping the topic gate
            # outright. It must now at least name a mechanics-of-materials object;
            # failing that it is not rejected, only stripped of the privilege, and has
            # to earn its place through the same keyword gate as everything else.
            semantic_hit = bool(candidate.extra.get("semantic_facets"))
            if semantic_hit and anchor and not matches_any(haystack, anchor):
                semantic_hit = False
            cited_route = bool(candidate.extra.get("watched_authors")
                               or candidate.extra.get("cites_seeds")
                               or candidate.extra.get("referenced_by"))
            author_topic_match = semantic_hit or (
                cited_route and matches_any(haystack, self.settings.author_watch.topic_keywords)
            )
            if required_any_group_sets:
                if not author_topic_match and not any(_matches_required_groups(haystack, group_set) for group_set in required_any_group_sets):
                    continue
            elif required_groups:
                if not author_topic_match and not matches_groups(haystack, required_groups):
                    continue
            if self.settings.sources.require_topic_match and include:
                if not author_topic_match and not matches_any(haystack, include):
                    continue
            kept.append(candidate)
        removed = len(candidates) - len(kept)
        if removed:
            logger.info("Topic filter removed %d candidates", removed)
        return _dedupe_candidates(kept)

    def _fetch_crossref_top_venues(self, since: datetime) -> List[CandidateWork]:
        results = Results()
        venues = self._tracked_venues()
        if not venues:
            return results
        if isinstance(self.session, BudgetSession):
            venues = self.session.iter_rotation("crossref_venues", venues, len(venues))
        for venue in venues:
            if isinstance(self.session, BudgetSession) and self.session.calls.get("api.crossref.org", 0) >= self.settings.network.crossref_max_requests - 25:
                results.capped = True
                logger.warning("Crossref venue coverage budget cap; reserve retained for version checks")
                break
            issn = self.settings.sources.tracked_venue_issns.get(venue)
            venue_filter = f"issn:{issn}" if issn else f"container-title:{venue}"
            params = {
                "filter": f"from-pub-date:{since.date().isoformat()},{venue_filter}",
                "sort": "created",
                "order": "desc",
                "rows": self.settings.sources.page_size,
                "mailto": self.settings.sources.crossref.mailto,
            }
            with results.batch():
                for item in iter_works(
                    self.session, "https://api.crossref.org/works", params, provider="crossref",
                    max_pages=self.settings.sources.venue_max_pages,
                    interval_seconds=self.settings.sources.request_interval_seconds,
                    logger=logger, context=f"Crossref venue {venue}",
                ):
                    title = _clean_title((item.get("title") or [""])[0])
                    if not title:
                        continue
                    doi = item.get("DOI")
                    authors = [
                        " ".join(filter(None, [p.get("given"), p.get("family")])).strip()
                        for p in item.get("author", [])
                    ]
                    # Keep the precision alongside the date: Crossref year-only records
                    # are stored as YYYY-01-01, and the report must not print that as a
                    # full date the publisher never stated.
                    published, precision = crossref_publication_date_precise(item)
                    results.append(
                        CandidateWork(
                            source="crossref",
                            identifier=doi or item.get("URL", "unknown"),
                            title=title,
                            abstract=_clean_crossref_abstract(item.get("abstract")),
                            authors=[a for a in authors if a],
                            doi=doi,
                            url=item.get("URL"),
                            published=published,
                            venue=(item.get("container-title") or [venue])[0],
                            metrics={"is-referenced-by": float(item.get("is-referenced-by-count", 0))},
                            extra={
                                "source": "top_venue",
                                "issns": item.get('ISSN') or [],
                                "type": item.get("type"),
                                "date_precision": precision,
                            },
                        )
                    )
            if results.failure == "deferred":
                return results
        if results:
            logger.info("Fetched %d additional works from tracked/top venues", len(results))
        return results

    def _tracked_venues(self) -> List[str]:
        configured = [venue.strip() for venue in self.settings.sources.tracked_venues if venue.strip()]
        venues = configured + self.top_venues
        return list(dict.fromkeys(venues))

    def _fetch_arxiv(self) -> List[CandidateWork]:
        categories = self.settings.sources.arxiv.categories
        query = " OR ".join(f"cat:{cat}" for cat in categories)
        url = "https://export.arxiv.org/api/query"
        params = {
            "search_query": query,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": ARXIV_MAX_RESULTS,
        }
        logger.info(
            "Fetching arXiv entries for categories: %s (max_results=%d, delay=%.1fs)",
            ", ".join(categories),
            ARXIV_MAX_RESULTS,
            ARXIV_REQUEST_DELAY_SECONDS,
        )
        # arXiv's legacy API asks clients to keep to a single request every 3 seconds.
        time.sleep(ARXIV_REQUEST_DELAY_SECONDS)
        resp = request_with_retry(
            self.session,
            "GET",
            url,
            params=params,
            timeout=60,
            logger=logger,
            context="arXiv fetch",
        )
        if "rate exceeded" in resp.text.lower():
            raise requests.HTTPError("arXiv API rate limit exceeded", response=resp)
        feed = feedparser.parse(resp.text)
        results = []
        for entry in feed.entries:
            title = _clean_title(entry.get("title"))
            if not title:
                continue
            identifier = entry.get("id")
            published = _parse_date(entry.get("published"))
            results.append(
                CandidateWork(
                    source="arxiv",
                    identifier=identifier or title,
                    title=title,
                    abstract=(entry.get("summary") or "").strip() or None,
                    authors=[a.get("name") for a in entry.get("authors", [])],
                    doi=entry.get("arxiv_doi"),
                    url=entry.get("link"),
                    published=published,
                    venue="arXiv",
                    extra={"primary_category": entry.get("arxiv_primary_category", {}).get("term")},
                )
            )
        return results

    def _fetch_biorxiv(self, window_days: int, medrxiv: bool = False) -> List[CandidateWork]:
        base = "medrxiv" if medrxiv else "biorxiv"
        to_date = datetime.now(timezone.utc)
        from_date = to_date - timedelta(days=window_days)
        url = f"https://api.biorxiv.org/details/{base}/{from_date:%Y-%m-%d}/{to_date:%Y-%m-%d}"
        logger.info("Fetching %s preprints from %s to %s", base, from_date.date(), to_date.date())
        resp = request_with_retry(
            self.session,
            "GET",
            url,
            timeout=30,
            logger=logger,
            context=f"{base} fetch",
        )
        data = resp.json()
        results = []
        for entry in data.get("collection", []):
            title = _clean_title(entry.get("title"))
            if not title:
                continue
            doi = entry.get("doi")
            rel_link = entry.get("rel_link") or entry.get("url")
            if not rel_link and doi:
                rel_link = f"https://doi.org/{doi}"
            results.append(
                CandidateWork(
                    source=base,
                    identifier=doi or entry.get("biorxiv_id") or title,
                    title=title,
                    abstract=entry.get("abstract"),
                    authors=[a.strip() for a in entry.get("authors", "").split(";") if a.strip()],
                    doi=doi,
                    url=rel_link,
                    published=_parse_date(entry.get("date")),
                    venue=base,
                    extra={"category": entry.get("category"), "version": entry.get("version")},
                )
            )
        return results


def _clean_title(value: str | None) -> str:
    if not value:
        return ""
    return value.strip()


# Some journals -- overwhelmingly the predatory ones -- put their citation-metric
# boasts in the abstract field instead of an abstract. Seen on 2026-09-24 in
# 10.15863/tas..., whose whole "abstract" was:
#   "Impact Factor: ISRA (India) = 6.317 ISI (Dubai, UAE) = 1.582 GIF (Australia)
#    = 0.564 JIF = 1.500 SIS (USA) = 0.912 ..."
# That is worse than having no abstract: the topic gate reads it as real text, and the
# paper is judged as though its content had been examined. A Kevlar ballistic-composite
# paper reached the digest that way and the owner marked it irrelevant (issue #5).
# Treat it as missing, so the candidate is judged on its title alone and the
# abstract-less path applies.
_METRIC_SPAM = re.compile(
    r"impact\s+factor\s*:|(?:ISRA|ISI|GIF|JIF|SIS|SJIF|ICV|PIF|IBI|OAJI|ESJI|РИНЦ)\s*\([^)]*\)\s*=",
    re.I,
)


def _looks_like_metric_spam(text: str | None) -> bool:
    if not text:
        return False
    hits = len(_METRIC_SPAM.findall(text))
    # One mention could be a legitimate sentence; a list of them is a scoreboard.
    return hits >= 3 or (hits >= 1 and len(text) < 400)


def _extract_openalex_abstract(item: dict) -> str | None:
    abstract = item.get("abstract")
    if isinstance(abstract, dict):
        text = abstract.get("text")
        if text:
            return text
    if isinstance(abstract, str) and abstract.strip():
        return None if _looks_like_metric_spam(abstract) else abstract.strip()
    inverted = item.get("abstract_inverted_index")
    if isinstance(inverted, dict) and inverted:
        try:
            size = max(pos for positions in inverted.values() for pos in positions) + 1
        except ValueError:
            size = 0
        tokens = ["" for _ in range(size)]
        for word, positions in inverted.items():
            for pos in positions:
                if 0 <= pos < size:
                    tokens[pos] = word
        summary = " ".join(filter(None, tokens)).strip()
        if _looks_like_metric_spam(summary):
            logger.info("Discarding a citation-metric blob posing as an abstract")
            return None
        return summary or None
    return None


def _clean_crossref_abstract(value: str | None) -> str | None:
    if not value:
        return None
    text = html.unescape(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if _looks_like_metric_spam(text):
        logger.info("Discarding a citation-metric blob posing as an abstract")
        return None
    return text or None


def _ensure_aware(dt):
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def date_precision(value) -> str:
    """How precise a raw date string is: "day", "month" or "year"."""
    if not isinstance(value, str):
        return "day" if value else ""
    digits = value.strip()[:10]
    if len(digits) >= 10:
        return "day"
    if len(digits) >= 7:
        return "month"
    return "year" if len(digits) >= 4 else ""


def _parse_date(value):
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        try:
            return _ensure_aware(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except ValueError:
            try:
                return _ensure_aware(datetime.strptime(value, "%Y-%m-%d"))
            except ValueError:
                return None
    return None


def _is_number(value) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _dedupe_candidates(candidates: List[CandidateWork]) -> List[CandidateWork]:
    seen: set[str] = set()
    unique: List[CandidateWork] = []
    for candidate in candidates:
        key = work_key(candidate)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _matches_required_groups(haystack: str, groups: List[List[str]]) -> bool:
    return matches_groups(haystack, groups)


__all__ = ["CandidateFetcher"]
