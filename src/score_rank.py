from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .faiss_store import FaissIndex
from .citation_watch import citation_strength
from .models import CandidateWork, RankedWork
from .settings import ScoreScales, Settings
from .research_features import facet_ids
from .topic_matching import canonical_venue_name, normalize_text, research_priority
from .vectorizer import TextVectorizer
from .vectorizer import EmbeddingError
from .candidate_vectors import CandidateVectors
import requests

logger = logging.getLogger(__name__)


def rank_with_optional_aminer(ranker, candidates, enabled, deferred):
    """A failed optional AMiner batch never discards the required baseline ranking."""
    if not enabled:
        return ranker.rank(candidates)
    from .aminer_policy import aminer_only
    from .author_watch import work_key
    baseline = [w for w in candidates if not aminer_only(w)]
    optional = [w for w in candidates if aminer_only(w) and work_key(w) not in deferred]
    ranked = ranker.rank(baseline)
    if optional:
        try:
            ranked += ranker.rank(optional)
        except (requests.RequestException, EmbeddingError):
            deferred.update(work_key(w) for w in optional)
            logger.warning("AMiner candidate embedding batch deferred; existing source ranking continues")
    return sorted(ranked, key=lambda w: w.score, reverse=True)


@dataclass
class RankerArtifacts:
    index_path: Path
    profile_path: Path


class WorkRanker:
    def __init__(self, base_dir: Path | str, settings: Settings, vectorizer: TextVectorizer | None = None, *, cache_dir=None):
        self.base_dir = Path(base_dir)
        self.settings = settings
        self.vectorizer = vectorizer or TextVectorizer.from_settings(settings)
        self.artifacts = RankerArtifacts(
            index_path=self.base_dir / "data" / "faiss.index",
            profile_path=self.base_dir / "data" / "profile.json",
        )
        self.index = FaissIndex.load(self.artifacts.index_path)
        self.profile = self._load_profile()
        signature = getattr(self.vectorizer, "signature", settings.embedding.cache_signature())
        if self.profile.get("embedding_signature") and self.profile["embedding_signature"] != signature:
            raise EmbeddingError("Candidate encoder does not match the frozen profile")
        dim = self.profile.get("vector_dim") or settings.embedding.dimensions
        identity = json.dumps([signature, settings.embedding.base_url], sort_keys=True)
        self.vectorizer = CandidateVectors(self.vectorizer, cache_dir or self.base_dir / "data/cache/candidate-vectors",
            identity, dim, batch_size=settings.embedding.candidate_batch_size,
            split_budget=settings.embedding.candidate_split_budget)
        self.journal_metrics = self._load_journal_metrics()


    def _load_profile(self) -> dict:
        path = self.artifacts.profile_path
        if not path.exists():
            raise FileNotFoundError("Profile JSON not found; run profile build first.")
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_journal_metrics(self) -> Dict[str, float]:
        path = self.base_dir / "data" / "journal_metrics.csv"
        metrics: Dict[str, float] = {}
        if not path.exists():
            logger.warning("Journal metrics file not found: %s", path)
            return metrics
        prefix_candidates: Dict[str, List[float]] = {}
        try:
            with path.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    raw_title = (row.get("title") or "").strip()
                    title = normalize_text(raw_title)
                    canon = canonical_venue_name(raw_title)
                    sjr = row.get("sjr")
                    if not title or not sjr:
                        continue
                    try:
                        val = float(sjr)
                    except ValueError:
                        continue
                    metrics[title] = val
                    if canon:
                        metrics[canon] = val
                    if "/" in raw_title:
                        for part in raw_title.split("/"):
                            part_key = canonical_venue_name(part)
                            if len(part_key.split()) >= 2:
                                prefix_candidates.setdefault(part_key, []).append(val)
                    for sep in (":", " - "):
                        if sep in raw_title:
                            head = canonical_venue_name(raw_title.split(sep, 1)[0])
                            if len(head.split()) >= 2:
                                prefix_candidates.setdefault(head, []).append(val)
            for head, values in prefix_candidates.items():
                if head not in metrics and len(values) == 1:
                    metrics[head] = values[0]
        except Exception as exc:
            logger.warning("Failed to load journal metrics: %s", exc)
            return {}
        logger.info("Loaded %d journal SJR entries", len(metrics))
        return metrics

    def rank(self, candidates: List[CandidateWork]) -> List[RankedWork]:
        if not candidates:
            return []

        separator = getattr(self.vectorizer, "text_separator", "[SEP]")
        texts = [c.content_for_embedding(separator) for c in candidates]
        vectors = self.vectorizer.encode(texts)
        logger.info("Scoring %d candidate works", len(candidates))

        # Similarity is the mean over the nearest `neighbors` library items. Using
        # only the single nearest item let one accidental match against one paper
        # in the library spike a candidate's score.
        neighbors = max(1, int(getattr(self.settings.embedding, "neighbors", 5)))
        neighbors = min(neighbors, max(1, int(getattr(self.index, "ntotal", neighbors))))
        distances, indices = self.index.search(vectors, top_k=neighbors)
        weights = self.settings.scoring.weights
        thresholds = self.settings.scoring.thresholds
        scales = self.settings.scoring.scales

        index_items = getattr(self, "profile", {}).get("index_items", [])
        ranked: List[RankedWork] = []
        for row, (candidate, vector, distance) in enumerate(zip(candidates, vectors, distances)):
            raw_similarity = float(np.mean(distance)) if distance.size else 0.0
            nearest_similarity = float(distance[0]) if distance.size else 0.0
            row_indices = indices[row] if indices is not None else []
            if distance.size and len(row_indices) == len(distance) and index_items:
                adj_sims = []
                tier_weights = []
                core_hits = 0
                for d_val, n_idx in zip(distance, row_indices):
                    meta = index_items[int(n_idx)] if 0 <= int(n_idx) < len(index_items) else {}
                    comp = float(meta.get("completeness", 1.0)) if isinstance(meta, dict) else 1.0
                    tw = float(meta.get("tier_weight", 1.0)) if isinstance(meta, dict) else 1.0
                    if isinstance(meta, dict) and meta.get("is_core"):
                        core_hits += 1
                    # Dampen short title-only library vectors so they cannot inflate cosine similarity.
                    adj_sims.append(float(d_val) * comp)
                    tier_weights.append(max(tw, 0.1))
                weighted_mean = float(np.average(adj_sims, weights=tier_weights))
                core_bonus = 0.02 * (core_hits / max(len(adj_sims), 1))
                similarity = _clamp01(weighted_mean + core_bonus)
            else:
                similarity = raw_similarity
            profiles = getattr(self, "profile", {}).get("problem_profiles", {})
            problem_scores = {key: float(vector @ np.asarray(profile["centroid"])) for key, profile in profiles.items()}
            # NOT a classification. This is "closest facet centroid in embedding space",
            # used as a single grouping key for the diversity quota and as the affinity
            # term below. It says nothing about which direction the paper is actually
            # ON -- that is research_facets, which needs textual evidence. Displaying
            # this as a heading filed a 316L steel paper under "增材 TC4".
            primary_problem = max(problem_scores, key=problem_scores.get) if problem_scores else ""
            evidenced_facets = facet_ids(candidate, self.settings.research)
            affinity = problem_scores.get(primary_problem, similarity)
            semantic_score = _clamp01(
                0.4 * similarity + 0.6 * affinity if problem_scores else similarity
            )
            recency_score = _compute_recency(candidate.published, scales)
            citation_score, altmetric_score = _compute_metric(candidate, scales)
            journal_quality, journal_sjr = _journal_quality_score(
                candidate.venue, self.journal_metrics, scales
            )
            author_bonus = _bonus(candidate.authors, self.settings.scoring.whitelist_authors)
            venue_bonus = _venue_bonus(
                candidate.venue,
                self.settings.scoring.whitelist_venues,
            )

            # Every term above is in [0, 1], so with weights summing to 1.0 the
            # score is in [0, 1] and the label thresholds are directly comparable
            # across runs.
            score = (
                semantic_score * weights.similarity
                + recency_score * weights.recency
                + citation_score * weights.citations
                + altmetric_score * weights.altmetric
                + journal_quality * getattr(weights, "journal_quality", 0.0)
                + author_bonus * weights.author_bonus
                + venue_bonus * weights.venue_bonus
            )

            priority, multiplier = research_priority(candidate, self.settings.scoring)
            base_score = score
            score *= multiplier
            # Recorded for the report and for diagnostics, NOT added to the score.
            #
            # They used to be added here, after the bounded sum and after the
            # multiplier, so the total reached 1.09 (and 1.17 once feedback applied) --
            # while the design claimed twice over that the total was in [0,1] and that
            # the author and citation channels stayed out of the main ranking. Setting
            # scoring.weights.author_bonus to 0 only closed one of the two paths; these
            # bonuses come from config/authors.yaml and config/citations.yaml and kept
            # running. An out-of-range total also silently rescales the thresholds: a
            # watched-author paper effectively became must_read at 0.61, not 0.70.
            #
            # The signal is not lost. Papers found through the citation network and
            # papers by watched authors each have their own report channel, and they
            # still compete in the main ranking on relevance alone -- which is what
            # "channels do not enter the main ranking" was supposed to mean.
            watched_bonus = (self.settings.author_watch.score_bonus
                             if self.settings.author_watch.enabled and candidate.extra.get("watched_authors") else 0.0)
            citation_bonus = (citation_strength(candidate.extra) * self.settings.citation_watch.score_bonus
                              if self.settings.citation_watch.enabled else 0.0)
            score = _clamp01(score)
            legacy_score = score + (similarity - semantic_score) * weights.similarity * multiplier
            payload = candidate.model_dump()
            payload["extra"] = {
                **candidate.extra,
                "research_priority": priority,
                "priority_multiplier": multiplier,
                "base_score": base_score,
                "watched_author_bonus": watched_bonus,
                "citation_bonus": citation_bonus,
                "legacy_score": legacy_score,
                "semantic_score": semantic_score,
                "problem_scores": problem_scores,
                "primary_problem": primary_problem,
                "research_facets": evidenced_facets,
                "nearest_similarity": nearest_similarity,
                "score_components": {
                    "semantic": semantic_score,
                    "recency": recency_score,
                    "citations": citation_score,
                    "altmetric": altmetric_score,
                    "journal_quality": journal_quality,
                    "author_bonus": author_bonus,
                    "venue_bonus": venue_bonus,
                },
            }
            index_items = getattr(self, "profile", {}).get("index_items", [])
            nearest = int(indices[row][0]) if indices is not None else -1
            if 0 <= nearest < len(index_items):
                payload["extra"]["nearest_library_work"] = index_items[nearest]

            label = "ignore"
            if score >= thresholds.must_read:
                label = "must_read"
            elif score >= thresholds.consider:
                label = "consider"
            if candidate.extra.get("semantic_facets") and affinity < self.settings.research.semantic_min_similarity:
                label = "ignore"
                payload["extra"]["semantic_gate_failed"] = True

            ranked.append(
                RankedWork(
                    **payload,
                    score=score,
                    similarity=similarity,
                    recency_score=recency_score,
                    metric_score=citation_score,
                    author_bonus=author_bonus,
                    venue_bonus=venue_bonus,
                    journal_quality=journal_quality,
                    journal_sjr=journal_sjr,
                    label=label,
                )
            )
        ranked.sort(key=lambda w: w.score, reverse=True)
        return ranked


def _clamp01(value: float) -> float:
    if value != value:  # NaN
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _bonus(values: List[str], whitelist: List[str]) -> float:
    whitelist_lower = {normalize_text(v) for v in whitelist}
    for value in values:
        if value and normalize_text(value) in whitelist_lower:
            return 1.0
    return 0.0


def _venue_lookup_keys(venue: str) -> List[str]:
    keys = [canonical_venue_name(venue), normalize_text(venue)]
    if "/" in venue:
        for part in venue.split("/"):
            ck = canonical_venue_name(part)
            if len(ck.split()) >= 2:
                keys.append(ck)
    return [k for k in dict.fromkeys(keys) if k]


def _venue_bonus(venue: Optional[str], whitelist: List[str]) -> float:
    if not venue:
        return 0.0
    whitelist_keys = {k for v in whitelist for k in _venue_lookup_keys(v)}
    if any(k in whitelist_keys for k in _venue_lookup_keys(venue)):
        return 1.0
    return 0.0


def _journal_quality_score(
    venue: Optional[str], metrics: Dict[str, float], scales: ScoreScales
) -> Tuple[float, Optional[float]]:
    """Map SJR onto [0, 1] between a floor and a ceiling.

    The previous version returned max(log1p(sjr), 1.0) and also returned 1.0 for
    unknown venues, so nearly every candidate received the identical value and the
    term discriminated nothing while still consuming its full weight.
    """
    if not venue:
        return scales.journal_unknown, None
    value = None
    for key in _venue_lookup_keys(venue):
        if key in metrics:
            value = metrics[key]
            break
    if value is None:
        return scales.journal_unknown, None
    low = float(np.log1p(scales.sjr_floor))
    high = float(np.log1p(scales.sjr_ceiling))
    score = (float(np.log1p(value)) - low) / (high - low)
    return _clamp01(score), float(value)


def _compute_recency(published: datetime | None, scales: ScoreScales) -> float:
    """Continuous exponential decay.

    The previous step function dropped from 0.4 to 0.1 between day 30 and day 31,
    a 4x penalty for one day of age.
    """
    if not published:
        return 0.0
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    delta_days = max((now - published).total_seconds() / 86400.0, 0.0)
    half_life = scales.recency_half_life_days
    return _clamp01(float(np.exp(-np.log(2.0) * delta_days / half_life)))


def _compute_metric(candidate: CandidateWork, scales: ScoreScales) -> Tuple[float, float]:
    """Saturating citation and altmetric scores.

    log1p(citations) is unbounded: at the previous weight of 0.08 a paper with 200
    citations gained +0.42 while the entire semantic term could contribute at most
    0.68, so citation count could outrank topical relevance. In a feed whose whole
    purpose is new work -- which has zero citations by construction -- that is
    backwards. Saturating at `citation_saturation` keeps the term a tie-breaker.
    """
    citations = float(candidate.metrics.get("cited_by", candidate.metrics.get("is-referenced-by", 0.0)))
    altmetric = float(candidate.metrics.get("altmetric", 0.0))
    citation_score = _clamp01(np.log1p(max(citations, 0.0)) / np.log1p(scales.citation_saturation))
    altmetric_score = _clamp01(np.log1p(max(altmetric, 0.0)) / np.log1p(scales.altmetric_saturation))
    return citation_score, altmetric_score


__all__ = ["WorkRanker"]
