"""Semantic Scholar-style contrastive positive/negative prototype Rocchio reranker.

Explicit 'irrelevant' clicks previously suppressed only that exact DOI while leaving
embedding space untouched, so near-identical off-topic papers (e.g. pure grain-growth
characterization, medical Ti coatings, or uncalibrated crystal-plasticity studies)
kept scoring well week after week. Meanwhile, 50+ real post-delivery Zotero saves
represent verified high-value positive prototypes.

This module builds normalized positive and negative prototype matrices in the exact
same vector space as the candidate encoder and applies a bounded contrastive Rocchio
margin adjustment:
  - Penalizes candidates whose top-2 similarity to rejected papers exceeds the
    configured threshold AND exceeds their similarity to positive prototypes /
    nearest library neighbors (unless protected by an authoritative core rule);
  - Gently boosts candidates strongly aligned with post-delivery saved / explicit
    positive prototypes and well separated from negative prototypes.
"""
from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import requests

from .lineage import norm_doi
from .metadata_enrich import _extract_openalex_abstract
from .models import RankedWork
from .research_features import FeedbackEntry, normalize_doi
from .settings import Settings
from .storage import ProfileStorage
from .topic_matching import matches_any, matches_groups
from .zotero_local import EXCLUDED_TYPES

logger = logging.getLogger(__name__)

TAG_RE = re.compile(r"<[^>]+>")
ARTICLE_RE = re.compile(r"<article\b.*?</article>", re.S | re.I)
TITLE_RE = re.compile(r'<a\s+class="title"[^>]*>(.*?)(?:<span\s+class="yr">|</a>)', re.S | re.I)
ABS_LEAD_RE = re.compile(r'<div\s+class="abs">\s*<span\s+class="lead">(.*?)</span>(?:\s*<span\s+class="rest">(.*?)</span>)?\s*</div>', re.S | re.I)
DOI_LINK_RE = re.compile(r'href="https://doi\.org/([^"#?]+)"', re.I)


def _strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub(" ", raw or ""))).strip()


def _harvest_local_report_texts(base_dir: Path, wanted_dois: set[str]) -> Dict[str, Tuple[str, str]]:
    """Extract (title, abstract) for feedback DOIs from archived HTML reports and shadow ledgers."""
    found: Dict[str, Tuple[str, str]] = {}
    if not wanted_dois:
        return found

    reports_dir = base_dir / "reports"
    if reports_dir.is_dir():
        for html_path in sorted(reports_dir.glob("report-*.html"), reverse=True):
            if len(found) >= len(wanted_dois):
                break
            try:
                page = html_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for block in ARTICLE_RE.findall(page):
                m_doi = DOI_LINK_RE.search(block)
                if not m_doi:
                    continue
                doi = norm_doi(m_doi.group(1))
                if doi not in wanted_dois or doi in found:
                    continue
                m_title = TITLE_RE.search(block)
                title = _strip_html(m_title.group(1)) if m_title else ""
                if not title:
                    continue
                m_abs = ABS_LEAD_RE.search(block)
                abstract = ""
                if m_abs:
                    abstract = _strip_html((m_abs.group(1) or "") + " " + (m_abs.group(2) or ""))
                found[doi] = (title, abstract)

    shadow_dir = base_dir / "data" / "watch-state" / "aminer-shadow"
    if shadow_dir.is_dir() and len(found) < len(wanted_dois):
        for jpath in sorted(shadow_dir.glob("*.json"), reverse=True):
            try:
                payload = json.loads(jpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rows = payload.get("items") if isinstance(payload, dict) else []
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                doi = norm_doi(row.get("doi"))
                title = str(row.get("title") or "").strip()
                if doi in wanted_dois and doi not in found and title:
                    found[doi] = (title, str(row.get("abstract") or "").strip())
    return found


def _resolve_openalex_feedback_texts(
    dois: Sequence[str],
    settings: Settings,
    session: Optional[requests.Session] = None,
) -> Dict[str, Tuple[str, str]]:
    """Batch-resolve missing feedback DOI titles/abstracts from OpenAlex."""
    usable = [d for d in dict.fromkeys(dois) if d and "|" not in d and "," not in d]
    if not usable or not settings.sources.openalex.enabled:
        return {}
    http = session or requests.Session()
    out: Dict[str, Tuple[str, str]] = {}
    for start in range(0, len(usable), 40):
        chunk = usable[start:start + 40]
        params = {
            "filter": "doi:" + "|".join("https://doi.org/" + d for d in chunk),
            "per-page": len(chunk),
            "select": "doi,display_name,abstract_inverted_index",
            "mailto": settings.sources.openalex.mailto,
        }
        try:
            resp = http.get("https://api.openalex.org/works", params=params, timeout=15)
            if resp.status_code != 200:
                break
            rows = (resp.json() or {}).get("results") or []
        except Exception as exc:
            logger.debug("Feedback text lookup skipped: %s", exc)
            break
        for row in rows:
            if not isinstance(row, dict):
                continue
            d = norm_doi(row.get("doi"))
            title = str(row.get("display_name") or "").strip()
            ab = _extract_openalex_abstract(row) or ""
            if d and title:
                out[d] = (title, ab)
    return out


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


class ContrastiveFeedbackScorer:
    """Computes bounded contrastive Rocchio adjustments over ranked works."""

    def __init__(
        self,
        pos_vectors: np.ndarray,
        neg_vectors: np.ndarray,
        neg_meta: List[dict],
        settings: Settings,
    ):
        self.pos_vectors = _normalize_rows(pos_vectors.astype(np.float32)) if pos_vectors.size else np.zeros((0, 0), dtype=np.float32)
        self.neg_vectors = _normalize_rows(neg_vectors.astype(np.float32)) if neg_vectors.size else np.zeros((0, 0), dtype=np.float32)
        self.neg_meta = neg_meta
        self.config = settings.research
        self.authoritative_rules = [
            rule
            for rule in (settings.scoring.research_priorities or [])
            if getattr(rule, "authoritative", False)
        ]

    @classmethod
    def from_environment(
        cls,
        base_dir: Path | str,
        storage: ProfileStorage,
        feedback_entries: Iterable[FeedbackEntry],
        vectorizer,
        settings: Settings,
        *,
        session: Optional[requests.Session] = None,
    ) -> "ContrastiveFeedbackScorer":
        base = Path(base_dir)
        entries = list(feedback_entries)
        pos_dois = {
            normalize_doi(e.doi)
            for e in entries
            if e.doi and e.rating in {"direct", "transferable", "mechanism"} and not e.scope
        }
        neg_dois = sorted({
            normalize_doi(e.doi)
            for e in entries
            if e.doi and (e.rating == "irrelevant" or e.applicability == "hold") and not e.scope
        })

        # Load positive vectors straight from profile.sqlite (zero API calls).
        keyed_blobs = dict(storage.fetch_all_embeddings())
        expected_dim = int(getattr(vectorizer, "dim", 0) or settings.embedding.dimensions or 0)
        core_cols = set(settings.zotero.local.core_collection_keys or [])
        pos_list: List[np.ndarray] = []
        core_fallback: List[np.ndarray] = []
        for item in storage.iter_items():
            if (item.raw or {}).get("data", {}).get("itemType") in EXCLUDED_TYPES:
                continue
            blob = keyed_blobs.get(item.key)
            if not blob:
                continue
            vec = np.frombuffer(blob, dtype=np.float32)
            if expected_dim and vec.size != expected_dim:
                continue
            if not pos_list and not core_fallback and not expected_dim:
                expected_dim = int(vec.size)
            elif vec.size != expected_dim:
                continue
            doi = normalize_doi(item.doi)
            if doi and doi in pos_dois:
                pos_list.append(vec)
            elif core_cols and (set(item.collections) & core_cols):
                core_fallback.append(vec)

        if len(pos_list) < 10 and core_fallback:
            pos_list.extend(core_fallback[: max(0, 40 - len(pos_list))])

        # Resolve negative prototype texts (cached on disk + harvested from local reports + OpenAlex).
        cache_path = base / "data" / "cache" / "feedback-texts.json"
        cached_texts: Dict[str, dict] = {}
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cached_texts = raw
            except (OSError, ValueError):
                cached_texts = {}

        missing_neg = [d for d in neg_dois if not (cached_texts.get(d) or {}).get("title")]
        dirty = False
        if missing_neg:
            harvested = _harvest_local_report_texts(base, set(missing_neg))
            for d, (t, ab) in harvested.items():
                cached_texts[d] = {"title": t, "abstract": ab}
                dirty = True
            still_missing = [d for d in missing_neg if d not in harvested]
            if still_missing:
                oa_texts = _resolve_openalex_feedback_texts(still_missing, settings, session=session)
                for d, (t, ab) in oa_texts.items():
                    cached_texts[d] = {"title": t, "abstract": ab}
                    dirty = True
        if dirty:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cached_texts, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError:
                pass

        separator = getattr(vectorizer, "text_separator", "\n")
        neg_texts: List[str] = []
        neg_meta: List[dict] = []
        for d in neg_dois:
            row = cached_texts.get(d) or {}
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            abstract = str(row.get("abstract") or "").strip()
            neg_texts.append(separator.join(filter(None, [title, abstract])))
            neg_meta.append({"doi": d, "title": title})

        neg_mat = vectorizer.encode(neg_texts) if neg_texts else np.zeros((0, 0), dtype=np.float32)
        pos_mat = np.vstack(pos_list) if pos_list else np.zeros((0, 0), dtype=np.float32)
        logger.info(
            "Contrastive Rocchio prototypes ready: %d positive, %d negative",
            pos_mat.shape[0] if pos_mat.size else 0,
            neg_mat.shape[0] if neg_mat.size else 0,
        )
        return cls(pos_mat, neg_mat, neg_meta, settings)

    def apply(self, works: Sequence[RankedWork], vectorizer, thresholds) -> List[RankedWork]:
        works_list = list(works)
        if not works_list or not getattr(self.config, "contrastive_feedback_enabled", True):
            return works_list
        if not self.pos_vectors.size and not self.neg_vectors.size:
            return works_list

        separator = getattr(vectorizer, "text_separator", "\n")
        cand_vecs = _normalize_rows(
            vectorizer.encode([w.content_for_embedding(separator) for w in works_list]).astype(np.float32)
        )
        dim = cand_vecs.shape[1]
        has_pos = self.pos_vectors.size > 0 and self.pos_vectors.shape[1] == dim
        has_neg = self.neg_vectors.size > 0 and self.neg_vectors.shape[1] == dim
        if not has_pos and not has_neg:
            return works_list

        pos_sims = cand_vecs @ self.pos_vectors.T if has_pos else None
        neg_sims = cand_vecs @ self.neg_vectors.T if has_neg else None

        tau_neg = float(getattr(self.config, "contrastive_neg_threshold", 0.58))
        max_pen = float(getattr(self.config, "contrastive_max_penalty", 0.12))
        max_boost = float(getattr(self.config, "contrastive_max_boost", 0.05))

        adjusted: List[RankedWork] = []
        for idx, work in enumerate(works_list):
            pos_top = 0.0
            if pos_sims is not None and pos_sims.shape[1] > 0:
                k_pos = min(3, pos_sims.shape[1])
                top_p = np.partition(pos_sims[idx], -k_pos)[-k_pos:]
                pos_top = float(np.mean(top_p))

            neg_max = 0.0
            neg_top2 = 0.0
            nearest_neg: Optional[dict] = None
            if neg_sims is not None and neg_sims.shape[1] > 0:
                best_j = int(np.argmax(neg_sims[idx]))
                neg_max = float(neg_sims[idx, best_j])
                k_neg = min(2, neg_sims.shape[1])
                neg_top2 = float(np.mean(np.partition(neg_sims[idx], -k_neg)[-k_neg:]))
                if best_j < len(self.neg_meta):
                    nearest_neg = {
                        "doi": self.neg_meta[best_j]["doi"],
                        "title": self.neg_meta[best_j]["title"],
                        "similarity": round(neg_max, 4),
                    }

            lib_anchor = max(float(work.extra.get("nearest_similarity") or 0.0), pos_top)
            is_authoritative = any(
                matches_groups(
                    work.title if getattr(rule, "match_fields", "title_abstract") == "title"
                    else f"{work.title} {work.abstract or ''}",
                    rule.required_groups,
                )
                and not (getattr(rule, "unless_title_terms", None) and matches_any(work.title, rule.unless_title_terms))
                for rule in self.authoritative_rules
            )

            delta = 0.0
            # 1) Negative prototype suppression when candidate sits inside a rejected cluster
            # and is not protected by an authoritative core rule or a stronger positive anchor.
            if has_neg and not is_authoritative and neg_top2 >= tau_neg and neg_max > lib_anchor - 0.02:
                strength = min(1.0, max(0.0, (neg_top2 - tau_neg) / 0.18))
                margin = min(1.0, max(0.0, (neg_max - lib_anchor + 0.05) / 0.10))
                delta -= max_pen * strength * margin

            # 2) Positive Rocchio boost when strongly aligned with saved/liked papers
            # and cleanly separated from rejected papers.
            if has_pos and pos_top >= 0.62 and (not has_neg or pos_top - neg_top2 >= 0.06):
                boost_strength = min(1.0, max(0.0, (pos_top - 0.62) / 0.18))
                delta += max_boost * boost_strength

            if abs(delta) < 1e-6:
                adjusted.append(work)
                continue

            new_score = max(0.0, min(1.0, float(work.score) + delta))
            # Contrastive adjustment never promotes a paper's label to a higher tier.
            tier_rank = {"ignore": 0, "consider": 1, "must_read": 2}
            if delta < 0:
                cand_label = (
                    "must_read"
                    if new_score >= thresholds.must_read
                    else "consider"
                    if new_score >= thresholds.consider
                    else "ignore"
                )
                label = cand_label if tier_rank.get(cand_label, 0) <= tier_rank.get(work.label, 0) else work.label
            else:
                label = work.label
            if work.extra.get("semantic_gate_failed") or work.extra.get("feedback_suppressed"):
                label = "ignore"
            extra = {
                **work.extra,
                "contrastive_adjustment": round(delta, 4),
                "positive_prototype_sim": round(pos_top, 4),
            }
            if nearest_neg and delta < 0:
                extra["nearest_negative_work"] = nearest_neg
            adjusted.append(work.model_copy(update={"score": new_score, "label": label, "extra": extra}))

        adjusted.sort(key=lambda w: w.score, reverse=True)
        return adjusted


__all__ = ["ContrastiveFeedbackScorer"]
