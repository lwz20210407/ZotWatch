from __future__ import annotations

from html import escape
import logging
import re
from typing import Iterable, List, Optional
from urllib.parse import urlencode

import requests

from .lineage import norm_doi
from .models import RankedWork
from .settings import Settings

logger = logging.getLogger(__name__)

API_BASE = "https://api.zotero.org"
COLLECTION_NAME = "AI Suggested"
ZOTERO_KEY_RE = re.compile(r"^[A-Z0-9]{8}$")


def zotero_select_url(item_key: str | None) -> str:
    key = str(item_key or "").strip()
    return f"zotero://select/library/items/{key}" if ZOTERO_KEY_RE.fullmatch(key) else ""


def _split_creator(full_name: str) -> dict:
    cleaned = " ".join(str(full_name or "").split()).strip()
    if not cleaned:
        return {}
    if "," in cleaned:
        last, first = [p.strip() for p in cleaned.split(",", 1)]
        return {"creatorType": "author", "firstName": first, "lastName": last or cleaned}
    if re.search(r"[\u4e00-\u9fff]", cleaned) and " " not in cleaned:
        return {"creatorType": "author", "name": cleaned}
    parts = cleaned.rsplit(" ", 1)
    if len(parts) == 2:
        return {"creatorType": "author", "firstName": parts[0], "lastName": parts[1]}
    return {"creatorType": "author", "name": cleaned}


def _clean_ris_line(value: object) -> str:
    return re.sub(r"[\r\n]+", " ", str(value or "")).strip()


def work_to_ris(work: RankedWork) -> str:
    """Format a RankedWork as a standard UTF-8 RIS record carrying ZotWatch's Chinese digest."""
    extra = work.extra or {}
    is_preprint = (work.source or "").lower() in {"arxiv", "biorxiv", "medrxiv"}
    lines = [f"TY  - {'UNPB' if is_preprint else 'JOUR'}"]
    if work.title:
        lines.append(f"TI  - {_clean_ris_line(work.title)}")
    for author in work.authors or []:
        cleaned = _clean_ris_line(author)
        if cleaned:
            lines.append(f"AU  - {cleaned}")
    if work.venue:
        lines.append(f"T2  - {_clean_ris_line(work.venue)}")
        lines.append(f"JO  - {_clean_ris_line(work.venue)}")
    if work.published:
        lines.append(f"PY  - {work.published.year}")
        precision = extra.get("date_precision") or "day"
        if precision == "day":
            lines.append(f"DA  - {work.published.strftime('%Y/%m/%d/')}")
        elif precision == "month":
            lines.append(f"DA  - {work.published.strftime('%Y/%m//')}")
    elif extra.get("publication_year"):
        lines.append(f"PY  - {_clean_ris_line(extra['publication_year'])}")
    if extra.get("volume"):
        lines.append(f"VL  - {_clean_ris_line(extra['volume'])}")
    if extra.get("issue"):
        lines.append(f"IS  - {_clean_ris_line(extra['issue'])}")
    if extra.get("pages"):
        lines.append(f"SP  - {_clean_ris_line(extra['pages'])}")
    doi = norm_doi(work.doi)
    if doi:
        lines.append(f"DO  - {doi}")
    if work.url:
        lines.append(f"UR  - {_clean_ris_line(work.url)}")
    if work.abstract:
        lines.append(f"AB  - {_clean_ris_line(work.abstract)}")
    lines.append("KW  - ZotWatch")
    if work.label:
        lines.append(f"KW  - ZotWatch:{work.label}")
    for facet in extra.get("research_facets") or []:
        lines.append(f"KW  - {_clean_ris_line(facet)}")

    note_parts: List[str] = []
    if extra.get("title_zh"):
        note_parts.append(f"【中文标题】{_clean_ris_line(extra['title_zh'])}")
    if extra.get("tldr_zh"):
        note_parts.append(f"【一句话结论】{_clean_ris_line(extra['tldr_zh'])}")
    pills = [p.get("label") for p in (extra.get("mechanics_pills") or []) if isinstance(p, dict) and p.get("label")]
    if pills:
        note_parts.append(f"【力学参数卡】{' ｜ '.join(_clean_ris_line(p) for p in pills)}")
    nearest = (extra.get("nearest_library_work") or {}).get("title")
    if nearest:
        note_parts.append(f"【库内锚点】{_clean_ris_line(nearest)} (相关度 {work.score:.2f})")
    if note_parts:
        lines.append(f"N1  - {' '.join(note_parts)}")
    lines.append("ER  - ")
    return "\r\n".join(lines) + "\r\n"


def works_to_ris(works: Iterable[RankedWork]) -> str:
    return "\r\n".join(work_to_ris(w) for w in works)


def coins_query(work: RankedWork) -> str:
    """Build OpenURL Z39.88 COinS query string so Zotero Connector detects every card."""
    extra = work.extra or {}
    params: List[tuple[str, str]] = [
        ("ctx_ver", "Z39.88-2004"),
        ("rft_val_fmt", "info:ofi/fmt:kev:mtx:journal"),
        ("rft.genre", "preprint" if (work.source or "").lower() in {"arxiv", "biorxiv", "medrxiv"} else "article"),
    ]
    if work.title:
        params.append(("rft.atitle", _clean_ris_line(work.title)))
    if work.venue:
        params.append(("rft.jtitle", _clean_ris_line(work.venue)))
    if work.published:
        precision = extra.get("date_precision") or "day"
        date_str = (
            work.published.strftime("%Y")
            if precision == "year"
            else work.published.strftime("%Y-%m")
            if precision == "month"
            else work.published.strftime("%Y-%m-%d")
        )
        params.append(("rft.date", date_str))
    elif extra.get("publication_year"):
        params.append(("rft.date", str(extra["publication_year"])))
    if extra.get("volume"):
        params.append(("rft.volume", str(extra["volume"])))
    if extra.get("issue"):
        params.append(("rft.issue", str(extra["issue"])))
    if extra.get("pages"):
        params.append(("rft.pages", str(extra["pages"])))
    doi = norm_doi(work.doi)
    if doi:
        params.append(("rft_id", f"info:doi/{doi}"))
    if work.url:
        params.append(("rft_id", _clean_ris_line(work.url)))
    for author in (work.authors or [])[:12]:
        cleaned = _clean_ris_line(author)
        if cleaned:
            params.append(("rft.au", cleaned))
    return urlencode(params)


def _child_note_html(work: RankedWork, note_template: str | None = None) -> str:
    if note_template:
        return escape(note_template.format(**work.model_dump()))
    extra = work.extra or {}
    rows = [f"<p><strong>ZotWatch 推荐相关度：</strong>{work.score:.3f} ({escape(work.label)})</p>"]
    if extra.get("title_zh"):
        rows.append(f"<p><strong>中文标题：</strong>{escape(str(extra['title_zh']))}</p>")
    if extra.get("tldr_zh"):
        rows.append(f"<p><strong>一句话结论：</strong>{escape(str(extra['tldr_zh']))}</p>")
    pills = [p.get("label") for p in (extra.get("mechanics_pills") or []) if isinstance(p, dict) and p.get("label")]
    if pills:
        rows.append(f"<p><strong>力学适用域：</strong>{escape(' · '.join(str(p) for p in pills))}</p>")
    nearest = (extra.get("nearest_library_work") or {}).get("title")
    if nearest:
        rows.append(f"<p><strong>最接近库内文献：</strong>{escape(str(nearest))}</p>")
    return "".join(rows)


class ZoteroPusher:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = requests.Session()
        api_key = settings.zotero.api.api_key()
        self.session.headers.update(
            {
                "Zotero-API-Version": "3",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "ZotWatcher/0.1",
                "Content-Type": "application/json",
            }
        )
        self.base_url = f"{API_BASE}/users/{settings.zotero.api.user_id}"
        self._collection_key: Optional[str] = None

    def _existing_collection_dois(self, collection_key: str) -> set[str]:
        existing: set[str] = set()
        try:
            resp = self.session.get(
                f"{self.base_url}/collections/{collection_key}/items/top",
                params={"limit": 100, "format": "json"},
                timeout=20,
            )
            if resp.status_code == 200:
                for row in resp.json():
                    doi = norm_doi((row.get("data") or {}).get("DOI"))
                    if doi:
                        existing.add(doi)
        except requests.RequestException as exc:
            logger.debug("Could not inspect existing Zotero collection items: %s", exc)
        return existing

    def push(self, works: Iterable[RankedWork], note_template: str | None = None) -> None:
        works_list = list(works)
        if not works_list:
            logger.info("No works provided for Zotero push")
            return
        collection_key = self._ensure_collection()
        existing_dois = self._existing_collection_dois(collection_key)
        items_payload: List[dict] = []
        pushed_works: List[RankedWork] = []

        for work in works_list:
            doi = norm_doi(work.doi)
            if doi and doi in existing_dois:
                continue
            extra = work.extra or {}
            is_preprint = (work.source or "").lower() in {"arxiv", "biorxiv", "medrxiv"}
            creators = [c for c in (_split_creator(a) for a in (work.authors or [])) if c]
            date_str = ""
            if work.published:
                precision = extra.get("date_precision") or "day"
                date_str = (
                    work.published.strftime("%Y")
                    if precision == "year"
                    else work.published.strftime("%Y-%m")
                    if precision == "month"
                    else work.published.strftime("%Y-%m-%d")
                )
            elif extra.get("publication_year"):
                date_str = str(extra["publication_year"])

            tags = [{"tag": "ZotWatcher"}, {"tag": work.label}]
            for facet in (extra.get("research_facets") or [])[:6]:
                tags.append({"tag": str(facet)})

            entry: dict = {
                "itemType": "preprint" if is_preprint else "journalArticle",
                "title": work.title,
                "creators": creators,
                "abstractNote": work.abstract or "",
                "date": date_str,
                "DOI": doi,
                "url": work.url or (f"https://doi.org/{doi}" if doi else ""),
                "tags": tags,
                "collections": [collection_key],
            }
            if not is_preprint:
                entry["publicationTitle"] = work.venue or ""
                if extra.get("volume"):
                    entry["volume"] = str(extra["volume"])
                if extra.get("issue"):
                    entry["issue"] = str(extra["issue"])
                if extra.get("pages"):
                    entry["pages"] = str(extra["pages"])
            else:
                entry["repository"] = work.venue or work.source

            items_payload.append(entry)
            pushed_works.append(work)
            if doi:
                existing_dois.add(doi)

        if not items_payload:
            logger.info("All candidate items already exist in Zotero collection %s", collection_key)
            return

        url = f"{self.base_url}/items"
        child_notes: List[dict] = []
        for start in range(0, len(items_payload), 50):
            batch_items = items_payload[start:start + 50]
            batch_works = pushed_works[start:start + 50]
            logger.info("Pushing %d bibliographic items to Zotero", len(batch_items))
            resp = self.session.post(url, json=batch_items, timeout=30)
            resp.raise_for_status()
            body = resp.json() if resp.content else {}
            successful = body.get("successful") if isinstance(body, dict) else {}
            if isinstance(successful, dict):
                for idx_str, created_obj in successful.items():
                    try:
                        local_idx = int(idx_str)
                    except (TypeError, ValueError):
                        continue
                    parent_key = ((created_obj or {}).get("data") or {}).get("key") or (created_obj or {}).get("key")
                    if parent_key and 0 <= local_idx < len(batch_works):
                        w = batch_works[local_idx]
                        child_notes.append({
                            "itemType": "note",
                            "parentItem": parent_key,
                            "note": _child_note_html(w, note_template),
                            "tags": [{"tag": "ZotWatcher"}],
                        })

        for start in range(0, len(child_notes), 50):
            resp = self.session.post(url, json=child_notes[start:start + 50], timeout=30)
            resp.raise_for_status()
        logger.info("Successfully pushed %d items (+%d digest notes) to Zotero collection %s",
                    len(items_payload), len(child_notes), collection_key)

    def _ensure_collection(self) -> str:
        if self._collection_key:
            return self._collection_key
        collections_url = f"{self.base_url}/collections"
        resp = self.session.get(collections_url, params={"limit": 100}, timeout=20)
        resp.raise_for_status()
        for collection in resp.json():
            data = collection.get("data", {})
            if data.get("name") == COLLECTION_NAME:
                self._collection_key = data.get("key")
                return self._collection_key

        logger.info("Creating Zotero collection '%s'", COLLECTION_NAME)
        resp = self.session.post(collections_url, json=[{"name": COLLECTION_NAME}], timeout=20)
        resp.raise_for_status()
        body = resp.json()
        created = body[0] if isinstance(body, list) and body else body
        self._collection_key = (
            (created.get("successful", {}).get("0", {}).get("data", {}).get("key"))
            if isinstance(created, dict)
            else None
        )
        if not self._collection_key:
            raise RuntimeError("Failed to create or retrieve Zotero collection")
        return self._collection_key


__all__ = ["ZoteroPusher", "work_to_ris", "works_to_ris", "coins_query", "zotero_select_url"]
