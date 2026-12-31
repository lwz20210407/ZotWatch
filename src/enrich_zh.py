"""Chinese title and a one-sentence TLDR for each paper.

Borrowed from how commercial literature feeds present results: Semantic Scholar's
TLDR is what makes a list scannable, because a truncated abstract still forces you
to read prose to find out what the paper did. One sentence stating the object,
the method and the finding lets you triage twenty papers in a minute.

Both fields come from a single chat call per paper batch and are cached on disk by
a hash of title+abstract, so a paper is only ever paid for once. Everything is
best-effort: a failure leaves the English title and no TLDR rather than breaking
the digest.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import requests

from .http_utils import request_with_retry

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是材料与冲击动力学方向的科研助手。对每篇论文输出三项：

1. title_zh：标题的简体中文翻译。
2. tldr：一句话中文概括，30-50 字，必须说清「对什么材料/对象、用什么方法、得到什么
   结果」。禁止「本文研究了…」「具有重要意义」这类空话。没有摘要时根据标题克制概括。
3. abstract_zh：摘要的完整简体中文翻译。逐句译全，不许概括、不许删句、不许添话；
   原文没有的结论不能写。没有摘要时输出空字符串。

三项共同的术语规则：专业术语用标准中文译法（应力三轴度、Lode 参数、延性断裂、
绝热剪切带、本构模型、颈缩后硬化、网格客观性、弹道极限）；合金牌号、化学式、模型名、
缩写和数值单位保留原文（Ti-6Al-4V、TC4、DP800、LPBF、SHPB、DIC、GTN、Johnson-Cook、
200-600 m/s）。

严格输出 JSON 对象：
{"items": [{"i": 0, "source_title": "...", "title_zh": "...", "tldr": "...", "abstract_zh": "..."}]}
逐条原样复制输入的整数 i 和英文 title（写入 source_title），不得重新编号。
items 顺序与输入一致、长度一致。abstract_zh 不能照抄英文原文。"""

CJK = re.compile(r"[㐀-鿿]")


# Bump when the prompt or the model changes: a cached translation produced by a
# different prompt is not the translation this code would produce now.
PROMPT_VERSION = 3

# Long enough that no real abstract is cut. Crossref and OpenAlex abstracts top out
# around 4k characters; this leaves headroom and still bounds the request.
ABSTRACT_LIMIT = 12000


def _key(title: str, abstract: Optional[str], model: str = "") -> str:
    """Identity of a translation request: the full text, the prompt and the model.

    The abstract used to be truncated to 1200 characters before hashing, which is not a
    hash collision but a deliberate one: two papers sharing a title and a 1200-character
    prefix got the same key and the second silently received the first one's Chinese
    text. Measured on this library, 80% of abstracts are longer than 1200 characters, so
    for most of the corpus the key was effectively title-only.
    """
    raw = "\x00".join([
        (title or "").strip(),
        (abstract or "").strip(),
        model or "",
        str(PROMPT_VERSION),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _parse(content: str) -> List[dict]:
    """Pull whatever rows the reply contains; the caller matches them by index.

    An earlier version demanded exactly one row per input and discarded the whole
    batch otherwise. A single dropped row then cost eight papers their Chinese
    title, TLDR and abstract -- which is what happened on 2026-09-19, where one
    batch returned 7 of 8 and 8 of 27 papers ended up English-only.
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.S)
    # Some models prepend reasoning; take the outermost JSON value.
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start == -1 or end == -1:
            continue
        try:
            parsed = json.loads(text[start : end + 1])
        except ValueError:
            continue
        rows = parsed.get("items") if isinstance(parsed, dict) else parsed
        if isinstance(rows, list) and rows:
            return rows
    raise ValueError("no JSON payload in reply")


def _valid_translation(row, abstract) -> bool:
    """Reject partial records, including an English abstract in a Chinese field."""
    if not isinstance(row, dict):
        return False
    for field in ("title_zh", "tldr", "abstract_zh"):
        text = row.get(field, "")
        if not isinstance(text, str):
            return False
        if field == "abstract_zh" and not (abstract or "").strip():
            if text.strip():
                return False
            continue
        if not CJK.search(text):
            return False
        if field == "abstract_zh" and len(CJK.findall(text)) * 10 < len(text.strip()):
            return False
    return True


class ChineseEnricher:
    def __init__(self, config, cache_path: Path | str):
        self.config = config
        self.cache_path = Path(cache_path)
        self.cache: Dict[str, dict] = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logger.warning("Ignoring unreadable enrichment cache: %s", exc)
        self._local = threading.local()
        self._dirty = False

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled and os.getenv(self.config.api_key_env, ""))

    @property
    def _http(self) -> requests.Session:
        # One session per thread: chunks are translated concurrently, and a Session
        # is not documented as safe to share between threads.
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
            session.headers.update({
                "Authorization": f"Bearer {os.getenv(self.config.api_key_env, '')}",
                "Content-Type": "application/json",
            })
        return session

    def _post(self, batch: List[dict], attempts: int = 3) -> List[dict]:
        # The abstract used to be cut to 2000 characters before being sent, so "full
        # abstract translation" was false for long ones: measured on a real issue, 51 of
        # 407 abstracts were truncated, the worst losing 46.9% of its text -- and the
        # card showed the COMPLETE English abstract right beside the half-finished
        # Chinese one, with nothing to say it stopped early. The cap is now high enough
        # that no real abstract reaches it, and anything that somehow does is logged.
        payload = []
        for i, row in enumerate(batch):
            abstract = (row.get("abstract") or "").strip()
            if len(abstract) > ABSTRACT_LIMIT:
                logger.warning("Abstract of %r is %d chars; translating the first %d",
                               (row.get("title") or "")[:60], len(abstract), ABSTRACT_LIMIT)
                abstract = abstract[:ABSTRACT_LIMIT]
            payload.append({"i": i, "title": row["title"], "abstract": abstract})
        response = request_with_retry(
            self._http, "POST",
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            logger=logger, context=f"enrich({len(batch)} papers)", attempts=attempts,
            json={
                "model": self.config.model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                "temperature": 0.2,
                # Scaled to the text actually sent, not to the batch size. A flat
                # 900 tokens per item was fine while abstracts were cut at 2000
                # characters; now that they are sent whole, a fixed budget would just
                # move the truncation from the input to the output. Chinese needs
                # roughly one token per 1.5 source characters, doubled for headroom.
                "max_tokens": min(32000, 1024 + int(
                    sum(len(row["abstract"]) + len(row["title"]) for row in payload) * 1.4)),
                "response_format": {"type": "json_object"},
                # Qwen3 emits a long reasoning trace by default, which blows the
                # timeout and buries the JSON. This digest needs the answer only.
                "enable_thinking": False,
            },
            timeout=self.config.timeout_seconds,
        )
        content = response.json()["choices"][0]["message"]["content"]
        return _parse(content)

    def _enrich_chunk(self, chunk: List[dict]) -> int:
        """Translate one chunk, halving it rather than retrying it on failure.

        A timeout here is not bad luck. The prompt asks for a full Chinese abstract
        per paper, so a chunk of eight requests ~7.7k output tokens, and a chunk whose
        abstracts happen to be long simply cannot finish inside timeout_seconds.
        Retrying the identical request hits the identical wall: on 2026-09-19 that
        burned three 180 s attempts and then dropped all eight papers, which is why 8
        of 27 cards carried no Chinese title, TLDR or abstract while the other 19 were
        complete. Halving turns a whole-batch loss into at worst one paper's loss.

        So a multi-item chunk gets a single attempt -- there is nothing to gain from
        repeating an oversized request -- and only a single paper, where a timeout
        really can be transient, gets the full retry budget.
        """
        # A title cannot disambiguate two versions with different abstracts.
        # Never send such versions together in an opt-in multi-paper request.
        if len(chunk) > 1 and len({item["title"] for item in chunk}) < len(chunk):
            return sum(self._enrich_chunk([item]) for item in chunk)
        try:
            rows = self._post(chunk, attempts=3 if len(chunk) == 1 else 1)
        except Exception as exc:  # best effort; never break the digest
            if len(chunk) == 1:
                logger.warning("Chinese enrichment failed for %r: %s",
                               (chunk[0]["title"] or "")[:60], exc)
                return 0
            half = len(chunk) // 2
            logger.warning("Chinese enrichment batch of %d failed (%s); splitting in two",
                           len(chunk), exc.__class__.__name__)
            return self._enrich_chunk(chunk[:half]) + self._enrich_chunk(chunk[half:])

        # Never guess identity from array position. With batching explicitly enabled,
        # even consecutive indices can be wrong after a model omits a middle paper.
        by_slot = {}
        titles = Counter(out["source_title"] for out in rows
                         if isinstance(out, dict) and isinstance(out.get("source_title"), str))
        for out in rows:
            slot = out.get("i") if isinstance(out, dict) else None
            if type(slot) is not int or not 0 <= slot < len(chunk):
                continue
            by_slot[slot] = out if slot not in by_slot else None

        done = 0
        for slot, source in enumerate(chunk):
            out = by_slot.get(slot)
            # A single-paper request has no alternative source. For a multi-paper
            # reply require independent title evidence as well as a unique index.
            if len(chunk) == 1:
                verified = (len(rows) == 1 and out is not None
                            and out.get("source_title", source["title"]) == source["title"])
            else:
                verified = (out is not None and out.get("source_title") == source["title"]
                            and titles[source["title"]] == 1)
            if not verified or not _valid_translation(out, source["abstract"]):
                logger.warning("Unverified Chinese result at slot %d/%d; not caching",
                               slot, len(chunk))
                if len(chunk) > 1:
                    done += self._enrich_chunk([source])
                continue
            self.cache[source["key"]] = {
                field: out.get(field, "").strip() for field in ("title_zh", "tldr", "abstract_zh")
            }
            self._dirty = True
            done += 1
        if done < len(chunk):
            logger.warning("Batch returned %d of %d rows", done, len(chunk))
        return done

    def enrich(self, works: Sequence) -> None:
        """Fill work.extra['title_zh'] and work.extra['tldr_zh'] for every work."""
        pending: List[dict] = []
        seen: set = set()
        for work in works:
            key = _key(work.title, work.abstract, self.config.model_name)
            if key in seen or _valid_translation(self.cache.get(key), work.abstract):
                continue
            seen.add(key)
            pending.append({"key": key, "title": work.title, "abstract": work.abstract})

        if pending and not self.enabled:
            logger.info("Chinese enrichment disabled or %s unset; English only",
                        self.config.api_key_env)
        elif pending:
            logger.info("Generating Chinese title + TLDR for %d papers (%d cached)",
                        len(pending), len(self.cache))
            size = self.config.batch_size
            chunks = [pending[start : start + size] for start in range(0, len(pending), size)]
            done_total = 0
            # Chunks are independent, and each takes ~2 minutes because the model writes
            # a full Chinese abstract per paper; run serially, 24 papers cost 5 minutes
            # of the weekly run (2026-10-05). The executor is joined before returning --
            # the page needs every translation -- and each request keeps its own timeout.
            with ThreadPoolExecutor(max_workers=max(1, min(self.config.concurrency, len(chunks)))) as pool:
                for done in as_completed([pool.submit(self._enrich_chunk, chunk) for chunk in chunks]):
                    done_total += done.result()
                    logger.info("  enriched %d/%d", done_total, len(pending))
            if done_total < len(pending):
                logger.warning("%d of %d papers stay English-only",
                               len(pending) - done_total, len(pending))
            self.save()

        for work in works:
            row = self.cache.get(_key(work.title, work.abstract, self.config.model_name))
            if not _valid_translation(row, work.abstract):
                continue
            work.extra["title_zh"] = row["title_zh"]
            work.extra["tldr_zh"] = row["tldr"]
            if row.get("abstract_zh"):
                work.extra["abstract_zh"] = row["abstract_zh"]

    def save(self) -> None:
        if not self._dirty:
            return
        max_entries = 1600
        if len(self.cache) > max_entries:
            # Python dicts preserve insertion order; keep the newest entries bounded for git.
            keys = list(self.cache.keys())[-max_entries:]
            self.cache = {k: self.cache[k] for k in keys}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=0),
            encoding="utf-8")
        logger.info("Chinese enrichment cache: %d papers at %s", len(self.cache), self.cache_path)


def enrich_chinese(works: Sequence, config, cache_path: Path | str) -> None:
    ChineseEnricher(config, cache_path).enrich(works)


__all__ = ["ChineseEnricher", "enrich_chinese"]
