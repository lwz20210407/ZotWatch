"""Per-provider budgets, durable GET cache and cooldowns; never persist credentials."""
from __future__ import annotations

import hashlib
import logging
import math
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests

from .utils import atomic_json
from .http_utils import DeferredRequest, _retry_delay, RETRYABLE_STATUS_CODES


def _valid_list_page(host, url, body):
    if urlparse(url).path.rstrip("/") != "/works":
        return True
    if host == "api.openalex.org":
        return (isinstance(body, dict) and isinstance(body.get("results"), list)
                and isinstance(body.get("meta", {}), dict))
    if host == "api.crossref.org":
        message = body.get("message") if isinstance(body, dict) else None
        return isinstance(message, dict) and isinstance(message.get("items"), list)
    return True


class BudgetSession(requests.Session):
    def __init__(self, directory, config):
        super().__init__()
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "checkpoint.json"
        self.failures = {}
        self.checkpoint_invalid = False
        try:
            self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
            if not isinstance(self.state, dict) or any(
                not isinstance(self.state.get(field, {}), dict) for field in ("cooldowns", "rotation", "ledger")
            ):
                raise ValueError("invalid checkpoint")
            if any(not isinstance(x, int) or x < 0 for x in self.state.get("rotation", {}).values()):
                raise ValueError("bad rotation")
            spend = self.state.get("ledger", {}).get("openalex", 0)
            if not isinstance(spend, (int, float)) or not math.isfinite(spend) or spend < 0:
                raise ValueError("bad budget")
            for value in self.state.get("cooldowns", {}).values():
                if not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError("bad cooldown")
        except (OSError, ValueError, OverflowError):
            # Never discard a possibly active provider embargo and start with a fresh budget.
            logging.getLogger(__name__).warning("Invalid network checkpoint; using cached responses only")
            self.state = {}
            self.checkpoint_invalid = True
        self.config = config
        self.calls = {}
        self.cache_hits = 0
        self.last_semantic = 0.0

    def save(self):
        if not self.checkpoint_invalid:
            atomic_json(self.path, self.state)

    def defer_host(self, url, delay):
        host = urlparse(url).hostname
        if not math.isfinite(delay):
            delay = 86400
        cooldowns = self.state.setdefault("cooldowns", {})
        cooldowns[host] = max(cooldowns.get(host, 0), time.time() + max(0, delay))
        self.save()

    def rotate(self, name, values, limit):
        if not values:
            return []
        cursor = self.state.setdefault("rotation", {}).get(name, 0) % len(values)
        selected = (values[cursor:] + values[:cursor])[:limit]
        self.state["rotation"][name] = (cursor + len(selected)) % len(values)
        self.save()
        return selected

    def remaining(self):
        day = datetime.now(timezone.utc).date().isoformat()
        ledger = self.state.get("ledger", {})
        spent = ledger.get("openalex", 0) if ledger.get("date") == day else 0
        ceiling = self.config.openalex_key_budget if os.getenv("OPENALEX_API_KEY") else self.config.openalex_anonymous_budget
        return max(0, ceiling - spent)

    def iter_rotation(self, name, values, limit):
        """Advance only after caller processes a yielded query; an early break retains the next one."""
        if not values:
            return
        cursor = self.state.setdefault("rotation", {}).get(name, 0) % len(values)
        for offset in range(min(limit, len(values))):
            index = (cursor + offset) % len(values)
            yield values[index]
            self.state["rotation"][name] = (index + 1) % len(values)
            self.save()

    def _transport_failed(self, host):
        self.failures[host] = self.failures.get(host, 0) + 1
        if self.failures[host] >= 4:
            raise DeferredRequest("Repeated transport errors; pausing this provider for this run") from None

    def request(self, method, url, **kwargs):
        host = urlparse(url).hostname
        method_up = method.upper()
        managed_get = host in {"api.openalex.org", "api.crossref.org", "api.semanticscholar.org", "www.ebi.ac.uk"} and method_up == "GET"
        managed_s2_post = host == "api.semanticscholar.org" and method_up == "POST" and urlparse(url).path.rstrip("/").endswith("/paper/batch")
        if not (managed_get or managed_s2_post):
            return super().request(method, url, **kwargs)
        params = dict(kwargs.get("params") or {})
        safe_params = {k: v for k, v in params.items() if k not in {"api_key", "mailto"}}
        json_body = kwargs.get("json") if managed_s2_post else None
        key = hashlib.sha256(json.dumps([method_up, url, safe_params, json_body], sort_keys=True).encode()).hexdigest()
        cache = self.directory / (key + ".json")
        # Check cache before cooldown so already-retrieved pages remain usable.
        if cache.exists() and time.time() - cache.stat().st_mtime <= self.config.cache_hours * 3600:
            response = requests.Response()
            response.status_code = 200
            try:
                response._content = cache.read_bytes()
                response.encoding = "utf-8"
                response.url = url
                if _valid_list_page(host, url, response.json()):
                    self.cache_hits += 1
                    return response
            except (OSError, ValueError):
                pass  # Corrupt or legacy error cache: respect cooldown before fetching again.
        if self.checkpoint_invalid or self.failures.get(host, 0) >= 4:
            raise DeferredRequest("Provider circuit open")
        if self.state.get("cooldowns", {}).get(host, 0) > time.time():
            raise DeferredRequest("Provider cooldown is active")
        caps = {
            "api.openalex.org": self.config.openalex_max_requests,
            "api.crossref.org": self.config.crossref_max_requests,
            "api.semanticscholar.org": getattr(self.config, "semanticscholar_max_requests", 15),
            "www.ebi.ac.uk": getattr(self.config, "europepmc_max_requests", 20),
        }
        cap = caps[host]
        if self.calls.get(host, 0) >= cap:
            raise DeferredRequest("Per-run provider request budget exhausted")
        if host == "api.openalex.org":
            cost = 0.001 if any(k in params for k in ("search", "search.semantic", "search.exact")) else 0.0001 if urlparse(url).path.rstrip("/") == "/works" else 0
            if cost > self.remaining() + 1e-12:
                raise DeferredRequest("OpenAlex daily local budget exhausted")
            day = datetime.now(timezone.utc).date().isoformat()
            if self.state.get("ledger", {}).get("date") != day:
                self.state["ledger"] = {"date": day, "openalex": 0.0}
            self.state["ledger"]["openalex"] += cost
            api_key = os.getenv("OPENALEX_API_KEY")
            if api_key:
                params["api_key"] = api_key
            if "search.semantic" in params:
                time.sleep(max(0, 1.05 - (time.monotonic() - self.last_semantic)))
                self.last_semantic = time.monotonic()
        self.calls[host] = self.calls.get(host, 0) + 1
        self.save()  # Debit attempts even if transport fails; conservative budget accounting.
        kwargs["params"] = params
        try:
            response = super().request(method, url, **kwargs)
        except requests.RequestException as exc:
            # Requests' default exception embeds URLs, which may include an API key.
            self._transport_failed(host)
            error = requests.Timeout if isinstance(exc, requests.Timeout) else requests.ConnectionError
            raise error(f"{host} transport failure ({type(exc).__name__})") from None
        response.url = url  # Avoid credential-bearing query strings in HTTP error logs.
        if response.status_code in RETRYABLE_STATUS_CODES:
            delay = _retry_delay(response.headers.get("Retry-After"), 1.5)
            if delay > 20:
                self.defer_host(url, delay)
            else:
                self._transport_failed(host)
        else:
            self.failures.pop(host, None)
        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError:
                return response
            if _valid_list_page(host, url, payload):
                try:
                    atomic_json(cache, payload)
                except OSError:
                    logging.getLogger(__name__).warning("HTTP cache unavailable for %s", host)
        return response

    def summary(self):
        return {"requests": self.calls, "cache_hits": self.cache_hits,
                "local_openalex_remaining_usd": round(self.remaining(), 5),
                "cooldowns": self.state.get("cooldowns", {})}
