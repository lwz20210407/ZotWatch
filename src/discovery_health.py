"""Failure boundaries for independent discovery routes; never persist error text."""
from contextlib import contextmanager
from traceback import extract_tb
import logging

import requests

from .http_utils import DeferredRequest

log = logging.getLogger(__name__)
SOURCE_ERRORS = (requests.RequestException, ValueError)
RECORD_ERRORS = (TypeError, KeyError, AttributeError, IndexError, OverflowError)


def log_failure(exc):
    frame = extract_tb(exc.__traceback__)[-1] if exc.__traceback__ else None
    log.warning("Discovery interrupted: %s at %s:%s", type(exc).__name__,
                frame.name if frame else "unknown", frame.lineno if frame else 0)


class DiscoveryUnavailable(RuntimeError):
    """No safe digest; the pre-SMTP build may be retried."""


class Results(list):
    """A route may yield useful pages before an outage."""
    failure = None
    capped = False

    def failed(self, exc):
        self.failure = "deferred" if isinstance(exc, DeferredRequest) else "failed"

    @contextmanager
    def batch(self):
        """Skip one bad query; a deferred host ends this route without losing rows."""
        try:
            yield
        except (*SOURCE_ERRORS, *RECORD_ERRORS) as exc:
            log_failure(exc)
            self.failed(exc)


def run_route(health, name, fetch):
    try:
        rows = fetch()
    except SOURCE_ERRORS as exc:
        log_failure(exc)
        rows = Results()
        rows.failed(exc)
    failure = rows.failure if isinstance(rows, Results) else None
    state = ("partial" if rows else failure) if failure else "ok"
    if not failure and isinstance(rows, Results) and rows.capped:
        state = "capped"
    health[name] = {"state": state, "count": len(rows)}
    if failure:
        log.warning("%s: %s; retained %d records", name, state, len(rows))
    return rows, bool(failure)


def require_usable_digest(health, works, alerts):
    """An incomplete search must not consume the weekly slot with a false zero."""
    if not works and not alerts and any(
        name != "AMiner (shadow)" and v["state"] in {"failed", "deferred", "partial", "fallback"}
        for name, v in health.items()
    ):
        raise DiscoveryUnavailable("Incomplete discovery and no deliverable works; refusing empty delivery")
