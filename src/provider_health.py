"""Use the production clients with a tiny synthetic input, never private library data."""
import logging
import os
from pathlib import Path
import re

from .enrich_zh import ChineseEnricher
from .settings import load_settings
from .vectorizer import build_vectorizer


def check(settings):
    health = {}
    for name, config in (("embedding", settings.embedding), ("translation", settings.translation)):
        if name == "translation" and not config.enabled:
            health[name] = "disabled"
            continue
        if name == "embedding" and config.provider == "local":
            health[name] = "local"
            continue
        try:
            if not os.getenv(config.api_key_env):
                raise RuntimeError("missing configuration")
            if name == "embedding":
                client = build_vectorizer(config)
                client.timeout, client.retry_attempts = 25, 1
                matrix = client.encode(["Tensile plasticity of aluminum"])
                health[name] = f"ok ({matrix.shape[1]} dimensions)"
            else:
                short = config.model_copy(update={"timeout_seconds": 30})
                rows = ChineseEnricher(short, Path("data/cache/unused-probe-cache.json"))._post(
                    [{"title": "Tensile plasticity of aluminum", "abstract": "We tested aluminum."}], attempts=1)
                if not rows or not re.search("[一-龥]", rows[0].get("title_zh", "")):
                    raise ValueError("missing translation")
                health[name] = "ok"
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            health[name] = f"failed ({type(exc).__name__}, HTTP {code or 'n/a'})"
    return health


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    for name, status in check(load_settings(Path.cwd())).items():
        print(("::warning::" if status.startswith("failed") else "") + f"Provider probe {name}: {status}")
