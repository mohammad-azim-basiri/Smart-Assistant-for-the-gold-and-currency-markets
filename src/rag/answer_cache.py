"""Cache پاسخ‌های RAG."""
from __future__ import annotations
import hashlib
import os
from src.api.cache import TTLCache, cache_key
from src.api.cache_policy import TTL, enabled
from src.mcp.external import normalize

_FIELDS = ("answer", "retrieved_sources", "cited_sources", "finish_reason")


class RagAnswerCache:

    def __init__(self, cache: TTLCache, settings: dict):
        self.cache = cache
        # هر چیزی که جواب را عوض می‌کند باید داخل کلید باشد
        self.settings = settings

    def _key(self, query: str) -> str:
        text = normalize(query).rstrip(" ؟?.!")
        return cache_key("rag", {"query": text, **self.settings,
                                 "kb_version": os.getenv("KB_VERSION", "1")})

    def get(self, query: str) -> dict | None:
        if not enabled():
            return None
        return self.cache.get(self._key(query))

    def set(self, query: str, result) -> None:
        """فقط پاسخ کامل و مستند ذخیره می‌شود."""
        if (not enabled() or result.finish_reason != "stop"
                or not result.cited_sources or result.unknown_citations):
            return
        self.cache.set(self._key(query),
                       {f: getattr(result, f) for f in _FIELDS}, TTL["rag"])


def prompt_fingerprint(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]