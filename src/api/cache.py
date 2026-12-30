from __future__ import annotations
import copy
import hashlib
import json
import time
from threading import RLock
from typing import Any


class TTLCache:
    """In-process cache with expiry, size limit, invalidation and per-namespace stats.

    One API worker only. Keys look like "<namespace>:<sha256>".
    """

    def __init__(self, max_size: int = 500):
        self._data: dict[str, tuple[float, float, Any]] = {}  # expires, stored, value
        self._stats: dict[str, dict[str, int]] = {}
        self._lock = RLock()
        self.max_size = max_size

    def _count(self, key: str, field: str) -> None:
        namespace = key.split(":", 1)[0]
        self._stats.setdefault(namespace, {"hits": 0, "misses": 0})[field] += 1

    def get_entry(self, key: str) -> tuple[Any, float] | None:
        """Return (value, age_seconds), or None on a miss."""
        with self._lock:
            now = time.monotonic()
            item = self._data.get(key)
            if item is None or item[0] <= now:
                self._data.pop(key, None)
                self._count(key, "misses")
                return None
            self._count(key, "hits")
            # deepcopy: the caller must not be able to change the stored value
            return copy.deepcopy(item[2]), now - item[1]

    def get(self, key: str):
        entry = self.get_entry(key)
        return None if entry is None else entry[0]

    def set(self, key: str, value: Any, ttl_seconds: float) -> None:
        if ttl_seconds <= 0:
            return
        with self._lock:
            now = time.monotonic()
            self._data.pop(key, None)
            if len(self._data) >= self.max_size:
                for old in [k for k, v in self._data.items() if v[0] <= now]:
                    del self._data[old]
            if len(self._data) >= self.max_size:
                del self._data[next(iter(self._data))]  # oldest inserted
            self._data[key] = (now + ttl_seconds, now, copy.deepcopy(value))

    def pop(self, key: str):
        with self._lock:
            item = self._data.pop(key, None)
            if item is None or item[0] <= time.monotonic():
                return None
            return item[2]

    def invalidate(self, namespace: str | None = None) -> int:
        """Delete one namespace (or everything). Return the number of deleted keys."""
        with self._lock:
            keys = [k for k in self._data
                    if namespace is None or k.split(":", 1)[0] == namespace]
            for key in keys:
                del self._data[key]
            return len(keys)

    def clear(self) -> None:
        self.invalidate()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            namespaces = {}
            for name, s in self._stats.items():
                total = s["hits"] + s["misses"]
                namespaces[name] = {**s, "hit_rate": round(s["hits"] / total, 3) if total else 0.0}
            return {"size": len(self._data), "namespaces": namespaces}


def cache_key(namespace: str, payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return namespace + ":" + hashlib.sha256(raw.encode("utf-8")).hexdigest()