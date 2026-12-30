"""TTL، کلیدها و قانون‌های «چه چیزی Cache شود» در یک جا."""
from __future__ import annotations

import os
from datetime import datetime, timezone

from src.api.cache import TTLCache, cache_key
from src.tools import rate_service

# ثانیه
TTL = {
    "quote": 15,        # قیمت مدام تغییر می‌کند
    "calc": 15,         # به قیمت وابسته است، پس بیشتر از آن نیست
    "divar": 120,       # آگهی‌ها دقیقه‌ای تغییر می‌کنند
    "rag": 6 * 3600,    # اسناد دانشی کم تغییر می‌کنند
}

# نام ابزار -> (namespace، وضعیت‌های موفق)
# Gmail عمداً اینجا نیست: عملیاتِ دارای اثر جانبی هرگز Cache نمی‌شود.
TOOL_RULES = {
    "get_latest_quote": ("quote", {"ok"}),
    "calculate_market_value": ("calc", {"ok"}),
    "search_divar_ads": ("divar", {"ok", "empty"}),
}


def enabled() -> bool:
    return os.getenv("CACHE_ENABLED", "1") != "0"


def _age_seconds(iso_time: str) -> int:
    then = datetime.fromisoformat(iso_time.replace("Z", "+00:00"))
    return max(0, int((datetime.now(timezone.utc) - then).total_seconds()))


def key_args(namespace: str, args: dict) -> dict:
    """نام‌های مختلف یک دارایی (usd، دلار، ...) باید یک کلید بسازند."""
    if namespace not in ("quote", "calc"):
        return args
    market, slug = rate_service._canonical_asset(args.get("asset", ""))
    if market is None:  # نام مستعارِ شناخته‌شده نیست؛ آرگومان‌ها دست نمی‌خورند
        return args
    rest = {k: v for k, v in args.items() if k not in ("asset", "market")}
    return {**rest, "asset": slug}


class CachingExecutor:
    """دور execute_tool می‌پیچد؛ پس Chat، API و CLI همه از یک Cache استفاده می‌کنند."""

    def __init__(self, executor, cache: TTLCache):
        self.executor = executor
        self.cache = cache
        self._latest_snapshot: dict[str, str] = {}  # market -> retrieved_at

    def __call__(self, name: str, args: dict) -> dict:
        if name not in TOOL_RULES or not enabled():
            return self.executor(name, args)

        namespace, success = TOOL_RULES[name]
        key = cache_key(namespace, key_args(namespace, args))
        entry = self.cache.get_entry(key)
        if entry is not None:
            result, cache_age = entry
            self._refresh_age(result)
            result["cache"] = {"hit": True, "age_seconds": int(cache_age)}
            return result

        result = self.executor(name, args)  # Exception اینجا چیزی ذخیره نمی‌کند
        if result.get("status") in success:
            self._invalidate_old_prices(result)
            self.cache.set(key, result, self._ttl(namespace, result))
        return {**result, "cache": {"hit": False, "age_seconds": 0}}

    @staticmethod
    def _meta(result: dict) -> dict:
        return result.get("quote") or result.get("quote_metadata") or {}

    def _refresh_age(self, result: dict) -> None:
        quote = result.get("quote")
        if quote and quote.get("retrieved_at"):
            quote["age_seconds"] = _age_seconds(quote["retrieved_at"])

    def _ttl(self, namespace: str, result: dict) -> float:
        ttl = TTL[namespace]
        meta = self._meta(result)
        if meta.get("retrieved_at") and namespace in ("quote", "calc"):
            # داده نباید بعد از لحظه‌ی «قدیمی شدن» هنوز از Cache بیاید
            max_age = meta.get("max_age_seconds", 30 * 60)
            ttl = min(ttl, max_age - _age_seconds(meta["retrieved_at"]))
        return ttl

    def _invalidate_old_prices(self, result: dict) -> None:
        """اگر Snapshot تازه‌تری رسید، قیمت‌ها و محاسبه‌های قبلی باطل می‌شوند."""
        meta = self._meta(result)
        stamp = meta.get("retrieved_at")
        if not stamp:
            return
        market = meta.get("market") or meta.get("source_url", "")
        previous = self._latest_snapshot.get(market)
        if previous and stamp > previous:
            self.cache.invalidate("quote")
            self.cache.invalidate("calc")
        self._latest_snapshot[market] = max(stamp, previous or stamp)