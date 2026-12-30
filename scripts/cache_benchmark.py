"""مقایسه Latency بدون Cache و با Cache.

اجرا از ریشه پروژه:  python -m scripts.cache_benchmark
API Keyها و پایگاه Qdrant لازم است.
"""
from __future__ import annotations

import csv
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("RATE_MIN_CRAWL_INTERVAL", "0")  # Cache داخلی Crawl خاموش

from src.bootstrap import build_application  # noqa: E402

REPEATS = 5
OUTPUT = Path("reports/cache_latency.csv")


def timed(function) -> tuple[float, object]:
    start = time.perf_counter()
    value = function()
    return (time.perf_counter() - start) * 1000, value


def hit_count(cache) -> int:
    return sum(n["hits"] for n in cache.stats()["namespaces"].values())


def main():
    app = build_application()
    executor = app.assistant.tool_agent.executor
    cases = {
        "rag": lambda: app.assistant.process("عیار طلا چیست؟"),
        "quote": lambda: executor("get_latest_quote", {"asset": "gold_18k"}),
        "calc": lambda: executor("calculate_market_value",
                                 {"asset": "gold_18k", "quantity": "5"}),
        "divar": lambda: executor("search_divar_ads",
                                  {"city": "تهران", "category": "gold"}),
    }
    rows = []
    try:
        for name, run in cases.items():
            cold, warm, hits = [], [], 0
            for _ in range(REPEATS):
                app.cache.clear()
                cold.append(timed(run)[0])   # miss
                hits_before = hit_count(app.cache)
                warm.append(timed(run)[0])   # باید hit باشد
                hits += hit_count(app.cache) > hits_before
            before, after = statistics.median(cold), statistics.median(warm)
            rows.append({"case": name, "real_hits": f"{hits}/{REPEATS}",
                         "miss_median_ms": round(before, 1),
                         "hit_median_ms": round(after, 1),
                         "improvement_percent": round((1 - after / before) * 100, 1)})
            print(rows[-1])
        print(app.cache.stats())
    finally:
        app.close()
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()