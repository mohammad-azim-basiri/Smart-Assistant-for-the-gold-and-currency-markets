import argparse
import json
import statistics
import time

import numpy as np
from dotenv import load_dotenv

from src.rag.query_rewriter import ROOT
from src.rag.reranker import CrossEncoderReranker, LLMReranker
from tests.phase4_embedding_benchmark import (
    load_chunks, retrieval_metrics, write_csv)

OUT = ROOT / "results/phase4_reranker"
METRICS = ["recall@5", "mrr@10", "ndcg@5", "ndcg@10"]
NAMES = ["none", "cross_encoder", "llm"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--limit", type=int, help="فقط N پرسش اول")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    texts = {str(c["chunk_id"]): c["content"] for c in load_chunks()}
    path = ROOT / f"results/phase4_retrieval/retrieval_runs_{args.split}.jsonl"
    with path.open(encoding="utf-8") as f:
        cases = [r for r in map(json.loads, f)
                 if r["method"] == "hybrid" and r["variant"] == "original"]
    if args.limit:
        cases = cases[:args.limit]
    # اجرای آزمایشی، فایل نتایج اصلی را بازنویسی نمی‌کند
    tag = args.split + (f"_limit{args.limit}" if args.limit else "")

    ce = CrossEncoderReranker()
    llm = LLMReranker(cache_path=OUT / f"llm_cache_{args.split}.json")
    ce.rank("گرم کردن", ["مدل"])

    rows = []
    for n, case in enumerate(cases, 1):
        ids = case["retrieved_chunk_ids"]
        docs = [texts[i] for i in ids]
        results = {
            "none": (list(range(len(ids))),
                     {"latency_ms": 0.0, "status": "ok"}),
            "cross_encoder": ce.rank(case["query"], docs),
            "llm": llm.rank(case["query"], docs),
        }
        for name, (order, info) in results.items():
            ranked = [ids[i] for i in order]
            rows.append({
                "query_id": case["query_id"], "reranker": name,
                "query": case["query"], "ranked_ids": ranked,
                "relevant_ids": case["relevant_chunk_ids"], **info,
                **retrieval_metrics(ranked, case["relevant_chunk_ids"]),
            })

        info = results["llm"][1]
        print(f"{n}/{len(cases)} llm={info['status']} "
              f"{info['latency_ms'] / 1000:.1f}s "
              f"out={info['output_tokens']} cached={info['cached']}")
        if not info["cached"]:
            time.sleep(6)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"reranker_runs_{tag}.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    base = {r["query_id"]: r["ndcg@10"]
            for r in rows if r["reranker"] == "none"}
    summary = []
    for name in NAMES:
        g = [r for r in rows if r["reranker"] == name]
        lat = [r["latency_ms"] for r in g]
        tin = sum(r.get("input_tokens", 0) for r in g)
        tout = sum(r.get("output_tokens", 0) for r in g)
        summary.append({
            "reranker": name, "queries": len(g),
            **{m: round(statistics.mean(r[m] for r in g), 4) for m in METRICS},
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
            "input_tokens": tin, "output_tokens": tout,
            "paid_equiv_usd": round((tin * 0.30 + tout * 2.50) / 1e6, 4),
            "better": sum(r["ndcg@10"] > base[r["query_id"]] for r in g),
            "worse": sum(r["ndcg@10"] < base[r["query_id"]] for r in g),
            "invalid": sum(r["status"] != "ok" for r in g),
        })
    write_csv(OUT / f"reranker_metrics_{tag}.csv", summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()