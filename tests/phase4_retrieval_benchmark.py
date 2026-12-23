import argparse
import json
import statistics
import time

from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import VectorStore, COLLECTION_NAME

from src.rag.bm25 import BM25Index
from src.rag.hybrid import rrf_fuse
from src.rag.query_rewriter import QueryRewriter, ROOT
from src.rag.vector_store import VectorStore
from tests.phase4_embedding_benchmark import (
    CHUNKER_KEY, CHUNKER_NAME,
    load_benchmark, load_chunks, qdrant_filter, retrieval_metrics, write_csv,
)

TOP_K = 20
OUT = ROOT / "results/phase4_retrieval"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()

    chunks = load_chunks()
    cases, _ = load_benchmark(args.split, chunks)
    store = VectorStore()
    try:
        count = store.client.count(COLLECTION_NAME,count_filter=qdrant_filter(CHUNKER_NAME),exact=True).count
        if count != len(chunks):
            raise RuntimeError(f"Semantic BGE chunks: {count}, expected {len(chunks)}")

        
        model = EmbeddingModel()
        bm25 = BM25Index(chunks)
        rewriter = QueryRewriter()

        def vector_search(query):
            vec = model.encode([query])[0]
            res = store.client.query_points(
                collection_name=COLLECTION_NAME, query=vec.tolist(),
                query_filter=qdrant_filter(CHUNKER_NAME),
                limit=TOP_K, with_payload=["chunk_id"])
            return [str(p.payload["chunk_id"]) for p in res.points]

        methods = {
            "vector": vector_search,
            "bm25": lambda q: bm25.search(q, TOP_K),
            "hybrid": lambda q: rrf_fuse(
                [vector_search(q), bm25.search(q, TOP_K)], top_k=TOP_K),
        }
        vector_search("گرم کردن مدل")

        rows = []
        for i, case in enumerate(cases, 1):
            rw = rewriter.rewrite(case["query"])
            variants = {"original": (case["query"], 0.0),
                        "rewritten": (rw["rewritten"], rw["latency_ms"])}
            for variant, (query, rewrite_ms) in variants.items():
                for method, search in methods.items():
                    start = time.perf_counter()
                    ids = search(query)
                    search_ms = (time.perf_counter() - start) * 1000
                    rows.append({
                        "query_id": case["id"], "split": args.split,
                        "method": method, "variant": variant, "query": query,
                        "retrieved_chunk_ids": ids,
                        "relevant_chunk_ids": case["relevant_chunk_ids"][CHUNKER_KEY],
                        "latency_ms": search_ms + rewrite_ms,
                        **retrieval_metrics(ids, case["relevant_chunk_ids"][CHUNKER_KEY]),
                    })
            print(f"{i}/{len(cases)}")
    finally:
        store.close()

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"retrieval_runs_{args.split}.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    names = ["recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10", "latency_ms"]
    summary = []
    for method in methods:
        for variant in ("original", "rewritten"):
            group = [r for r in rows
                     if r["method"] == method and r["variant"] == variant]
            summary.append({
                "method": method, "variant": variant, "queries": len(group),
                **{n: round(statistics.mean(r[n] for r in group), 4) for n in names},
            })
    write_csv(OUT / f"retrieval_metrics_{args.split}.csv", summary)
    for row in summary:
        print(row)

    # اثر بازنویسی به تفکیک پرسش
    score = {(r["query_id"], r["method"], r["variant"]): r["ndcg@10"] for r in rows}
    for method in methods:
        diff = [score[c["id"], method, "rewritten"] - score[c["id"], method, "original"]
                for c in cases]
        print(method, "better:", sum(d > 0 for d in diff),
              "worse:", sum(d < 0 for d in diff), "same:", sum(d == 0 for d in diff))


if __name__ == "__main__":
    main()