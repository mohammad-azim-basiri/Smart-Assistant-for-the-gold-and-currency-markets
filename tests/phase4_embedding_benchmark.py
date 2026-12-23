"""
Phase 4A: controlled comparison of the existing BAAI/bge-m3 vectors
against intfloat/multilingual-e5-small on the semantic chunk corpus only.

Run from project root:
    python tests/phase4_embedding_benchmark.py --split dev

The script never re-embeds BGE-M3 chunks. It reuses only the semantic
subset of the existing gold_market_chunks collection and creates a
separate E5 collection containing only semantic chunks.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import COLLECTION_NAME, VectorStore

MODEL_A = "BAAI/bge-m3"
MODEL_B = "intfloat/multilingual-e5-small"
COLLECTION_B = "gold_market_chunks_multilingual_e5_small"
VECTOR_SIZE_B = 384
DATA_DIR = PROJECT_ROOT / "data" / "processed"
BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark" / "benchmark_retrieval_v2.jsonl"
RESULT_DIR = PROJECT_ROOT / "results" / "phase4_embedding"
REPORT_DIR = PROJECT_ROOT / "reports"
# Phase 4A isolates the embedding-model variable: semantic chunking only.
CHUNKER_KEY = "semantic"
CHUNKER_NAME = "semantic_bge_m3"
CHUNK_FILE = "chunks_semantic.jsonl"
K_VALUES = (1, 3, 5, 10, 20)


def sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(item)
    return rows


def load_chunks() -> list[dict[str, Any]]:
    """Load and validate only the existing semantic chunk corpus."""
    rows = load_jsonl(DATA_DIR / CHUNK_FILE)
    seen: set[str] = set()
    for row in rows:
        chunk_id = row.get("chunk_id")
        content = row.get("content")
        if not chunk_id or not isinstance(content, str) or not content.strip():
            raise ValueError(f"Invalid chunk in {CHUNK_FILE}: chunk_id/content missing")
        chunk_id = str(chunk_id)
        if chunk_id in seen:
            raise ValueError(f"Duplicate chunk id in {CHUNK_FILE}: {chunk_id}")
        seen.add(chunk_id)
    if not rows:
        raise ValueError(f"No semantic chunks found in {DATA_DIR / CHUNK_FILE}")
    return rows


def validate_baseline_collection(client: QdrantClient, chunks: list[dict[str, Any]]) -> int:
    """Ensure the baseline collection contains exactly the expected semantic IDs."""
    expected = {str(row["chunk_id"]) for row in chunks}
    actual: set[str] = set()
    actual_point_count = 0
    offset = None
    filt = qdrant_filter(CHUNKER_NAME)
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=filt,
            limit=256,
            offset=offset,
            with_payload=["chunk_id"],
            with_vectors=False,
        )
        actual_point_count += len(points)
        for point in points:
            chunk_id = (point.payload or {}).get("chunk_id")
            if chunk_id is not None:
                actual.add(str(chunk_id))
        if offset is None:
            break
    missing = expected - actual
    unexpected = actual - expected
    if missing or unexpected or actual_point_count != len(expected):
        raise RuntimeError(
            "Semantic BGE collection does not match chunks_semantic.jsonl: "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"point_count={actual_point_count}, expected_count={len(expected)}. "
            f"Missing examples={sorted(missing)[:5]}, "
            f"unexpected examples={sorted(unexpected)[:5]}"
        )
    return len(actual)


def load_benchmark(split: str, chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    records = [
        row for row in load_jsonl(BENCHMARK_PATH)
        if row.get("task_type") == "retrieval" and row.get("split") == split
    ]
    available = {str(row["chunk_id"]) for row in chunks}
    cases, excluded = [], []
    for case in records:
        if case.get("answerability") == "unanswerable":
            excluded.append(str(case.get("id")))
            continue
        if case.get("answerability") != "answerable":
            raise ValueError(f"Unsupported answerability for {case.get('id')}")
        relevant = case.get("relevant_chunk_ids")
        if not isinstance(relevant, dict):
            raise ValueError(f"{case.get('id')}: relevant_chunk_ids must be an object")
        ids = relevant.get(CHUNKER_KEY)
        if not isinstance(ids, list) or not ids:
            raise ValueError(
                f"{case.get('id')}: missing relevant_chunk_ids['{CHUNKER_KEY}']"
            )
        missing = set(map(str, ids)) - available
        if missing:
            raise ValueError(
                f"{case.get('id')}: unknown semantic gold chunk IDs: {sorted(missing)}"
            )
        cases.append(case)
    if not cases:
        raise ValueError(f"No answerable retrieval cases found for split={split}")
    ids = [str(x.get("id")) for x in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate benchmark case IDs")
    return cases, excluded


def qdrant_filter(chunker_name: str) -> models.Filter:
    return models.Filter(must=[
        models.FieldCondition(
            key="chunker_name",
            match=models.MatchValue(value=chunker_name),
        )
    ])


def stable_point_id(method: str, chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"zarvan:{COLLECTION_B}:{method}:{chunk_id}"))


def create_e5_collection(client: QdrantClient, chunks: list[dict[str, Any]],
                         model: SentenceTransformer, device: str,
                         batch_size: int, rebuild: bool) -> dict[str, Any]:
    if client.collection_exists(COLLECTION_B):
        if not rebuild:
            info = client.get_collection(COLLECTION_B)
            raise RuntimeError(
                f"{COLLECTION_B} already exists ({info.points_count} points). "
                "Use --rebuild-index to explicitly replace this experimental collection."
            )
        client.delete_collection(COLLECTION_B)

    client.create_collection(
        collection_name=COLLECTION_B,
        vectors_config=models.VectorParams(size=VECTOR_SIZE_B, distance=models.Distance.COSINE),
    )

    start_all = time.perf_counter()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        passages = ["passage: " + row["content"] for row in batch]
        sync_device(device)
        vectors = model.encode(
            passages, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        sync_device(device)
        points = []
        for row, vector in zip(batch, vectors):
            payload = dict(row)
            payload["chunker_name"] = CHUNKER_NAME
            payload["embedding_model"] = MODEL_B
            payload["embedding_role"] = "passage"
            points.append(models.PointStruct(
                id=stable_point_id(CHUNKER_KEY, str(row["chunk_id"])),
                vector=vector.astype(np.float32).tolist(),
                payload=payload,
            ))
        client.upsert(collection_name=COLLECTION_B, points=points, wait=True)
        processed = min(start + len(batch), len(chunks))
        print(f"E5 indexing semantic: {processed}/{len(chunks)}")

    return {
        "points_indexed": len(chunks),
        "index_build_seconds": round(time.perf_counter() - start_all, 3),
        "collection": COLLECTION_B,
        "vector_dimension": VECTOR_SIZE_B,
        "chunking_method": CHUNKER_KEY,
        "chunker_name": CHUNKER_NAME,
    }


def retrieval_metrics(ranked_ids: list[str], relevant_ids: list[str]) -> dict[str, float]:
    relevant = set(map(str, relevant_ids))
    output: dict[str, float] = {}
    for k in K_VALUES:
        top = ranked_ids[:k]
        hits = sum(x in relevant for x in top)
        output[f"recall@{k}"] = hits / len(relevant)
        rr = next((1.0 / rank for rank, item in enumerate(top, 1) if item in relevant), 0.0)
        output[f"mrr@{k}"] = rr
        dcg = sum((1.0 / np.log2(rank + 1)) for rank, item in enumerate(top, 1) if item in relevant)
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        output[f"ndcg@{k}"] = float(dcg / idcg) if idcg else 0.0
    return output


def percentile(values: list[float], p: float) -> float | None:
    return round(float(np.percentile(values, p)), 3) if values else None


def run_queries(cases: list[dict[str, Any]], store: VectorStore,
                bge: EmbeddingModel, e5: SentenceTransformer, device: str,
                top_k: int) -> list[dict[str, Any]]:
    rows = []
    # Warm up both models before measuring; warm-up is excluded.
    bge.encode(["آزمایش گرم‌کردن مدل"])
    e5.encode(["query: آزمایش گرم‌کردن مدل"], normalize_embeddings=True,
              convert_to_numpy=True, show_progress_bar=False)
    sync_device(device)

    for index, case in enumerate(cases, 1):
        query = case["query"]
        for model_key in ("bge_m3", "multilingual_e5_small"):
            if model_key == "bge_m3":
                bge_device = str(bge.model.device)
                sync_device(bge_device)
                t0 = time.perf_counter()
                qvec = bge.encode([query])[0]
                sync_device(bge_device)
                embed_ms = (time.perf_counter() - t0) * 1000
                collection = COLLECTION_NAME
            else:
                sync_device(device)
                t0 = time.perf_counter()
                qvec = e5.encode(["query: " + query], normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)[0]
                sync_device(device)
                embed_ms = (time.perf_counter() - t0) * 1000
                collection = COLLECTION_B

            t1 = time.perf_counter()
            response = store.client.query_points(
                collection_name=collection,
                query=qvec.astype(np.float32).tolist(),
                query_filter=qdrant_filter(CHUNKER_NAME),
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
            retrieval_ms = (time.perf_counter() - t1) * 1000
            ranked_ids = [
                str((point.payload or {}).get("chunk_id"))
                for point in response.points
            ]
            relevant = case["relevant_chunk_ids"][CHUNKER_KEY]
            metrics = retrieval_metrics(ranked_ids, relevant)
            rows.append({
                "query_id": case["id"],
                "split": case["split"],
                "query": query,
                "model_key": model_key,
                "model_name": MODEL_A if model_key == "bge_m3" else MODEL_B,
                "chunking_method": CHUNKER_KEY,
                "chunker_name": CHUNKER_NAME,
                "relevant_chunk_ids": relevant,
                "retrieved_chunk_ids": ranked_ids,
                "embedding_ms": round(embed_ms, 3),
                "retrieval_ms": round(retrieval_ms, 3),
                "total_query_ms": round(embed_ms + retrieval_ms, 3),
                **metrics,
            })
        if index % 10 == 0 or index == len(cases):
            print(f"Queries evaluated: {index}/{len(cases)}")
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for model_key in ("bge_m3", "multilingual_e5_small"):
        group = [r for r in rows if r["model_key"] == model_key]
        if not group:
            continue
        item: dict[str, Any] = {
            "model_key": model_key,
            "model_name": group[0]["model_name"],
            "chunking_method": CHUNKER_KEY,
            "query_count": len(group),
        }
        metric_names = [f"{metric}@{k}" for metric in ("recall", "mrr", "ndcg") for k in K_VALUES]
        for metric in metric_names:
            item[metric] = round(statistics.mean(r[metric] for r in group), 4)
        for field in ("embedding_ms", "retrieval_ms", "total_query_ms"):
            vals = [r[field] for r in group]
            item[f"{field}_mean"] = round(statistics.mean(vals), 3)
            item[f"{field}_median"] = round(statistics.median(vals), 3)
            item[f"{field}_p95"] = percentile(vals, 95)
        summaries.append(item)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4A embedding comparison")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild-index", action="store_true",
                        help="Delete and rebuild only the E5 experimental collection.")
    args = parser.parse_args()
    if args.top_k < max(K_VALUES):
        raise ValueError(f"--top-k must be at least {max(K_VALUES)}")

    chunks = load_chunks()
    cases, excluded = load_benchmark(args.split, chunks)
    print(f"Split={args.split}; answerable questions={len(cases)}; excluded unanswerable={len(excluded)}")
    print(f"Semantic chunks: {len(chunks)}")

    store = VectorStore()
    e5 = None
    bge = None
    try:
        if not store.client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(f"Baseline collection missing: {COLLECTION_NAME}")
        baseline_info = store.client.get_collection(COLLECTION_NAME)
        if baseline_info.points_count == 0:
            raise RuntimeError("Baseline BGE-M3 collection is empty.")
        baseline_semantic_points = validate_baseline_collection(store.client, chunks)
        print(f"Validated BGE semantic points: {baseline_semantic_points}")
        bge = EmbeddingModel()
        e5 = SentenceTransformer(MODEL_B, device=args.device)
        dim = e5.get_embedding_dimension()
        if dim != VECTOR_SIZE_B:
            raise RuntimeError(f"Unexpected E5 dimension: {dim}; expected {VECTOR_SIZE_B}")

        index_info = create_e5_collection(
            store.client, chunks, e5, args.device, args.batch_size, args.rebuild_index
        )
        rows = run_queries(cases, store, bge, e5, args.device, args.top_k)
        summaries = summarize(rows)

        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_path = RESULT_DIR / f"embedding_runs_{stamp}.jsonl"
        with run_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_csv(RESULT_DIR / f"embedding_metrics_{stamp}.csv", summaries)
        write_csv(RESULT_DIR / "embedding_metrics_latest.csv", summaries)

        metadata = {
            "run_id": stamp,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "split": args.split,
            "top_k": args.top_k,
            "query_count": len(cases),
            "excluded_unanswerable_ids": excluded,
            "models": {
                "baseline": {"name": MODEL_A, "collection": COLLECTION_NAME,
                             "vector_dimension": 1024, "chunk_reembedding": False},
                "candidate": {"name": MODEL_B, "collection": COLLECTION_B,
                              "vector_dimension": dim, "chunk_reembedding": True,
                              "query_prefix": "query: ", "passage_prefix": "passage: "},
            },
            "baseline_collection_points_total": baseline_info.points_count,
            "baseline_semantic_points_validated": baseline_semantic_points,
            "candidate_index": index_info,
            "chunking_scope": {"method": CHUNKER_KEY, "chunker_name": CHUNKER_NAME,
                               "file": CHUNK_FILE, "chunk_count": len(chunks)},
            "device": args.device,
            "local_api_cost": "No per-request API fee; local compute/electricity not priced.",
            "run_file": str(run_path.relative_to(PROJECT_ROOT)),
        }
        (RESULT_DIR / f"run_metadata_{stamp}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n=== Phase 4A complete ===")
        print("Run:", run_path)
        print("Metrics:", RESULT_DIR / "embedding_metrics_latest.csv")
        for row in summaries:
            print(row["model_key"], row["chunking_method"],
                  "Recall@5=", row["recall@5"], "MRR@10=", row["mrr@10"],
                  "nDCG@10=", row["ndcg@10"], "latency=", row["total_query_ms_mean"], "ms")
    finally:
        store.close()


if __name__ == "__main__":
    main()


