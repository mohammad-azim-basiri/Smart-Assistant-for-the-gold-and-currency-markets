import csv
import json
import sys
import time
import statistics
from pathlib import Path

from qdrant_client import models


# =========================================================
# Configuration
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.embedding import EmbeddingModel
from src.rag.vector_store import VectorStore, COLLECTION_NAME


DATA_DIR = PROJECT_ROOT / "data" / "processed"

BENCHMARK_PATH = (
    PROJECT_ROOT / "data" / "benchmark" / "benchmark_retrieval_v2.jsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "chunking_evaluation"
REPORT_PATH = PROJECT_ROOT / "reports" / "chunking_evaluation.md"

SPLIT = "dev"
TOP_K = 20
K_VALUES = [1, 3, 5, 10,20]


CHUNKERS = {
    "fixed": {
        "label": "Fixed-size",
        "name": "fixed_size",
        "file": "chunks_fixed.jsonl"
    },
    "structure": {
        "label": "Structure-aware",
        "name": "structure_aware",
        "file": "chunks_structure.jsonl"
    },
    "semantic": {
        "label": "Semantic BGE-M3",
        "name": "semantic_bge_m3",
        "file": "chunks_semantic.jsonl"
    }
}


# =========================================================
# Utilities
# =========================================================

def load_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def get_filter(chunker_name):
    return models.Filter(
        must=[
            models.FieldCondition(
                key="chunker_name",
                match=models.MatchValue(value=chunker_name)
            )
        ]
    )


# =========================================================
# 1. Load Benchmark
# =========================================================

def load_benchmark():

    records = load_jsonl(BENCHMARK_PATH)

    records = [
        case for case in records
        if (
            case.get("task_type") == "retrieval"
            and case.get("split") == SPLIT
        )
    ]

    cases = []
    excluded = []

    for case in records:

        answerability = case.get("answerability")

        # Unanswerable questions cannot be evaluated
        # using Recall@K or MRR.
        if answerability == "unanswerable":
            excluded.append(case["id"])
            continue

        if answerability != "answerable":
            raise ValueError(
                f"Unsupported answerability: "
                f"{case['id']} / {answerability}"
            )

        gold_chunks = case.get("relevant_chunk_ids", {})

        for method in CHUNKERS:

            gold = gold_chunks.get(method)

            if not isinstance(gold, list) or not gold:
                raise ValueError(
                    f"Missing relevant chunks: "
                    f"{case['id']} / {method}"
                )

        cases.append(case)

    if not cases:
        raise ValueError("No answerable retrieval questions found.")

    print(f"Answerable questions: {len(cases)}")
    print(f"Excluded unanswerable questions: {len(excluded)}")

    return cases, excluded

# =========================================================
# 2. Retrieval Metrics
# =========================================================

def calculate_metrics(retrieved_ids, relevant_ids):

    relevant_ids = set(relevant_ids)

    metrics = {}

    for k in K_VALUES:

        top_results = retrieved_ids[:k]

        hits = sum(
            chunk_id in relevant_ids
            for chunk_id in top_results
        )

        metrics[f"recall@{k}"] = (
            hits / len(relevant_ids)
        )

        reciprocal_rank = 0

        for rank, chunk_id in enumerate(top_results, start=1):
            if chunk_id in relevant_ids:
                reciprocal_rank = 1 / rank
                break

        metrics[f"mrr@{k}"] = reciprocal_rank

    return metrics


def evaluate_retrieval(cases, store, embedding_model):

    results = []

    for index, case in enumerate(cases, start=1):

        query = case["query"]

        # Embed once; use the same vector for all methods.
        query_vector = embedding_model.encode([query])[0].tolist()

        for method, config in CHUNKERS.items():

            start = time.perf_counter()

            response = store.client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                query_filter=get_filter(config["name"]),
                limit=TOP_K,
                with_payload=True,
                with_vectors=False
            )

            retrieval_ms = (
                time.perf_counter() - start
            ) * 1000

            points = response.points

            payloads = [
                point.payload or {}
                for point in points
            ]

            retrieved_ids = [
                payload["chunk_id"]
                for payload in payloads
            ]

            retrieved_documents = [
                payload.get("document_id")
                for payload in payloads
            ]

            gold_ids = case["relevant_chunk_ids"][method]

            metrics = calculate_metrics(
                retrieved_ids,
                gold_ids
            )

            # Document-level Recall@5
            relevant_documents = set(
                case.get("source_document_ids") or []
            )

            if relevant_documents:
                metrics["document_recall@5"] = (
                    len(
                        set(retrieved_documents[:5])
                        & relevant_documents
                    )
                    / len(relevant_documents)
                )
            else:
                metrics["document_recall@5"] = None

            results.append({
                "query_id": case["id"],
                "method": method,
                **metrics,
                "retrieval_ms": retrieval_ms,
                "retrieved_ids": retrieved_ids,
                "payloads": payloads
            })

        if index % 10 == 0 or index == len(cases):
            print(f"Retrieval: {index}/{len(cases)}")

    return results


# =========================================================
# 3. Overlap and Retrieval Redundancy
# =========================================================

def calculate_overlap():

    results = []

    for method, config in CHUNKERS.items():

        chunks = load_jsonl(DATA_DIR / config["file"])

        # Compare Markdown only.
        chunks = [
            chunk for chunk in chunks
            if chunk.get("source_type") == "markdown"
        ]

        total_overlap = sum(
            chunk.get("overlap_chars", 0) or 0
            for chunk in chunks
        )

        total_chars = sum(
            chunk.get("chunk_size_chars", 0) or 0
            for chunk in chunks
        )

        results.append({
            "method": method,
            "chunk_count": len(chunks),
            "overlap_chars": total_overlap,
            "overlap_ratio": (
                total_overlap / total_chars
                if total_chars else 0
            )
        })

    return results


def calculate_retrieval_redundancy(results):

    summary = []

    for method in CHUNKERS:

        method_results = [
            row for row in results
            if row["method"] == method
        ]

        total_overlap = 0
        total_retrieved_chars = 0
        adjacent_pairs = 0

        for result in method_results:

            hits = result["payloads"]

            total_retrieved_chars += sum(
                payload.get("chunk_size_chars", 0) or 0
                for payload in hits
            )

            for i, first in enumerate(hits):

                for second in hits[i + 1:]:

                    if (
                        first.get("document_id")
                        != second.get("document_id")
                    ):
                        continue

                    first_index = first.get("chunk_index", -1)
                    second_index = second.get("chunk_index", -1)

                    if abs(first_index - second_index) != 1:
                        continue

                    later_chunk = (
                        first if first_index > second_index
                        else second
                    )

                    adjacent_pairs += 1

                    total_overlap += (
                        later_chunk.get("overlap_chars", 0) or 0
                    )

        summary.append({
            "method": method,
            "adjacent_pairs": adjacent_pairs,
            "overlap_chars": total_overlap,
            "redundancy_ratio": (
                total_overlap / total_retrieved_chars
                if total_retrieved_chars else 0
            )
        })

    return summary


# =========================================================
# 4. Chunking Runtime
# =========================================================

def measure_chunking_runtime(embedding_model):

    from src.ingestion.phase2_ingestion import (
        fixed_size_chunks,
        structure_aware_chunks,
        semantic_aware_chunks
    )

    documents = load_jsonl(
        DATA_DIR / "documents_cleaned.jsonl"
    )

    documents = [
        doc for doc in documents
        if doc.get("source_type") == "markdown"
    ]

    model = embedding_model.model

    methods = {
        "fixed": lambda doc: fixed_size_chunks(doc),
        "structure": lambda doc: structure_aware_chunks(doc),
        "semantic": lambda doc: semantic_aware_chunks(doc, model)
    }

    # Warm-up
    for function in methods.values():
        function(documents[0])

    runtime_results = []

    for method, function in methods.items():

        start = time.perf_counter()

        total_chunks = sum(
            len(function(document))
            for document in documents
        )

        elapsed = time.perf_counter() - start

        runtime_results.append({
            "method": method,
            "runtime_seconds": round(elapsed, 3),
            "generated_chunks": total_chunks
        })

    return runtime_results


# =========================================================
# 5. Summarize and Select
# =========================================================

def summarize_results(results):

    summary = []

    for method, config in CHUNKERS.items():

        rows = [
            row for row in results
            if row["method"] == method
        ]

        metric_names = [
            f"{metric}@{k}"
            for metric in ("recall", "mrr")
            for k in K_VALUES
        ]

        summary_row = {
            "method": method,
            "label": config["label"]
        }

        for metric in metric_names:

            summary_row[metric] = round(
                statistics.mean(
                    row[metric] for row in rows
                ), 4
            )

        summary_row["document_recall@5"] = round(
            statistics.mean(
                row["document_recall@5"]
                for row in rows
                if row["document_recall@5"] is not None
            ), 4
        )

        summary_row["retrieval_ms"] = round(
            statistics.mean(
                row["retrieval_ms"] for row in rows
            ), 2
        )

        summary.append(summary_row)

    return summary


def select_method(summary, redundancy, runtime):

    redundancy_map = {
        row["method"]: row["redundancy_ratio"]
        for row in redundancy
    }

    runtime_map = {
        row["method"]: row["runtime_seconds"]
        for row in runtime
    }

    # Priority:
    # Recall@5 > MRR@10 > lower redundancy > lower runtime

    ranked = sorted(
        summary,
        key=lambda row: (
            -row["recall@5"],
            -row["mrr@10"],
            redundancy_map[row["method"]],
            runtime_map[row["method"]]
        )
    )

    return ranked[0]["method"]


# =========================================================
# 6. Generate Final Report
# =========================================================

def generate_report(summary,overlap,redundancy,runtime,selected_method,question_count):

    lines = [
        "# گزارش ارزیابی سه روش Chunking",
        "",
        f"- Benchmark split: `{SPLIT}`",
        f"- تعداد سؤالات: {question_count}",
        f"- Embedding: `BAAI/bge-m3`",
        f"- Retrieval: Dense / Cosine",
        f"- Top-K: {TOP_K}",
        "- Reranking: Disabled",
        "",
        "## 1. Retrieval Performance",
        "",
        "| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Recall@20 | MRR@1 | MRR@3 | MRR@5 | MRR@10 | MRR@20 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]

    for row in summary:
        lines.append(
    f"| {row['label']} "
    f"| {row['recall@1']} "
    f"| {row['recall@3']} "
    f"| {row['recall@5']} "
    f"| {row['recall@10']} "
    f"| {row['recall@20']} "
    f"| {row['mrr@1']} "
    f"| {row['mrr@3']} "
    f"| {row['mrr@5']} "
    f"| {row['mrr@10']} "
    f"| {row['mrr@20']} |"
    )

    lines += [
        "",
        "## 2. Corpus Overlap",
        "",
        "| Method | Chunk Count | Overlap Characters | Overlap Ratio |",
        "|---|---:|---:|---:|"
    ]

    for row in overlap:
        lines.append(
            f"| {row['method']} "
            f"| {row['chunk_count']} "
            f"| {row['overlap_chars']} "
            f"| {row['overlap_ratio']:.4f} |"
        )

    lines += [
        "",
        "## 3. Retrieval Redundancy",
        "",
        "| Method | Adjacent Retrieved Pairs | Overlap Characters | Redundancy Ratio |",
        "|---|---:|---:|---:|"
    ]

    for row in redundancy:
        lines.append(
            f"| {row['method']} "
            f"| {row['adjacent_pairs']} "
            f"| {row['overlap_chars']} "
            f"| {row['redundancy_ratio']:.4f} |"
        )

    lines += [
        "",
        "## 4. Chunking Runtime",
        "",
        "| Method | Runtime (seconds) | Generated Chunks |",
        "|---|---:|---:|"
    ]

    for row in runtime:
        lines.append(
            f"| {row['method']} "
            f"| {row['runtime_seconds']} "
            f"| {row['generated_chunks']} |"
        )

    lines += [
        "",
        "## 5. Selection",
        "",
        f"**Recommended candidate: `{selected_method}`**",
        "",
        "Selection priority:",
        "1. Recall@5",
        "2. MRR@10",
        "3. Lower retrieval redundancy",
        "4. Lower chunking runtime",
        "",
        "The result is a development-set recommendation. "
        "Qualitative chunk review and the previous statistical "
        "analysis must also be considered before final adoption.",
        ""
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# =========================================================
# Main
# =========================================================

def main():

    cases, excluded_cases = load_benchmark()
    store = VectorStore()

    try:
        embedding_model = EmbeddingModel()

        print("\nEvaluating retrieval...")

        results = evaluate_retrieval(cases,store,embedding_model)

        print("\nCalculating overlap...")

        overlap = calculate_overlap()

        redundancy = calculate_retrieval_redundancy(results)

        print("\nMeasuring chunking runtime...")

        runtime = measure_chunking_runtime(embedding_model)

        summary = summarize_results(results)

        selected_method = select_method(summary,redundancy,runtime)

        OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

        # Per-query results
        per_query = []

        for row in results:
            per_query.append({
                key: value
                for key, value in row.items()
                if key != "payloads"
            })

        save_csv(OUTPUT_DIR / "retrieval_results.csv",per_query)

        save_csv(OUTPUT_DIR / "retrieval_summary.csv",summary)

        save_csv(OUTPUT_DIR / "overlap_results.csv",overlap)

        save_csv(OUTPUT_DIR / "redundancy_results.csv",redundancy)

        save_csv(OUTPUT_DIR / "runtime_results.csv",runtime)

        generate_report(summary,overlap,redundancy,runtime,selected_method,len(cases))

        print("\nEvaluation completed.")
        print("Recommended method:", selected_method)
        print("Report:", REPORT_PATH)

    finally:
        store.close()


if __name__ == "__main__":
    main()
