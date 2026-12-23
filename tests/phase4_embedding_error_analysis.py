from __future__ import annotations
import argparse
import csv
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "phase4_embedding"

MODEL_ALIASES = {
    "bge_m3": "bge_m3",
    "bge-m3": "bge_m3",
    "BAAI/bge-m3": "bge_m3",
    "multilingual_e5_small": "multilingual_e5_small",
    "multilingual-e5-small": "multilingual_e5_small",
    "intfloat/multilingual-e5-small": "multilingual_e5_small",
}

MODEL_ORDER = ["bge_m3", "multilingual_e5_small"]
TOP_K_VALUES = [3, 5, 10]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare BGE-M3 and multilingual-E5-small retrieval "
            "performance per query using Phase 4A JSONL results."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help=(
            "Input JSONL file. If omitted, the newest "
            "embedding_runs_*.jsonl file is selected automatically."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "error_analysis",
        help="Directory for generated analysis files.",
    )

    parser.add_argument(
        "--primary-k",
        type=int,
        default=5,
        choices=[1, 3, 5, 10, 20],
        help="K used for the main success/win/loss classification.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=TOP_K_VALUES,
        help="K values used for per-query Recall comparisons.",
    )

    parser.add_argument(
        "--strict-pairing",
        action="store_true",
        help="Fail if a query does not have exactly one record per model.",
    )

    return parser.parse_args()


def find_latest_input() -> Path:
    candidates = list(DEFAULT_RESULTS_DIR.glob("embedding_runs_*.jsonl"))

    if not candidates:
        raise FileNotFoundError(
            f"No embedding_runs_*.jsonl file found in: {DEFAULT_RESULTS_DIR}"
        )

    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            records.append(record)

    if not records:
        raise ValueError(f"Input file is empty: {path}")

    return records


def normalize_model_key(record: dict[str, Any]) -> str | None:
    raw_values = [
        record.get("model_key"),
        record.get("model_name"),
    ]

    for raw_value in raw_values:
        if raw_value is None:
            continue

        value = str(raw_value).strip()

        if value in MODEL_ALIASES:
            return MODEL_ALIASES[value]

        lowered = value.lower()

        if "bge-m3" in lowered or lowered == "bge_m3":
            return "bge_m3"

        if "multilingual-e5-small" in lowered:
            return "multilingual_e5_small"

    return None


def normalize_ids(value: Any, field_name: str, query_id: str) -> list[str]:
    if value is None:
        raise ValueError(
            f"{query_id}: missing required field '{field_name}'."
        )

    if not isinstance(value, list):
        raise ValueError(
            f"{query_id}: '{field_name}' must be a list."
        )

    result = []

    for item in value:
        if item is None:
            continue

        item = str(item).strip()

        if item and item not in result:
            result.append(item)

    return result


def safe_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    return result


def safe_mean(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]

    if not valid:
        return None

    return statistics.mean(valid)


def safe_median(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]

    if not valid:
        return None

    return statistics.median(valid)


def safe_min(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]

    if not valid:
        return None

    return min(valid)


def safe_max(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]

    if not valid:
        return None

    return max(valid)


def calculate_recall(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    if not relevant_ids:
        return 0.0

    retrieved_at_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    return len(retrieved_at_k & relevant) / len(relevant)


def calculate_relevant_ranks(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> dict[str, int | None]:
    rank_lookup = {
        chunk_id: rank
        for rank, chunk_id in enumerate(retrieved_ids, start=1)
    }

    return {
        chunk_id: rank_lookup.get(chunk_id)
        for chunk_id in relevant_ids
    }


def calculate_first_relevant_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> int | None:
    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return rank

    return None


def group_records(
    records: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    warnings = []

    for index, record in enumerate(records, start=1):
        query_id = str(record.get("query_id", "")).strip()

        if not query_id:
            raise ValueError(
                f"Record {index} does not contain a valid query_id."
            )

        model_key = normalize_model_key(record)

        if model_key is None:
            warnings.append(
                f"Record {index} ({query_id}): unknown model "
                f"'{record.get('model_key')}' / "
                f"'{record.get('model_name')}'. Skipped."
            )
            continue

        grouped.setdefault(query_id, {})

        if model_key in grouped[query_id]:
            raise ValueError(
                f"Duplicate record for query_id={query_id}, "
                f"model={model_key}."
            )

        grouped[query_id][model_key] = record

    return grouped, warnings



def classify_query(
    bge: dict[str, Any],
    e5: dict[str, Any],
    primary_k: int,
) -> tuple[str, bool]:

    bge_relevant = bge["relevant_count"]
    e5_relevant = e5["relevant_count"]

    bge_complete = bge[f"recall_at_{primary_k}"] == 1.0
    e5_complete = e5[f"recall_at_{primary_k}"] == 1.0

    if bge_complete and e5_complete:
        category = "Both Success"

    elif e5_complete and not bge_complete:
        category = "E5 Wins"

    elif bge_complete and not e5_complete:
        category = "BGE Wins"

    else:
        bge_partial = bge[f"hits_at_{primary_k}"]
        e5_partial = e5[f"hits_at_{primary_k}"]

        is_multi_chunk_failure = (
            max(bge_relevant, e5_relevant) > 1
            and (bge_partial > 0 or e5_partial > 0)
        )

        if is_multi_chunk_failure:
            category = "Multi-chunk Failure"
        else:
            category = "Both Fail"

    bge_ranks = bge["relevant_ranks"]
    e5_ranks = e5["relevant_ranks"]

    ranking_difference = bge_ranks != e5_ranks

    return category, ranking_difference


def analyze_model_record(
    record: dict[str, Any],
    query_id: str,
    top_k_values: list[int],
) -> dict[str, Any]:
    relevant_ids = normalize_ids(
        record.get("relevant_chunk_ids"),
        "relevant_chunk_ids",
        query_id,
    )

    retrieved_ids = normalize_ids(
        record.get("retrieved_chunk_ids"),
        "retrieved_chunk_ids",
        query_id,
    )

    if not relevant_ids:
        raise ValueError(
            f"{query_id}: relevant_chunk_ids is empty. "
            "This script expects answerable queries only."
        )

    result: dict[str, Any] = {
        "query_id": query_id,
        "query": record.get("query", ""),
        "model_key": normalize_model_key(record),
        "relevant_count": len(relevant_ids),
        "retrieved_count": len(retrieved_ids),
        "relevant_ids": relevant_ids,
        "retrieved_ids": retrieved_ids,
        "relevant_ranks": calculate_relevant_ranks(
            retrieved_ids,
            relevant_ids,
        ),
        "first_relevant_rank": calculate_first_relevant_rank(
            retrieved_ids,
            relevant_ids,
        ),
        "embedding_ms": safe_float(record.get("embedding_ms")),
        "retrieval_ms": safe_float(record.get("retrieval_ms")),
        "total_query_ms": safe_float(record.get("total_query_ms")),
    }

    for k in top_k_values:
        recall = calculate_recall(retrieved_ids, relevant_ids, k)

        result[f"recall_at_{k}"] = recall
        result[f"hits_at_{k}"] = round(recall * len(relevant_ids))

    return result


def analyze_pairs(
    grouped: dict[str, dict[str, dict[str, Any]]],
    top_k_values: list[int],
    primary_k: int,
    strict_pairing: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    results = []
    warnings = []

    required_models = set(MODEL_ORDER)

    for query_id in sorted(grouped):
        model_records = grouped[query_id]
        available_models = set(model_records)

        if available_models != required_models:
            missing = sorted(required_models - available_models)
            extra = sorted(available_models - required_models)

            message = (
                f"{query_id}: incomplete model pair. "
                f"Missing={missing}; extra={extra}."
            )

            if strict_pairing:
                raise ValueError(message)

            warnings.append(message)
            continue

        bge_record = model_records["bge_m3"]
        e5_record = model_records["multilingual_e5_small"]

        bge = analyze_model_record(
            bge_record,
            query_id,
            top_k_values,
        )

        e5 = analyze_model_record(
            e5_record,
            query_id,
            top_k_values,
        )

        if set(bge["relevant_ids"]) != set(e5["relevant_ids"]):
            raise ValueError(
                f"{query_id}: relevant_chunk_ids differ between models. "
                "The two records cannot be compared reliably."
            )

        if bge["query"] and e5["query"] and bge["query"] != e5["query"]:
            warnings.append(
                f"{query_id}: query text differs between model records."
            )

        if len(bge["relevant_ids"]) != len(e5["relevant_ids"]):
            raise ValueError(
                f"{query_id}: different number of relevant chunks."
            )

        category, ranking_difference = classify_query(
            bge,
            e5,
            primary_k,
        )

        row: dict[str, Any] = {
            "query_id": query_id,
            "query": bge["query"] or e5["query"],
            "relevant_count": len(bge["relevant_ids"]),
            "category": category,
            "ranking_difference": ranking_difference,
            "bge_first_relevant_rank": bge["first_relevant_rank"],
            "e5_first_relevant_rank": e5["first_relevant_rank"],
            "bge_relevant_ranks": json.dumps(
                bge["relevant_ranks"],
                ensure_ascii=False,
            ),
            "e5_relevant_ranks": json.dumps(
                e5["relevant_ranks"],
                ensure_ascii=False,
            ),
            "bge_retrieved_relevant_ids": json.dumps(
                [
                    chunk_id
                    for chunk_id in bge["retrieved_ids"]
                    if chunk_id in set(bge["relevant_ids"])
                ],
                ensure_ascii=False,
            ),
            "e5_retrieved_relevant_ids": json.dumps(
                [
                    chunk_id
                    for chunk_id in e5["retrieved_ids"]
                    if chunk_id in set(e5["relevant_ids"])
                ],
                ensure_ascii=False,
            ),
            "bge_embedding_ms": bge["embedding_ms"],
            "e5_embedding_ms": e5["embedding_ms"],
            "bge_retrieval_ms": bge["retrieval_ms"],
            "e5_retrieval_ms": e5["retrieval_ms"],
            "bge_total_query_ms": bge["total_query_ms"],
            "e5_total_query_ms": e5["total_query_ms"],
        }

        for k in top_k_values:
            bge_recall = bge[f"recall_at_{k}"]
            e5_recall = e5[f"recall_at_{k}"]

            row[f"bge_recall@{k}"] = bge_recall
            row[f"e5_recall@{k}"] = e5_recall
            row[f"recall_delta_e5_minus_bge@{k}"] = (
                e5_recall - bge_recall
            )

        row["bge_hits_at_primary_k"] = bge[f"hits_at_{primary_k}"]
        row["e5_hits_at_primary_k"] = e5[f"hits_at_{primary_k}"]

        row["bge_complete_at_primary_k"] = (
            bge[f"recall_at_{primary_k}"] == 1.0
        )
        row["e5_complete_at_primary_k"] = (
            e5[f"recall_at_{primary_k}"] == 1.0
        )

        row["total_latency_delta_ms_e5_minus_bge"] = (
            None
            if bge["total_query_ms"] is None
            or e5["total_query_ms"] is None
            else e5["total_query_ms"] - bge["total_query_ms"]
        )

        results.append(row)

    return results, warnings


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False, default=str) + "\n"
            )


def build_summary(
    rows: list[dict[str, Any]],
    top_k_values: list[int],
    primary_k: int,
) -> dict[str, Any]:
    category_counts = Counter(row["category"] for row in rows)

    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "query_count": len(rows),
        "primary_k": primary_k,
        "category_counts": dict(category_counts),
        "ranking_difference_count": sum(
            row["ranking_difference"] for row in rows
        ),
        "models": {},
        "per_k_comparison": {},
    }

    for model_prefix, model_name in [
        ("bge", "bge_m3"),
        ("e5", "multilingual_e5_small"),
    ]:
        model_summary: dict[str, Any] = {
            "model_key": model_name,
            "complete_recall_at_primary_k": sum(
                row[f"{model_prefix}_complete_at_primary_k"]
                for row in rows
            ),
            "embedding_ms_mean": safe_mean(
                [row[f"{model_prefix}_embedding_ms"] for row in rows]
            ),
            "embedding_ms_median": safe_median(
                [row[f"{model_prefix}_embedding_ms"] for row in rows]
            ),
            "retrieval_ms_mean": safe_mean(
                [row[f"{model_prefix}_retrieval_ms"] for row in rows]
            ),
            "retrieval_ms_median": safe_median(
                [row[f"{model_prefix}_retrieval_ms"] for row in rows]
            ),
            "total_query_ms_mean": safe_mean(
                [row[f"{model_prefix}_total_query_ms"] for row in rows]
            ),
            "total_query_ms_median": safe_median(
                [row[f"{model_prefix}_total_query_ms"] for row in rows]
            ),
        }

        summary["models"][model_name] = model_summary

    for k in top_k_values:
        bge_values = [row[f"bge_recall@{k}"] for row in rows]
        e5_values = [row[f"e5_recall@{k}"] for row in rows]

        summary["per_k_comparison"][str(k)] = {
            "bge_mean_recall": safe_mean(bge_values),
            "e5_mean_recall": safe_mean(e5_values),
            "mean_delta_e5_minus_bge": (
                safe_mean(
                    [
                        row[f"recall_delta_e5_minus_bge@{k}"]
                        for row in rows
                    ]
                )
            ),
            "e5_better_queries": sum(
                row[f"recall_delta_e5_minus_bge@{k}"] > 0
                for row in rows
            ),
            "bge_better_queries": sum(
                row[f"recall_delta_e5_minus_bge@{k}"] < 0
                for row in rows
            ),
            "tie_queries": sum(
                row[f"recall_delta_e5_minus_bge@{k}"] == 0
                for row in rows
            ),
        }

    return summary


def print_report(summary: dict[str, Any]) -> None:
    query_count = summary["query_count"]
    primary_k = summary["primary_k"]

    print("\n" + "=" * 68)
    print("PHASE 4A — EMBEDDING ERROR ANALYSIS")
    print("=" * 68)

    print(f"Queries analyzed: {query_count}")
    print(f"Primary success criterion: complete Recall@{primary_k}")

    print("\n--- Query categories ---")

    for category in [
        "Both Success",
        "E5 Wins",
        "BGE Wins",
        "Multi-chunk Failure",
        "Both Fail",
    ]:
        count = summary["category_counts"].get(category, 0)
        percentage = (count / query_count * 100) if query_count else 0

        print(
            f"{category:<24} {count:>4} "
            f"({percentage:>5.1f}%)"
        )

    print(
        "\nQueries with different relevant-chunk ranking: "
        f"{summary['ranking_difference_count']}"
    )

    print("\n--- Per-K comparison ---")

    for k, metrics in summary["per_k_comparison"].items():
        print(
            f"Recall@{k}: "
            f"BGE={metrics['bge_mean_recall']:.4f}, "
            f"E5={metrics['e5_mean_recall']:.4f}, "
            f"Delta={metrics['mean_delta_e5_minus_bge']:+.4f}"
        )

        print(
            f"  E5 better={metrics['e5_better_queries']}, "
            f"BGE better={metrics['bge_better_queries']}, "
            f"Tie={metrics['tie_queries']}"
        )

    print("\n--- Latency ---")

    for model_name, metrics in summary["models"].items():
        print(f"\n{model_name}")

        print(
            f"  Embedding mean: "
            f"{metrics['embedding_ms_mean']:.3f} ms"
            if metrics["embedding_ms_mean"] is not None
            else "  Embedding mean: N/A"
        )

        print(
            f"  Retrieval mean: "
            f"{metrics['retrieval_ms_mean']:.3f} ms"
            if metrics["retrieval_ms_mean"] is not None
            else "  Retrieval mean: N/A"
        )

        print(
            f"  Total query mean: "
            f"{metrics['total_query_ms_mean']:.3f} ms"
            if metrics["total_query_ms_mean"] is not None
            else "  Total query mean: N/A"
        )

    print("\n" + "=" * 68)


def main() -> None:
    args = parse_args()

    input_path = args.input or find_latest_input()
    input_path = input_path.resolve()

    top_k_values = sorted(set(args.top_k))

    if not top_k_values or any(k <= 0 for k in top_k_values):
        raise ValueError("All top-k values must be positive integers.")

    if args.primary_k not in top_k_values:
        top_k_values.append(args.primary_k)
        top_k_values.sort()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input: {input_path}")
    print(f"Output directory: {args.output_dir.resolve()}")

    records = load_jsonl(input_path)

    print(f"Loaded records: {len(records)}")

    grouped, grouping_warnings = group_records(records)

    rows, pairing_warnings = analyze_pairs(
        grouped=grouped,
        top_k_values=top_k_values,
        primary_k=args.primary_k,
        strict_pairing=args.strict_pairing,
    )

    if not rows:
        raise ValueError(
            "No complete BGE/E5 query pairs were found. "
            "Check model_key/model_name and query_id fields."
        )

    summary = build_summary(
        rows=rows,
        top_k_values=top_k_values,
        primary_k=args.primary_k,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    per_query_csv = (
        args.output_dir
        / f"embedding_error_analysis_{timestamp}.csv"
    )

    summary_json = (
        args.output_dir
        / f"embedding_error_summary_{timestamp}.json"
    )

    per_query_jsonl = (
        args.output_dir
        / f"embedding_error_analysis_{timestamp}.jsonl"
    )

    latest_csv = args.output_dir / "embedding_error_analysis_latest.csv"
    latest_summary = args.output_dir / "embedding_error_summary_latest.json"
    latest_jsonl = args.output_dir / "embedding_error_analysis_latest.jsonl"

    write_csv(per_query_csv, rows)
    write_jsonl(per_query_jsonl, rows)

    with summary_json.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    # Also maintain stable filenames for downstream analysis.
    write_csv(latest_csv, rows)
    write_jsonl(latest_jsonl, rows)

    with latest_summary.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print_report(summary)

    all_warnings = grouping_warnings + pairing_warnings

    if all_warnings:
        print("\n--- Warnings ---")

        for warning in all_warnings:
            print(f"- {warning}")

    print("\n--- Output files ---")
    print(f"Per-query CSV:  {per_query_csv}")
    print(f"Per-query JSONL: {per_query_jsonl}")
    print(f"Summary JSON:   {summary_json}")
    print(f"Latest CSV:     {latest_csv}")
    print(f"Latest JSONL:   {latest_jsonl}")
    print(f"Latest summary: {latest_summary}")

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
