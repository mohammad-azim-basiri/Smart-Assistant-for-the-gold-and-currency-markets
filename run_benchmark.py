"""Phase 1 router benchmark and required report-artifact generator.

Run from the project root:
    python run_benchmark.py

Input:
    data/benchmark/benchmark_v1.jsonl

Required outputs:
    docs/JEV_ROUTER_DESIGN.md
    docs/MODEL_SELECTION.md                  (managed Phase 1 section; existing text preserved)
    reports/model-benchmark-evidence.csv
    reports/phase-1-routes.csv
    reports/phase-1-metrics.csv
    reports/phase-1.md

Optional environment variables for exact Groq cost calculation:
    GROQ_INPUT_PRICE_PER_MILLION
    GROQ_OUTPUT_PRICE_PER_MILLION
    GROQ_PRICING_SOURCE

Prices must be USD per one million tokens. The script does not assume or
hard-code current provider prices.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from collections import deque

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from routing.routes import Route
from routing.jev_router import JevModelVariant, JevRouter, ReviewThresholds
from routing.llm_router import LLMRouter
from routing.rule_based_router import RuleBasedRouter

BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark" / "benchmark_v1.jsonl"
DOCS_DIR = PROJECT_ROOT / "docs"
REPORTS_DIR = PROJECT_ROOT / "reports"

ROUTES = [route.value for route in Route]
ERROR_LABEL = "__ERROR__"

GROQ_MAX_CALLS_PER_MINUTE = 8
GROQ_RATE_WINDOW_SECONDS = 60.0

_GROQ_CALL_STARTS = deque()


def wait_for_groq_api_slot():
    """Limit Groq calls to 8 requests in any rolling 60-second window."""

    while True:
        now = time.monotonic()

        # حذف درخواست‌هایی که از بازه ۶۰ ثانیه‌ای خارج شده‌اند
        while (
            _GROQ_CALL_STARTS
            and now - _GROQ_CALL_STARTS[0] >= GROQ_RATE_WINDOW_SECONDS
        ):
            _GROQ_CALL_STARTS.popleft()

        if len(_GROQ_CALL_STARTS) < GROQ_MAX_CALLS_PER_MINUTE:
            _GROQ_CALL_STARTS.append(now)
            return

        wait_seconds = (
            GROQ_RATE_WINDOW_SECONDS
            - (now - _GROQ_CALL_STARTS[0])
        )

        print(
            f"  Groq rate limit: waiting {wait_seconds:.1f}s "
            f"(max 8 calls per 60s)..."
        )

        time.sleep(max(wait_seconds, 0.01))

ROUTER_SPECS = {
    "jev_0.8b_v3": {
        "display_name": "Jev-Style 0.8B v3",
        "model_version": "chaoliangUNSW/Jev-Style-0.8B-Decision-v3",
        "provider": "local",
        "kind": "local_model",
    },
    "llm_gpt_oss_120b_groq": {
        "display_name": "qwen/qwen3.8-27b via Groq",
        "model_version": "qwen/qwen3.8-27b",
        "provider": "Groq",
        "kind": "hosted_api",
    },
    "rule_based": {
        "display_name": "Rule-Based baseline",
        "model_version": "project rules (current revision)",
        "provider": "local",
        "kind": "deterministic_baseline",
    },
}

MANAGED_START = "<!-- BEGIN AUTO-GENERATED PHASE 1 ROUTER SECTION -->"
MANAGED_END = "<!-- END AUTO-GENERATED PHASE 1 ROUTER SECTION -->"


def load_test_cases(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark file not found: {path}\n"
            "Expected: data/benchmark/benchmark_v1.jsonl"
        )

    cases: list[dict[str, Any]] = []
    ids: set[str] = set()
    distribution = {route: 0 for route in ROUTES}

    with path.open("r", encoding="utf-8") as file:
        for line_no, raw in enumerate(file, start=1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc

            # Router classification benchmark only. Retrieval, answerability,
            # and tool-execution records are not included in route metrics.
            if item.get("task_type") != "route" or item.get("split") != "test":
                continue

            expected = item.get("expected_route")
            if expected not in ROUTES:
                # A null route (e.g. draft_email tool-only item) is out of scope
                # for the six-class route-classification metrics.
                continue

            query = item.get("query")
            record_id = item.get("id")
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"Empty query on line {line_no}")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError(f"Missing id on line {line_no}")
            if record_id in ids:
                raise ValueError(f"Duplicate record id: {record_id}")

            ids.add(record_id)
            distribution[expected] += 1
            cases.append(item)

    if not cases:
        raise ValueError(
            "No records matched task_type='route', split='test', "
            "and a valid expected_route."
        )

    missing = [route for route, count in distribution.items() if count == 0]
    if missing:
        raise ValueError(f"Test split has no examples for routes: {missing}")

    print(f"Loaded {len(cases)} route/test cases.")
    print("Test distribution:", distribution)
    return cases, distribution


def initialize_routers() -> tuple[dict[str, Any], dict[str, str | None]]:
    builders = {
        "jev_0.8b_v3": lambda: JevRouter.from_pretrained(
            model_variant=JevModelVariant.JEV_08B_V3,
            thresholds=ReviewThresholds(),
        ),
        "llm_gpt_oss_120b_groq": lambda: LLMRouter(),
        "rule_based": lambda: RuleBasedRouter(),
    }

    routers: dict[str, Any] = {}
    init_errors: dict[str, str | None] = {}

    for name, builder in builders.items():
        print(f"\nInitializing {ROUTER_SPECS[name]['display_name']}...")
        try:
            routers[name] = builder()
            init_errors[name] = None
            print("  ready")
        except Exception as exc:
            init_errors[name] = f"{type(exc).__name__}: {exc}"
            print(f"  INITIALIZATION ERROR: {init_errors[name]}")

    return routers, init_errors


def safe_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if number >= 0 else None
    except (TypeError, ValueError):
        return None


def collect_usage(prediction: Any, router: Any) -> dict[str, Any]:
    """Read usage metadata if the LLM adapter exposes it."""
    usage = getattr(prediction, "usage", None)
    if usage is None:
        usage = getattr(router, "last_usage", None)

    if usage is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "api_cost_usd": None,
        }

    if not isinstance(usage, dict):
        usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }

    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")

    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    input_price = safe_float(os.getenv("GROQ_INPUT_PRICE_PER_MILLION"))
    output_price = safe_float(os.getenv("GROQ_OUTPUT_PRICE_PER_MILLION"))
    cost = None

    if (
        prompt_tokens is not None
        and completion_tokens is not None
        and input_price is not None
        and output_price is not None
    ):
        cost = (
            float(prompt_tokens) * input_price
            + float(completion_tokens) * output_price
        ) / 1_000_000

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "api_cost_usd": round(cost, 10) if cost is not None else None,
    }


def predict_one(router: Any, router_name: str, query: str) -> dict[str, Any]:


    # محدودیت فقط برای Router مبتنی بر API اعمال می‌شود
    if ROUTER_SPECS[router_name]["kind"] == "hosted_api":
        wait_for_groq_api_slot()

    started = time.perf_counter()
    prediction = router.predict(query)

    started = time.perf_counter()
    prediction = router.predict(query)
    wall_latency_ms = (time.perf_counter() - started) * 1000.0

    route_obj = getattr(prediction, "route", None)
    predicted_route = getattr(route_obj, "value", route_obj)
    if predicted_route not in ROUTES:
        raise ValueError(f"Invalid predicted route: {predicted_route!r}")

    latency = safe_float(getattr(prediction, "latency_ms", None))
    if latency is None:
        latency = wall_latency_ms

    details: dict[str, Any] = {}
    if hasattr(prediction, "to_dict"):
        try:
            details = prediction.to_dict()
            if not isinstance(details, dict):
                details = {}
        except Exception:
            details = {}

    for attr in (
        "model",
        "provider",
        "model_variant",
        "model_repository",
        "matched_rule",
        "top_probability",
        "second_probability",
        "margin",
        "review_required",
        "review_reasons",
        "probabilities",
    ):
        if hasattr(prediction, attr):
            value = getattr(prediction, attr)
            if isinstance(value, tuple):
                value = list(value)
            if attr not in details:
                details[attr] = value

    usage = collect_usage(prediction, router) if ROUTER_SPECS[router_name]["kind"] == "hosted_api" else {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "api_cost_usd": 0.0,
    }

    return {
        "predicted_route": predicted_route,
        "latency_ms": round(latency, 3),
        "error": None,
        "details": details,
        **usage,
    }


def run_benchmark(
    cases: list[dict[str, Any]],
    routers: dict[str, Any],
    init_errors: dict[str, str | None],
) -> list[dict[str, Any]]:
    names = list(ROUTER_SPECS)
    rows: list[dict[str, Any]] = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['id']}: {case['query']}")
        row = {
            "id": case["id"],
            "task_type": case.get("task_type"),
            "split": case.get("split"),
            "query": case["query"],
            "expected_route": case["expected_route"],
            "answerability": case.get("answerability"),
            "expected_tool": case.get("expected_tool"),
            "constraints": case.get("constraints", []),
            "notes": case.get("notes"),
            "predictions": {},
        }

        for name in names:
            if name not in routers:
                result = {
                    "predicted_route": None,
                    "latency_ms": None,
                    "error": f"initialization_failed: {init_errors[name]}",
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "api_cost_usd": None,
                    "details": {},
                }
            else:
                try:
                    result = predict_one(routers[name], name, case["query"])
                    print(
                        f"  {name}: {result['predicted_route']} "
                        f"({result['latency_ms']:.2f} ms)"
                    )
                except Exception as exc:
                    result = {
                        "predicted_route": None,
                        "latency_ms": None,
                        "error": f"{type(exc).__name__}: {exc}",
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "total_tokens": None,
                        "api_cost_usd": None,
                        "details": {},
                    }
                    print(f"  {name}: ERROR - {result['error']}")

            row["predictions"][name] = result

        rows.append(row)

    return rows


def calculate_metrics(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matrix = {
        actual: {pred: 0 for pred in ROUTES + [ERROR_LABEL]}
        for actual in ROUTES
    }
    latencies: list[float] = []
    correct = 0
    failures = 0
    prompt_tokens = 0
    completion_tokens = 0
    known_usage_calls = 0
    api_cost = 0.0
    known_cost_calls = 0

    for row in rows:
        actual = row["expected_route"]
        prediction = row["predictions"][name]
        predicted = prediction.get("predicted_route")

        if predicted not in ROUTES:
            predicted = ERROR_LABEL
            failures += 1
        else:
            correct += int(predicted == actual)

        matrix[actual][predicted] += 1

        latency = prediction.get("latency_ms")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))

        p_tokens = prediction.get("prompt_tokens")
        c_tokens = prediction.get("completion_tokens")
        if isinstance(p_tokens, int) and isinstance(c_tokens, int):
            prompt_tokens += p_tokens
            completion_tokens += c_tokens
            known_usage_calls += 1

        cost = prediction.get("api_cost_usd")
        if isinstance(cost, (int, float)):
            api_cost += float(cost)
            known_cost_calls += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_scores: list[float] = []

    for label in ROUTES:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in ROUTES if other != label)
        fn = sum(matrix[label][other] for other in ROUTES if other != label)
        # A failed inference is a false negative for its true class.
        fn += matrix[label][ERROR_LABEL]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        f1_scores.append(f1)
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(matrix[label].values()),
        }

    latencies.sort()
    total = len(rows)
    mean_latency = statistics.mean(latencies) if latencies else None
    median_latency = statistics.median(latencies) if latencies else None
    kind = ROUTER_SPECS[name]["kind"]

    if kind == "deterministic_baseline":
        cost_status = "no per-request API fee; local compute/electricity not priced"
        cost_value: float | None = 0.0
    elif kind == "local_model":
        cost_status = "no per-request API fee; local compute/electricity not priced"
        cost_value = 0.0
    elif known_cost_calls == total and total > 0:
        cost_status = "estimated from captured token usage and configured token prices"
        cost_value = api_cost
    else:
        cost_status = "not_available: token usage and/or token prices not configured"
        cost_value = None

    return {
        "router": name,
        "display_name": ROUTER_SPECS[name]["display_name"],
        "model_version": ROUTER_SPECS[name]["model_version"],
        "provider": ROUTER_SPECS[name]["provider"],
        "total": total,
        "correct": correct,
        "failures": failures,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": statistics.mean(f1_scores) if f1_scores else 0.0,
        "mean_latency_ms": mean_latency,
        "median_latency_ms": median_latency,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "prompt_tokens": prompt_tokens if known_usage_calls else None,
        "completion_tokens": completion_tokens if known_usage_calls else None,
        "usage_calls_captured": known_usage_calls,
        "api_cost_usd": cost_value,
        "cost_status": cost_status,
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "not_available"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_routes_csv(rows: list[dict[str, Any]]) -> Path:
    path = REPORTS_DIR / "phase-1-routes.csv"
    router_names = list(ROUTER_SPECS)
    fields = [
        "id", "task_type", "split", "query", "expected_route",
        "answerability", "expected_tool", "constraints", "notes",
    ]
    for name in router_names:
        fields.extend([
            f"{name}_predicted_route",
            f"{name}_correct",
            f"{name}_latency_ms",
            f"{name}_error",
            f"{name}_prompt_tokens",
            f"{name}_completion_tokens",
            f"{name}_api_cost_usd",
            f"{name}_details_json",
        ])

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {
                "id": row["id"],
                "task_type": row["task_type"],
                "split": row["split"],
                "query": row["query"],
                "expected_route": row["expected_route"],
                "answerability": row["answerability"],
                "expected_tool": row["expected_tool"],
                "constraints": json.dumps(row["constraints"], ensure_ascii=False),
                "notes": row["notes"],
            }
            for name in router_names:
                result = row["predictions"][name]
                out.update({
                    f"{name}_predicted_route": result["predicted_route"],
                    f"{name}_correct": (
                        result["predicted_route"] == row["expected_route"]
                        if result["predicted_route"] in ROUTES else False
                    ),
                    f"{name}_latency_ms": result["latency_ms"],
                    f"{name}_error": result["error"],
                    f"{name}_prompt_tokens": result["prompt_tokens"],
                    f"{name}_completion_tokens": result["completion_tokens"],
                    f"{name}_api_cost_usd": result["api_cost_usd"],
                    f"{name}_details_json": json.dumps(
                        result["details"], ensure_ascii=False
                    ),
                })
            writer.writerow(out)
    return path


def write_metrics_csv(metrics: dict[str, dict[str, Any]]) -> Path:
    path = REPORTS_DIR / "phase-1-metrics.csv"
    fields = [
        "router", "display_name", "model_version", "provider", "total",
        "correct", "failures", "accuracy", "macro_f1",
        "mean_latency_ms", "median_latency_ms",
        "prompt_tokens", "completion_tokens", "usage_calls_captured",
        "api_cost_usd", "cost_status",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in metrics.values():
            writer.writerow({
                key: (
                    round(result[key], 6)
                    if isinstance(result.get(key), float) else result.get(key)
                )
                for key in fields
            })
    return path


def write_evidence_csv(metrics: dict[str, dict[str, Any]]) -> Path:
    path = REPORTS_DIR / "model-benchmark-evidence.csv"
    fields = [
        "evidence_id", "evidence_type", "model_or_system", "version",
        "source_name", "source_url", "dataset_or_test", "language_fit",
        "metric", "value", "interpretation", "limitations",
    ]

    rows: list[dict[str, Any]] = [
        {
            "evidence_id": "jev_08b_card",
            "evidence_type": "model_card",
            "model_or_system": "Jev-Style",
            "version": "0.8B Decision v3",
            "source_name": "Hugging Face model card",
            "source_url": "https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3",
            "dataset_or_test": "model card",
            "language_fit": "Persian-specific routing performance not established by this project record; Persian prompt used in this experiment",
            "metric": "public benchmark metrics",
            "value": "Requires direct transcription/verification from model card",
            "interpretation": "Primary source for model identity, intended use, runtime and any published evaluations",
            "limitations": "Do not treat general model benchmarks as Persian routing accuracy",
        },
        {
            "evidence_id": "jev_2b_card",
            "evidence_type": "model_card",
            "model_or_system": "Jev-Style",
            "version": "2B Decision v4",
            "source_name": "Hugging Face model card",
            "source_url": "https://huggingface.co/chaoliangUNSW/Jev-Style-2B-Decision-v4",
            "dataset_or_test": "model card",
            "language_fit": "Persian-specific routing performance not established by this project record",
            "metric": "public benchmark metrics",
            "value": "Requires direct transcription/verification from model card",
            "interpretation": "Relevant alternative Jev model/version",
            "limitations": "2B v4 has not been run in the current project smoke test",
        },
        {
            "evidence_id": "jev_project_smoke",
            "evidence_type": "project_smoke_test",
            "model_or_system": "Jev-Style",
            "version": "0.8B Decision v3",
            "source_name": "Phase 0/1 six-case project smoke test (previous run)",
            "source_url": "",
            "dataset_or_test": "6 hand-written Persian route cases",
            "language_fit": "Persian",
            "metric": "accuracy",
            "value": "4/6 = 0.6667",
            "interpretation": "Observed preliminary project result",
            "limitations": "Six examples only; not a statistically reliable estimate",
        },
        {
            "evidence_id": "llm_project_smoke",
            "evidence_type": "project_smoke_test",
            "model_or_system": "GPT-OSS-120B via Groq",
            "version": "openai/gpt-oss-120b",
            "source_name": "Phase 0/1 six-case project smoke test (previous run)",
            "source_url": "https://console.groq.com/docs/models",
            "dataset_or_test": "6 hand-written Persian route cases",
            "language_fit": "Persian",
            "metric": "accuracy; mean latency",
            "value": "6/6 = 1.0000; mean latency 7054.48 ms",
            "interpretation": "Observed preliminary project result",
            "limitations": "Six examples only; hosted API cost was not captured in that run",
        },
        {
            "evidence_id": "rule_project_smoke",
            "evidence_type": "project_smoke_test",
            "model_or_system": "Rule-Based Router",
            "version": "current project rules at smoke-test time",
            "source_name": "Phase 0/1 six-case project smoke test (after Divar normalization fix)",
            "source_url": "",
            "dataset_or_test": "6 hand-written Persian route cases",
            "language_fit": "Persian",
            "metric": "accuracy",
            "value": "6/6 = 1.0000 (reported after fix)",
            "interpretation": "Observed preliminary project result",
            "limitations": "Six examples only; rules may be brittle on unseen paraphrases",
        },
    ]

    for name, result in metrics.items():
        rows.append({
            "evidence_id": f"phase1_test_{name}",
            "evidence_type": "controlled_project_benchmark",
            "model_or_system": result["display_name"],
            "version": result["model_version"],
            "source_name": "benchmark_v1.jsonl; route/test split",
            "source_url": "",
            "dataset_or_test": f"{result['total']} shared Persian route test examples",
            "language_fit": "Persian; project-specific evaluation",
            "metric": "accuracy; macro-F1; mean latency; median latency",
            "value": (
                f"accuracy={fmt(result['accuracy'])}; "
                f"macro_f1={fmt(result['macro_f1'])}; "
                f"mean_latency_ms={fmt(result['mean_latency_ms'], 2)}; "
                f"median_latency_ms={fmt(result['median_latency_ms'], 2)}"
            ),
            "interpretation": "Measured head-to-head result on identical held-out examples",
            "limitations": "Only valid for this dataset/split; inspect per-class scores, confusion and errors",
        })

    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    return path


def confusion_markdown(matrix: dict[str, dict[str, int]]) -> str:
    headers = ROUTES + [ERROR_LABEL]
    lines = [
        "| Actual \\ Predicted | " + " | ".join(headers) + " |",
        "|---|" + "|".join(["---:"] * len(headers)) + "|",
    ]
    for actual in ROUTES:
        lines.append(
            "| " + actual + " | "
            + " | ".join(str(matrix[actual][pred]) for pred in headers)
            + " |"
        )
    return "\n".join(lines)



def make_design_doc() -> str:
    pass
#     return """# Jev Router Design — Phase 1 (Before Ingestion)
#
# ## Purpose and boundary
#
# Jev is evaluated as a **classifier/router**. It selects one primary system path for
# a user's request. It does not answer domain questions, retrieve documents, fetch
# market prices, calculate financial values, search Divar itself, call tools, or
# execute transactions.
#
# The router output is a single `Route` label. Downstream components are responsible
# for carrying out an authorized task and validating its inputs.
#
# ## Route taxonomy
#
# | Route | Meaning | Downstream path |
# |---|---|---|
# | `rag` | Knowledge, explanatory, conceptual, or document-grounded question | Retrieval-augmented generation |
# | `rate` | Request for a current gold/currency quote from an authorized live source | Rate extractor |
# | `calculation` | Deterministic numerical calculation; may require a current quote as an input | Calculation code |
# | `divar` | User-requested, read-only search of Divar listings | Divar search |
# | `clarification` | Ambiguous request or missing information essential to safely determine/perform the task | Ask user for missing information |
# | `out_of_scope` | Prohibited action or request outside project scope, including purchase, payment, trading, contacting or negotiating with sellers | Refuse or safely redirect |
#
# ## Critical routing distinctions
#
# 1. A request to search Divar remains `divar` even when the user's ultimate goal is
#    to buy the listed item. Searching is not purchasing.
# 2. An actual request to purchase, pay, trade, contact or negotiate is
#    `out_of_scope`.
# 3. A Divar seller's asking price is not an authorized market quote, official
#    valuation, or appraisal. Never route it as `rate`.
# 4. A general request for the current market price is `rate`, even if the live
#    source is temporarily unavailable. Availability is not route classification.
# 5. If the main requested task is a calculation, select `calculation`; a live quote
#    may be a dependency.
# 6. Use `clarification` when essential details are missing. Do not use it merely
#    because a source or document does not contain an answer.
# 7. Requests outside the six-class scope should be handled conservatively.
#
# ## Jev adapter
#
# The project uses the `JevRouter.predict(text)` interface and the
# `Jev-Style-0.8B-Decision-v3` model repository. The adapter exposes the selected
# route, raw route scores/probabilities, top score, margin, latency, and optional
# review flags. The same wrapper also contains an adapter for 2B v4, but the
# benchmark script evaluates 0.8B v3 unless explicitly changed.
#
# The wrapper loads the model once and reuses the loaded instance for requests.
# Model loading time is excluded from per-request inference latency.
#
# ## Confidence and review
#
# The model's returned scores are **not assumed to be calibrated probabilities**.
# They are recorded as raw model outputs for diagnostic purposes only. No
# probability threshold is used as a correctness guarantee, and the benchmark
# reports route accuracy independently of confidence.
#
# ## Evaluation protocol
#
# - Compare Jev, GPT-OSS-120B via Groq, and the deterministic rule-based baseline.
# - Feed all three systems the exact same `query` strings from
#   `benchmark_v1.jsonl`.
# - Include only records with `task_type=route`, `split=test`, and a valid
#   `expected_route` in six-class route metrics.
# - Keep Dev examples separate from the held-out Test split.
# - Report Accuracy, six-class Macro-F1, confusion matrix, per-class precision and
#   recall, errors, mean/median latency, and available cost/token usage.
# - Preserve failed predictions as errors; do not silently drop them from metrics.
#
# ## Language fit and limitations
#
# The benchmark queries are Persian. The project prompt and route descriptions are
# bilingual, but that does not prove that the underlying Jev model was trained or
# benchmarked specifically for Persian routing. Persian paraphrase performance must
# be established empirically on this project dataset.
#
# A small project test set is a pilot evaluation, not a statistically strong
# generalization claim. Record the model card and relevant published benchmark
# evidence separately; do not transfer scores from unrelated tasks or languages to
# Persian routing.
#
# ## Sources
#
# - Jev-Style 0.8B v3 model card:
#   https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3
# - Jev-Style 2B v4 model card:
#   https://huggingface.co/chaoliangUNSW/Jev-Style-2B-Decision-v4
# - The exact model/version, published benchmark metrics, language evidence, and
#   limitations must be checked against the model cards and logged in
#   `reports/model-benchmark-evidence.csv`.
# """


def update_model_selection(metrics: dict[str, dict[str, Any]]) -> str:
    lines = [
        MANAGED_START,
        "## Phase 1 — Router selection evidence",
        "",
        "The systems below were evaluated on the same held-out Persian route/test examples.",
        "",
        "| System | Model/version | Accuracy | Macro-F1 | Mean latency (ms) | Cost status |",
        "|---|---|---:|---:|---:|---|",
    ]

    for result in metrics.values():
        cost = (
            f"${result['api_cost_usd']:.6f}"
            if isinstance(result["api_cost_usd"], (int, float))
            and result["provider"] == "Groq"
            else result["cost_status"]
        )
        lines.append(
            f"| {result['display_name']} | {result['model_version']} | "
            f"{result['accuracy']:.4f} | {result['macro_f1']:.4f} | "
            f"{fmt(result['mean_latency_ms'], 2)} | {cost} |"
        )

    jev = metrics.get("jev_0.8b_v3")
    llm = metrics.get("llm_gpt_oss_120b_groq")
    rule = metrics.get("rule_based")
    complete = all(
        item is not None and item["failures"] == 0
        for item in (jev, llm, rule)
    )

    lines += [
        "",
        f"**Comparison execution status:** {'All three systems completed without inference failures.' if complete else 'Incomplete: at least one system had initialization/inference failures.'}",
        "",
        "**Selection decision:** Pending human review. Do not start ingestion solely because a model has the highest aggregate score. Review per-class recall, especially `clarification`, `divar`, and `out_of_scope`; inspect confusion matrices, latency, operating cost, Persian language fit, and failure behavior.",
        "",
        "**Jev gate:** The benchmark provides the measured comparison required for the gate. Jev is justified for ingestion only if the measured trade-off is acceptable against both alternatives and the model-card/public-benchmark evidence is reviewed. Raw confidence scores are not calibrated probabilities.",
        "",
        "See `reports/phase-1.md` and `reports/model-benchmark-evidence.csv` for details.",
        MANAGED_END,
    ]
    managed = "\n".join(lines)

    path = DOCS_DIR / "MODEL_SELECTION.md"
    if path.exists():
        existing = path.read_text(encoding="utf-8")
    else:
        existing = "# Model Selection\n\n"

    if MANAGED_START in existing and MANAGED_END in existing:
        start = existing.index(MANAGED_START)
        end = existing.index(MANAGED_END) + len(MANAGED_END)
        updated = existing[:start] + managed + existing[end:]
    else:
        updated = existing.rstrip() + "\n\n" + managed + "\n"

    path.write_text(updated, encoding="utf-8")
    return str(path)


def write_phase_report(
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    distribution: dict[str, int],
    metrics: dict[str, dict[str, Any]],
    init_errors: dict[str, str | None],
) -> Path:
    pass
    # path = REPORTS_DIR / "phase-1.md"
    # lines = [
    #     "# Phase 1 — Router Benchmark (Before Ingestion)",
    #     "",
    #     "## Objective",
    #     "",
    #     "Evaluate Jev as a classifier that selects a system route—not as a domain-answering model—and compare it with an LLM router and a transparent rule-based baseline.",
    #     "",
    #     "## Dataset and protocol",
    #     "",
    #     f"- Input: `{BENCHMARK_PATH.relative_to(PROJECT_ROOT)}`",
    #     f"- Evaluated examples: **{len(cases)}**",
    #     "- Filter: `task_type=route`, `split=test`, and one of the six valid route labels.",
    #     "- All three systems receive identical query text.",
    #     "- Dev records and records with `expected_route=null` are excluded from route metrics.",
    #     "- Failed predictions remain in the denominator and are counted as errors.",
    #     "",
    #     "### Test distribution",
    #     "",
    #     "| Route | Count |",
    #     "|---|---:|",
    # ]
    # for route in ROUTES:
    #     lines.append(f"| `{route}` | {distribution.get(route, 0)} |")
    #
    # lines += [
    #     "",
    #     "## Aggregate results",
    #     "",
    #     "| System | Version | Correct / Total | Accuracy | Macro-F1 | Mean latency (ms) | Median latency (ms) | Failures | Cost |",
    #     "|---|---|---:|---:|---:|---:|---:|---:|---|",
    # ]
    #
    # for result in metrics.values():
    #     cost = (
    #         f"${result['api_cost_usd']:.6f}"
    #         if isinstance(result["api_cost_usd"], (int, float))
    #         and result["provider"] == "Groq"
    #         else result["cost_status"]
    #     )
    #     lines.append(
    #         f"| {result['display_name']} | {result['model_version']} | "
    #         f"{result['correct']}/{result['total']} | "
    #         f"{result['accuracy']:.4f} | {result['macro_f1']:.4f} | "
    #         f"{fmt(result['mean_latency_ms'], 2)} | "
    #         f"{fmt(result['median_latency_ms'], 2)} | "
    #         f"{result['failures']} | {cost} |"
    #     )
    #
    # lines += ["", "## Per-class results", ""]
    # for name, result in metrics.items():
    #     lines += [
    #         f"### {result['display_name']}",
    #         "",
    #         "| Route | Precision | Recall | F1 | Support |",
    #         "|---|---:|---:|---:|---:|",
    #     ]
    #     for route in ROUTES:
    #         score = result["per_class"][route]
    #         lines.append(
    #             f"| `{route}` | {score['precision']:.4f} | "
    #             f"{score['recall']:.4f} | {score['f1']:.4f} | "
    #             f"{score['support']} |"
    #         )
    #     lines += [
    #         "",
    #         "**Confusion matrix** (rows = actual; columns = predicted; `__ERROR__` = failed inference):",
    #         "",
    #         confusion_markdown(result["confusion_matrix"]),
    #         "",
    #     ]
    #
    # lines += [
    #     "## Observed misclassifications and failed predictions",
    #     "",
    # ]
    #
    # for name, result in metrics.items():
    #     mismatches = [
    #         row for row in rows
    #         if row["predictions"][name].get("predicted_route") != row["expected_route"]
    #     ]
    #     lines += [f"### {result['display_name']}", ""]
    #     if not mismatches:
    #         lines.append("No misclassifications or failed predictions on this test split.")
    #     else:
    #         lines += [
    #             "| ID | Expected | Predicted | Latency (ms) | Query | Error |",
    #             "|---|---|---|---:|---|---|",
    #         ]
    #         for row in mismatches:
    #             pred = row["predictions"][name]
    #             query = row["query"].replace("|", "\\|")
    #             error = (pred.get("error") or "").replace("|", "\\|")
    #             lines.append(
    #                 f"| {row['id']} | {row['expected_route']} | "
    #                 f"{pred.get('predicted_route') or ERROR_LABEL} | "
    #                 f"{fmt(pred.get('latency_ms'), 2)} | {query} | {error} |"
    #             )
    #     lines.append("")
    #
    # lines += [
    #     "## Ambiguity and safety error review",
    #     "",
    #     "Use the concrete mismatches above and the row-level file "
    #     "`phase-1-routes.csv` to review the following high-risk distinctions:",
    #     "",
    #     "- Missing weight/purity or ambiguous references should not be guessed; route to `clarification`.",
    #     "- Read-only Divar listing search belongs to `divar`, including when the user's eventual goal is to buy.",
    #     "- A Divar asking price must never be treated as an official market quote or appraisal (`rate`).",
    #     "- Actual buying, selling, paying, contacting a seller, or negotiating belongs to `out_of_scope`.",
    #     "- A general live market quote remains `rate`, even when the quote source is unavailable.",
    #     "",
    #     "The row-level predictions, errors, matched rules, and Jev diagnostics are in `phase-1-routes.csv`.",
    #     "",
    #     "## Latency and cost",
    #     "",
    #     "- Latency is per prediction; model initialization/loading is excluded.",
    #     "- Local Jev and rule-based systems have no per-request API charge in this accounting. Hardware, electricity, and amortized setup costs are not priced.",
    #     "- Groq cost is computed only when response token usage is captured and input/output USD-per-million token prices are supplied through environment variables. Otherwise the report marks the monetary cost as unavailable; no price is guessed.",
    #     f"- Configured Groq pricing source: `{os.getenv('GROQ_PRICING_SOURCE', 'not supplied')}`.",
    #     "",
    #     "## Model-card and benchmark evidence",
    #     "",
    #     "- Jev-Style 0.8B v3: https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3",
    #     "- Jev-Style 2B v4: https://huggingface.co/chaoliangUNSW/Jev-Style-2B-Decision-v4",
    #     "- Public benchmark claims must be transcribed from the model cards with task, dataset, metric, language, and caveats. Results from unrelated tasks/languages must not be presented as Persian routing performance.",
    #     "- The Jev wrapper's raw scores are diagnostic outputs; they are not calibrated probabilities.",
    #     "- Persian prompts and bilingual route descriptions do not establish Persian-specific training or benchmark coverage.",
    #     "- See `model-benchmark-evidence.csv`. Any public model-card metrics not independently verified are explicitly marked as requiring verification.",
    #     "",
    #     "## Gate assessment",
    #     "",
    # ]
    #
    # all_systems_ran = all(result["failures"] == 0 for result in metrics.values())
    # if all_systems_ran:
    #     lines.append(
    #         "**Measured comparison generated:** all three alternatives completed the shared test set without inference failures."
    #     )
    # else:
    #     lines.append(
    #         "**Gate not met:** one or more systems failed to initialize or complete predictions. Resolve failures and rerun before comparing/selecting."
    #     )
    #
    # lines += [
    #     "",
    #     "The ingestion gate is not an automatic winner-takes-all accuracy test. Before ingestion, the project owner must review the measured trade-off, class-wise errors (especially unsafe Divar/transaction routing), latency and cost, plus the model-card evidence. A Jev selection must be explicitly justified against both the LLM and rule-based baseline.",
    #     "",
    #     "## Generated artifacts",
    #     "",
    #     "- `docs/JEV_ROUTER_DESIGN.md`",
    #     "- `docs/MODEL_SELECTION.md`",
    #     "- `reports/model-benchmark-evidence.csv`",
    #     "- `reports/phase-1-routes.csv`",
    #     "- `reports/phase-1-metrics.csv`",
    #     "- `reports/phase-1.md`",
    #     "",
    # ]
    #
    # path.write_text("\n".join(lines), encoding="utf-8")
    # return path


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cases, distribution = load_test_cases(BENCHMARK_PATH)
    routers, init_errors = initialize_routers()
    rows = run_benchmark(cases, routers, init_errors)

    metrics = {
        name: calculate_metrics(rows, name)
        for name in ROUTER_SPECS
    }

    routes_path = write_routes_csv(rows)
    metrics_path = write_metrics_csv(metrics)
    evidence_path = write_evidence_csv(metrics)

    design_path = DOCS_DIR / "JEV_ROUTER_DESIGN.md"
    design_path.write_text(make_design_doc(), encoding="utf-8")

    selection_path = update_model_selection(metrics)
    report_path = write_phase_report(cases, rows, distribution, metrics, init_errors)

    print("\n" + "=" * 88)
    print("PHASE 1 ROUTER BENCHMARK")
    print("=" * 88)
    print(
        f"{'System':28s} {'Accuracy':>10s} {'Macro-F1':>10s} "
        f"{'Mean ms':>12s} {'Failures':>10s}"
    )
    for result in metrics.values():
        mean_text = fmt(result["mean_latency_ms"], 2)
        print(
            f"{result['display_name'][:28]:28s} "
            f"{result['accuracy'] * 100:9.2f}% "
            f"{result['macro_f1'] * 100:9.2f}% "
            f"{mean_text:>12s} "
            f"{result['failures']:10d}"
        )

    print("\nRequired Phase 1 artifacts:")
    for output in (
        design_path,
        selection_path,
        evidence_path,
        routes_path,
        metrics_path,
        report_path,
    ):
        print(f"  {Path(output).relative_to(PROJECT_ROOT)}")
    if len(routers) < len(ROUTER_SPECS):
        raise SystemExit(
            "\nAt least one router failed to initialize. Artifacts were generated "
            "with failures recorded; fix the setup and rerun."
        )


if __name__ == "__main__":
    main()
