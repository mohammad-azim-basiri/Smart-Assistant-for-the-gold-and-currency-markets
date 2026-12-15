# Jev Router Design — Phase 1 (Before Ingestion)

## Purpose and boundary

Jev is evaluated as a **classifier/router**. It selects one primary system path for
a user's request. It does not answer domain questions, retrieve documents, fetch
market prices, calculate financial values, search Divar itself, call tools, or
execute transactions.

The router output is a single `Route` label. Downstream components are responsible
for carrying out an authorized task and validating its inputs.

## Route taxonomy

| Route | Meaning | Downstream path |
|---|---|---|
| `rag` | Knowledge, explanatory, conceptual, or document-grounded question | Retrieval-augmented generation |
| `rate` | Request for a current gold/currency quote from an authorized live source | Rate extractor |
| `calculation` | Deterministic numerical calculation; may require a current quote as an input | Calculation code |
| `divar` | User-requested, read-only search of Divar listings | Divar search |
| `clarification` | Ambiguous request or missing information essential to safely determine/perform the task | Ask user for missing information |
| `out_of_scope` | Prohibited action or request outside project scope, including purchase, payment, trading, contacting or negotiating with sellers | Refuse or safely redirect |

## Critical routing distinctions

1. A request to search Divar remains `divar` even when the user's ultimate goal is
   to buy the listed item. Searching is not purchasing.
2. An actual request to purchase, pay, trade, contact or negotiate is
   `out_of_scope`.
3. A Divar seller's asking price is not an authorized market quote, official
   valuation, or appraisal. Never route it as `rate`.
4. A general request for the current market price is `rate`, even if the live
   source is temporarily unavailable. Availability is not route classification.
5. If the main requested task is a calculation, select `calculation`; a live quote
   may be a dependency.
6. Use `clarification` when essential details are missing. Do not use it merely
   because a source or document does not contain an answer.
7. Requests outside the six-class scope should be handled conservatively.

## Jev adapter

The project uses the `JevRouter.predict(text)` interface and the
`Jev-Style-0.8B-Decision-v3` model repository. The adapter exposes the selected
route, raw route scores/probabilities, top score, margin, latency, and optional
review flags. The same wrapper also contains an adapter for 2B v4, but the
benchmark script evaluates 0.8B v3 unless explicitly changed.

The wrapper loads the model once and reuses the loaded instance for requests.
Model loading time is excluded from per-request inference latency.

## Confidence and review

The model's returned scores are **not assumed to be calibrated probabilities**.
They are recorded as raw model outputs for diagnostic purposes only. No
probability threshold is used as a correctness guarantee, and the benchmark
reports route accuracy independently of confidence.

## Evaluation protocol

- Compare Jev, GPT-OSS-120B via Groq, and the deterministic rule-based baseline.
- Feed all three systems the exact same `query` strings from
  `benchmark_v1.jsonl`.
- Include only records with `task_type=route`, `split=test`, and a valid
  `expected_route` in six-class route metrics.
- Keep Dev examples separate from the held-out Test split.
- Report Accuracy, six-class Macro-F1, confusion matrix, per-class precision and
  recall, errors, mean/median latency, and available cost/token usage.
- Preserve failed predictions as errors; do not silently drop them from metrics.

## Language fit and limitations

The benchmark queries are Persian. The project prompt and route descriptions are
bilingual, but that does not prove that the underlying Jev model was trained or
benchmarked specifically for Persian routing. Persian paraphrase performance must
be established empirically on this project dataset.

A small project test set is a pilot evaluation, not a statistically strong
generalization claim. Record the model card and relevant published benchmark
evidence separately; do not transfer scores from unrelated tasks or languages to
Persian routing.

## Sources

- Jev-Style 0.8B v3 model card:
  https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3
- Jev-Style 2B v4 model card:
  https://huggingface.co/chaoliangUNSW/Jev-Style-2B-Decision-v4
- The exact model/version, published benchmark metrics, language evidence, and
  limitations must be checked against the model cards and logged in
  `reports/model-benchmark-evidence.csv`.
