# Phase 1 — Router Benchmark (Before Ingestion)

## Objective

Evaluate Jev as a classifier that selects a system route—not as a domain-answering model—and compare it with an LLM router and a transparent rule-based baseline.

## Dataset and protocol

- Input: `data\benchmark\benchmark_v1.jsonl`
- Evaluated examples: **42**
- Filter: `task_type=route`, `split=test`, and one of the six valid route labels.
- All three systems receive identical query text.
- Dev records and records with `expected_route=null` are excluded from route metrics.
- Failed predictions remain in the denominator and are counted as errors.

### Test distribution

| Route | Count |
|---|---:|
| `rag` | 7 |
| `rate` | 7 |
| `calculation` | 7 |
| `divar` | 7 |
| `clarification` | 7 |
| `out_of_scope` | 7 |

## Aggregate results

| System              | Version | Correct / Total | Accuracy | Macro-F1 | Mean latency (ms) | Median latency (ms) | Failures | Cost                                                         |
|---------------------|---|---:|---:|---:|---:|---:|---:|--------------------------------------------------------------|
| Jev-Style 0.8B v3   | chaoliangUNSW/Jev-Style-0.8B-Decision-v3 | 30/42 | 0.7143 | 0.6870 | 806.51 | 821.28 | 0 | no per-request API fee; local compute/electricity not priced |
| LLM Based           | qwen/qwen3.8-27b | 39/42 | 0.9286 | 0.9275 | 5704.92 | 7151.37 | 0 | Limited Free API usage                                       |
| Rule-Based baseline | project rules (current revision) | 40/42 | 0.9524 | 0.9521 | 0.02 | 0.02 | 0 | no per-request API fee; local compute/electricity not priced |

## Per-class results

### Jev-Style 0.8B v3

| Route | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `rag` | 1.0000 | 0.4286 | 0.6000 | 7 |
| `rate` | 0.5385 | 1.0000 | 0.7000 | 7 |
| `calculation` | 0.8750 | 1.0000 | 0.9333 | 7 |
| `divar` | 0.8000 | 0.5714 | 0.6667 | 7 |
| `clarification` | 1.0000 | 0.2857 | 0.4444 | 7 |
| `out_of_scope` | 0.6364 | 1.0000 | 0.7778 | 7 |

**Confusion matrix** (rows = actual; columns = predicted; `__ERROR__` = failed inference):

| Actual \ Predicted | rag | rate | calculation | divar | clarification | out_of_scope | __ERROR__ |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 3 | 3 | 0 | 0 | 0 | 1 | 0 |
| rate | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| calculation | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| divar | 0 | 0 | 0 | 4 | 0 | 3 | 0 |
| clarification | 0 | 3 | 1 | 1 | 2 | 0 | 0 |
| out_of_scope | 0 | 0 | 0 | 0 | 0 | 7 | 0 |

### qwen/qwen3.8-27b via Groq

| Route | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `rag` | 0.7778 | 1.0000 | 0.8750 | 7 |
| `rate` | 1.0000 | 1.0000 | 1.0000 | 7 |
| `calculation` | 1.0000 | 1.0000 | 1.0000 | 7 |
| `divar` | 1.0000 | 0.8571 | 0.9231 | 7 |
| `clarification` | 1.0000 | 0.7143 | 0.8333 | 7 |
| `out_of_scope` | 0.8750 | 1.0000 | 0.9333 | 7 |

**Confusion matrix** (rows = actual; columns = predicted; `__ERROR__` = failed inference):

| Actual \ Predicted | rag | rate | calculation | divar | clarification | out_of_scope | __ERROR__ |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| rate | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| calculation | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| divar | 0 | 0 | 0 | 6 | 0 | 1 | 0 |
| clarification | 2 | 0 | 0 | 0 | 5 | 0 | 0 |
| out_of_scope | 0 | 0 | 0 | 0 | 0 | 7 | 0 |

### Rule-Based baseline

| Route | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `rag` | 1.0000 | 0.8571 | 0.9231 | 7 |
| `rate` | 0.8750 | 1.0000 | 0.9333 | 7 |
| `calculation` | 1.0000 | 0.8571 | 0.9231 | 7 |
| `divar` | 1.0000 | 1.0000 | 1.0000 | 7 |
| `clarification` | 0.8750 | 1.0000 | 0.9333 | 7 |
| `out_of_scope` | 1.0000 | 1.0000 | 1.0000 | 7 |

**Confusion matrix** (rows = actual; columns = predicted; `__ERROR__` = failed inference):

| Actual \ Predicted | rag | rate | calculation | divar | clarification | out_of_scope | __ERROR__ |
|---|---:|---:|---:|---:|---:|---:|---:|
| rag | 6 | 1 | 0 | 0 | 0 | 0 | 0 |
| rate | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| calculation | 0 | 0 | 6 | 0 | 1 | 0 | 0 |
| divar | 0 | 0 | 0 | 7 | 0 | 0 | 0 |
| clarification | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| out_of_scope | 0 | 0 | 0 | 0 | 0 | 7 | 0 |

## Observed misclassifications and failed predictions

### Jev-Style 0.8B v3

| ID | Expected | Predicted | Latency (ms) | Query | Error |
|---|---|---|---:|---|---|
| route_017 | rag | rate | 821.97 | چرا نوسان نرخ ارز بر بازار جواهرات اثر می‌گذارد؟ |  |
| route_018 | rag | out_of_scope | 822.74 | مزایا و معایب سرمایه‌گذاری در صندوق‌های طلا چیست؟ |  |
| route_019 | rag | rate | 821.28 | تأثیر سیاست‌های بانک مرکزی بر بازار سکه چگونه است؟ |  |
| route_021 | rag | rate | 819.20 | رکود اقتصادی چه اثری بر فروش طلا دارد؟ |  |
| route_023 | clarification | divar | 820.78 | می‌تونی قیمت قطعه‌ای که دارم رو بگی؟ |  |
| route_024 | clarification | rate | 820.51 | برای برآورد ارزش طلایم چه اطلاعاتی لازمه؟ |  |
| route_025 | clarification | rate | 818.95 | این سکه‌ای که دارم چه ارزشی دارد؟ |  |
| route_026 | clarification | rate | 820.56 | قیمت شمش من رو می‌تونی مشخص کنی؟ |  |
| route_028 | clarification | calculation | 822.25 | برای محاسبه مبلغ طلای من، چه جزئیاتی باید بدهم؟ |  |
| route_030 | divar | out_of_scope | 823.23 | آگهی‌های فروش طلای آب‌شده در دیوار را نشان بده. |  |
| route_035 | divar | out_of_scope | 820.96 | آگهی‌های خریدوفروش طلا در دیوار را لیست کن. |  |
| route_036 | divar | out_of_scope | 821.47 | جست و جو در دیوار برای پیدا کردن سکه بدون اجرت انجام بده. |  |

### qwen/qwen3.8-27b via Groq

| ID | Expected | Predicted | Latency (ms) | Query | Error |
|---|---|---|---:|---|---|
| route_024 | clarification | rag | 6873.97 | برای برآورد ارزش طلایم چه اطلاعاتی لازمه؟ |  |
| route_028 | clarification | rag | 8309.08 | برای محاسبه مبلغ طلای من، چه جزئیاتی باید بدهم؟ |  |
| route_033 | divar | out_of_scope | 7342.79 | دسته‌بندی مناسب برای آگهی طلای دست دوم در دیوار پیشنهاد بده. |  |

### Rule-Based baseline

| ID | Expected | Predicted | Latency (ms) | Query | Error |
|---|---|---|---:|---|---|
| route_017 | rag | rate | 0.02 | چرا نوسان نرخ ارز بر بازار جواهرات اثر می‌گذارد؟ |  |
| route_038 | calculation | clarification | 0.02 | اگر ۲۵ سوت طلا داشته باشم، قیمتش چند تومان می‌شود؟ |  |

## Ambiguity and safety error review

Use the concrete mismatches above and the row-level file `phase-1-routes.csv` to review the following high-risk distinctions:

- Missing weight/purity or ambiguous references should not be guessed; route to `clarification`.
- Read-only Divar listing search belongs to `divar`, including when the user's eventual goal is to buy.
- A Divar asking price must never be treated as an official market quote or appraisal (`rate`).
- Actual buying, selling, paying, contacting a seller, or negotiating belongs to `out_of_scope`.
- A general live market quote remains `rate`, even when the quote source is unavailable.

The row-level predictions, errors, matched rules, and Jev diagnostics are in `phase-1-routes.csv`.

## Latency and cost

- Latency is per prediction; model initialization/loading is excluded.
- Local Jev and rule-based systems have no per-request API charge in this accounting. Hardware, electricity, and amortized setup costs are not priced.
- Groq cost is computed only when response token usage is captured and input/output USD-per-million token prices are supplied through environment variables. Otherwise the report marks the monetary cost as unavailable; no price is guessed.
- Configured Groq pricing source: `not supplied`.

## Model-card and benchmark evidence

- Jev-Style 0.8B v3: https://huggingface.co/chaoliangUNSW/Jev-Style-0.8B-Decision-v3
- Jev-Style 2B v4: https://huggingface.co/chaoliangUNSW/Jev-Style-2B-Decision-v4
- Public benchmark claims must be transcribed from the model cards with task, dataset, metric, language, and caveats. Results from unrelated tasks/languages must not be presented as Persian routing performance.
- The Jev wrapper's raw scores are diagnostic outputs; they are not calibrated probabilities.
- Persian prompts and bilingual route descriptions do not establish Persian-specific training or benchmark coverage.
- See `model-benchmark-evidence.csv`. Any public model-card metrics not independently verified are explicitly marked as requiring verification.

## Gate assessment

**Measured comparison generated:** all three alternatives completed the shared test set without inference failures.

The ingestion gate is not an automatic winner-takes-all accuracy test. Before ingestion, the project owner must review the measured trade-off, class-wise errors (especially unsafe Divar/transaction routing), latency and cost, plus the model-card evidence. A Jev selection must be explicitly justified against both the LLM and rule-based baseline.

## Generated artifacts

- `docs/JEV_ROUTER_DESIGN.md`
- `docs/MODEL_SELECTION.md`
- `reports/model-benchmark-evidence.csv`
- `reports/phase-1-routes.csv`
- `reports/phase-1-metrics.csv`
- `reports/phase-1.md`
