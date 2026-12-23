

# Zarvan AI — Model Selection Report

## 1. Purpose

This document defines the methodology for identifying, comparing, and selecting models for the different components of Zarvan AI.

Model selection must be based on reliable evidence, published benchmark results, and practical experiments conducted within this project. Popularity or general reputation alone is not sufficient for selecting a model.

## 2. General Selection Criteria

All candidate models will be evaluated using the following criteria:

- Persian language support and performance.
- Suitability for the gold and foreign-exchange domain.
- Performance on the specific task assigned to the model.
- Usage cost or local execution cost.
- Inference latency and throughput.
- Hardware and memory requirements.
- License terms and access restrictions.
- Integration feasibility within the project architecture.
- Known limitations and failure cases.

## 3. Model Roles Under Investigation

### 3.1. Embedding Model

**Purpose**

Convert user queries and document chunks into numerical vectors for semantic retrieval using Qdrant.

**Specific evaluation criteria**

- Persian retrieval quality.
- Performance on Persian gold and foreign-exchange queries.
- Embedding dimensionality.
- Embedding generation speed.
- Hardware requirements.
- Availability for local execution or API access.

**Current status**

`BAAI/bge-m3` has been successfully loaded and tested on the project's GPU.

A controlled embedding comparison (Phase 4A) was conducted using Semantic Chunking to isolate the effect of the embedding model. The evaluation used 90 answerable development queries and 478 semantic chunks.

The comparison showed that E5-small achieved better MRR@10 (0.8054 vs. 0.7872) and nDCG@10 (0.8071 vs. 0.7881), as well as lower total mean latency (19.143 ms vs. 41.143 ms). BGE-M3 achieved slightly higher Recall@10 (0.9278 vs. 0.9185).

Despite E5-small's advantages in ranking metrics and latency, `BAAI/bge-m3` is retained as the selected embedding model for the current implementation. This decision prioritizes continuity with the existing pipeline and Qdrant collection, which already uses 1024-dimensional BGE-M3 vectors, and avoids unnecessary migration and re-indexing.

This selection is an architectural and implementation decision, not a claim that BGE-M3 outperformed E5-small in the Phase 4A benchmark.

Detailed experimental results are documented in `reports/PHASE4A_EMBEDDING_COMPARISON_REPORT_FA.md`.

### 3.2. Reranker Model

**Purpose**

Reorder retrieved documents or chunks according to their relevance to the user's query.

**Specific evaluation criteria**

- Persian text ranking quality.
- Improvement in MRR and nDCG@K.
- Inference latency and cost.
- Compatibility with the selected embedding model and RAG architecture.
- Hardware requirements and deployment feasibility.

**Current status**

No final reranker has been selected. Candidate models and their benchmark evidence must be investigated.

### 3.3. Generation / Judge LLM

**Generation purpose**

Generate Persian responses grounded in retrieved evidence and validated tool outputs.

**Judge purpose**

Evaluate generated responses according to predefined project evaluation criteria.

**Specific evaluation criteria**

- Persian generation quality.
- Faithfulness to retrieved evidence.
- Hallucination resistance.
- Ability to abstain when evidence is insufficient.
- Structured output reliability.
- Tool-calling capability.
- Latency, cost, and access restrictions.

**Current status**

Candidate models must be identified and evaluated using the shared project benchmark. Generation and Judge roles may use different models if the evidence supports that decision.

### 3.4. Jev / Router

**Purpose**

Route user requests to the appropriate system component.

**Methods to be compared according to the project plan**

- Jev.
- LLM-based router.
- Rule-based baseline.

**Specific evaluation criteria**

- Route Accuracy.
- Per-class Precision, Recall, and F1.
- Handling of ambiguous requests.
- Inference latency and cost.
- Decision consistency.

**Current status**

The exact definition, implementation, and requirements of Jev must be verified against the original project specification before selecting or evaluating it. No assumptions about its architecture or capabilities will be made until then.

## 4. Evaluation Methodology

The model selection process follows these steps:

1. Identify candidate models for each role.
2. Collect reliable benchmark results and technical documentation.
3. Examine Persian language support, license terms, cost, and limitations.
4. Run practical experiments using the project's shared benchmark where applicable.
5. Record external evidence and internal experimental results in `reports/model-benchmark-evidence.csv`.
6. Compare candidates and document the selection decision and its rationale.

Public benchmark results are useful for initial screening, but they do not replace project-specific evaluation.

## 5. Evidence Recording Requirements

For each candidate model, record the following information:

- Model name and version.
- Model role in the project.
- Provider.
- Benchmark name and source.
- Publication date or access date.
- Language and task match.
- Reported metric and result.
- Evaluation setup.
- License or access mode.
- Latency, cost, and limitations.
- Internal project test ID.
- Internal project metric.
- Selection decision.
- Rationale for selecting or rejecting the candidate.

All evidence must be traceable to its original source. Missing or unverified information must not be presented as established fact.

## 6. Current Selection Status

| Model role | Current status |
|---|---|
| Embedding | BGE-M3 (selected for the current implementation). |
| Reranker | Not selected. |
| Generation LLM | qwen/qwen3.8-27b |
| Judge LLM | Not selected. |
| Jev / Router | Jev-Style-0.8B-Decision-v3 |

No final model selection has been made solely on the basis of public benchmark results.

## 7. Evidence File

External benchmark evidence and internal experimental results will be maintained in:

`reports/model-benchmark-evidence.csv`

## Final Router Selection — Phase 1

**Selected Router:** LLM-Based Router  
**Selected Model:** qwen/qwen3.8-27b via Groq

### Benchmark Evidence

| Router | Accuracy | Macro-F1 | Mean Latency |
|---|---:|---:|---:|
| Jev-Style 0.8B v3 | 71.43% | 68.70% | 806.51 ms |
| qwen/qwen3.8-27b via Groq | 92.86% | 92.75% | 5704.92 ms |
| Rule-Based baseline | 95.24% | 95.21% | 0.02 ms |

### Rationale

The Rule-Based baseline achieved the highest measured accuracy on the current benchmark. However, potential lexical and structural overlap between its manually defined rules and benchmark examples may have inflated its measured performance.

The LLM-Based Router achieved 92.86% accuracy and 92.75% Macro-F1, demonstrating strong performance across the six routing classes. Its semantic understanding and flexibility make it a more suitable primary routing approach for the expected diversity of natural-language user requests.

Jev-Style 0.8B was not selected because its measured classification performance was substantially lower.

### Decision

qwen/qwen3.8-27b via Groq is selected as the primary Router for the next development phase.

The Rule-Based Router will be retained as a baseline for comparison and potential future fallback use, not as the primary routing component.

This decision is based on the current 42-example benchmark and should be revisited if broader evaluation reveals materially different results.

### Known Trade-off

The selected LLM Router has significantly higher inference latency than the Rule-Based baseline. This trade-off is accepted in favor of semantic flexibility and expected generalization.

