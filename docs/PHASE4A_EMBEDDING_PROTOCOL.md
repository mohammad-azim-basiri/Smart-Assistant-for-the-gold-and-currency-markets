# Phase 4A — Embedding Model Comparison Protocol (Semantic-only)

## Objective

Compare the existing `BAAI/bge-m3` retrieval baseline with one lightweight,
locally executable multilingual embedding model on the same Persian retrieval
benchmark, using **only the Semantic BGE-M3 chunk corpus**. This isolates the
embedding-model variable while keeping the chunking strategy fixed.

## Candidate selection

| Role | Model | Parameters / dimension | Rationale |
|---|---|---:|---|
| Existing baseline | `BAAI/bge-m3` | 1024 dimensions | Already embedded and indexed in `gold_market_chunks`; reuse its existing semantic vectors. |
| New candidate | `intfloat/multilingual-e5-small` | 118M parameters / 384 dimensions | Compact multilingual encoder suitable for local CPU/GPU execution. |

Public references for screening:
- [multilingual-e5-small model card](https://huggingface.co/intfloat/multilingual-e5-small)
- [Multilingual E5 paper](https://arxiv.org/abs/2402.05672)
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

Multilingual coverage does not prove strong Persian domain retrieval. Public
benchmark scores must be recorded with the exact task, dataset, and version
before being quoted. The project-specific benchmark is the decision evidence.

## Controlled variables

- Only `data/processed/chunks_semantic.jsonl` is used (expected snapshot: 478 chunks).
- Both models are evaluated against the same semantic chunk IDs and relevance labels.
- Same Persian query text, question IDs, split, and Top-K (20 by default).
- Same Qdrant payload filter: `chunker_name=semantic_bge_m3`.
- Same cosine distance and metric definitions.
- No fixed-size or structure-aware chunks are re-embedded or evaluated in this experiment.
- No reranker, query rewriting, or generation.
- The original BGE collection is never modified or deleted.

## Model-specific handling

### BGE-M3 baseline

- Reuse the existing semantic vectors from `gold_market_chunks`.
- Generate only query embeddings using `src.rag.embedding.EmbeddingModel`.
- Before evaluation, scroll the semantic subset in Qdrant and validate that its
  `chunk_id` set exactly matches `chunks_semantic.jsonl`.
- The baseline collection also contains other chunking strategies; they are
  ignored by the semantic payload filter and are not part of this experiment.

### multilingual-e5-small

- Encode only semantic chunks into `gold_market_chunks_multilingual_e5_small`.
- Use the model's required prefixes: `passage: {chunk}` and `query: {query}`.
- Normalize embeddings and use cosine similarity.
- The E5 collection uses 384-dimensional vectors and contains only semantic chunks.
- The script refuses to overwrite an existing E5 collection unless
  `--rebuild-index` is explicitly supplied.

## Dataset and split

Input benchmark: `data/benchmark/benchmark_retrieval_v2.jsonl`.
Only answerable retrieval cases from the selected split are scored. The script
reads `relevant_chunk_ids.semantic` and validates every gold ID against
`chunks_semantic.jsonl`. Unanswerable cases are listed in run metadata and
excluded from Recall/MRR/nDCG because they have no positive chunk labels.

Use `dev` for initial model selection. Keep `test` untouched until the
candidate/configuration has been selected; then run the same script with
`--split test` for a final held-out comparison.

## Metrics

For each query/model pair:

- Recall@1, @3, @5, @10, @20.
- MRR@1, @3, @5, @10, @20.
- nDCG@1, @3, @5, @10, @20 (binary relevance).
- Query embedding latency, Qdrant retrieval latency, and their sum.
- Aggregate CSV reports macro means across queries plus mean, median, and P95 latency.
- Index-build time and E5 point count are stored in run metadata.

Local models have no per-request API fee; electricity and hardware depreciation
are not priced and must not be reported as zero total cost.

## Execution

From the project root:

```bash
python tests/phase4_embedding_benchmark.py --split dev
```

After selecting a candidate based only on development evidence:

```bash
python tests/phase4_embedding_benchmark.py --split test
```

To deliberately regenerate only the E5 semantic collection:

```bash
python tests/phase4_embedding_benchmark.py --split dev --rebuild-index
```

The script selects CUDA automatically when available and otherwise uses CPU.
Override with `--device cpu` or `--device cuda`.

## Outputs

Created under `results/phase4_embedding/`:

- `embedding_runs_<UTC timestamp>.jsonl`: per-query raw results, retrieved
  semantic chunk IDs, relevance labels, and latency.
- `embedding_metrics_<UTC timestamp>.csv`: aggregate metrics for the run.
- `embedding_metrics_latest.csv`: latest aggregate metrics.
- `run_metadata_<UTC timestamp>.json`: model, collection, split, semantic
  chunk count, indexing, device, and cost-accounting metadata.

## Interpretation limits

1. Conclusions apply to this corpus, benchmark, and semantic chunking strategy;
   they do not establish which model is best for every chunking strategy.
2. The benchmark gold labels must refer to exact chunk IDs from
   `chunks_semantic.jsonl`; the script validates them before running.
3. `dev` is for selection, not final generalization claims.
4. Latency depends on device, load, batch size, warm-up, and Qdrant cache state.
5. Retrieval metrics do not establish factual answer quality or generation faithfulness.
6. The uploaded project snapshot did not include `data/` (semantic chunk JSONL,
   retrieval benchmark, or Qdrant database). The script can be syntax-checked
   here but must be run locally against the user's project data.
