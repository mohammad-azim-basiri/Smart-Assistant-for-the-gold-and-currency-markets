# گزارش ارزیابی سه روش Chunking

- Benchmark split: `dev`
- تعداد سؤالات: 90
- Embedding: `BAAI/bge-m3`
- Retrieval: Dense / Cosine
- Top-K: 20
- Reranking: Disabled

## 1. Retrieval Performance

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Recall@20 | MRR@1 | MRR@3 | MRR@5 | MRR@10 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-size | 0.4639 | 0.6898 | 0.7685 | 0.8222 | 0.8667 | 0.6 | 0.6778 | 0.6906 | 0.6955 | 0.6963 |
| Structure-aware | 0.4744 | 0.7233 | 0.7907 | 0.8389 | 0.8778 | 0.6222 | 0.7074 | 0.7146 | 0.7199 | 0.7211 |
| Semantic BGE-M3 | 0.5059 | 0.6881 | 0.7722 | 0.8444 | 0.8889 | 0.6222 | 0.6889 | 0.7011 | 0.7094 | 0.7107 |

## 2. Corpus Overlap

| Method | Chunk Count | Overlap Characters | Overlap Ratio |
|---|---:|---:|---:|
| fixed | 332 | 29815 | 0.0940 |
| structure | 536 | 0 | 0.0000 |
| semantic | 460 | 0 | 0.0000 |

## 3. Retrieval Redundancy

| Method | Adjacent Retrieved Pairs | Overlap Characters | Redundancy Ratio |
|---|---:|---:|---:|
| fixed | 853 | 78866 | 0.0468 |
| structure | 760 | 0 | 0.0000 |
| semantic | 767 | 0 | 0.0000 |

## 4. Chunking Runtime

| Method | Runtime (seconds) | Generated Chunks |
|---|---:|---:|
| fixed | 0.006 | 332 |
| structure | 0.005 | 536 |
| semantic | 52.665 | 460 |

## 5. Selection

**Recommended candidate: `structure`**

Selection priority:
1. Recall@5
2. MRR@10
3. Lower retrieval redundancy
4. Lower chunking runtime

The result is a development-set recommendation. Qualitative chunk review and the previous statistical analysis must also be considered before final adoption.
