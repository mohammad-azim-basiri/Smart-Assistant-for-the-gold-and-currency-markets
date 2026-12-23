# Chunking Comparison Report

## Overall Chunking Comparison

آمار زیر شامل تمام اسناد Markdown و اطلاعیه‌ها در هر سه روش است.

| شاخص | Fixed-size | Structure-aware | Semantic BGE-M3 |
|---|---:|---:|---:|
| تعداد کل Chunkها | 332 | 536 | 460 |
| تعداد کل اسناد | 29 | 29 | 29 |
| حداقل اندازه | 189 | 100 | 117 |
| حداکثر اندازه | 1093 | 1029 | 1357 |
| میانگین اندازه | 954.91 | 611.57 | 696.51 |
| میانه اندازه | 990.0 | 642.5 | 670.5 |
| صدک ۹۰ | 1038 | 927 | 1183 |
| صدک ۹۵ | 1055 | 952 | 1242 |
| Chunk کمتر از ۱۰۰ کاراکتر | 0 | 0 | 0 |
| Chunk کمتر از ۲۰۰ کاراکتر | 2 | 32 | 21 |
| Chunk خالی | 0 | 0 | 0 |
| دارای section_path | 325 | 521 | 448 |
| فاقد section_path | 7 | 15 | 12 |
| شناسه تکراری | 0 | 0 | 0 |

## Semantic Chunking Configuration

- Model: `BAAI/bge-m3`
- Breakpoint percentile: `80`
- Minimum chunk size: `200` characters
- Target chunk size: `800` characters
- Maximum chunk size: `1200` characters
- Tables are kept as separate chunks.
- Semantic chunking is applied to Markdown documents.
- Announcements use the same announcement chunking policy in all three outputs.

## Announcement Statistics

| شاخص | مقدار |
|---|---:|
| تعداد اطلاعیه‌ها | 10 |
| تعداد کل Chunkهای اطلاعیه | 18 |
| میانگین اندازه Chunk | 600.67 |
| حداقل اندازه Chunk | 34 |
| حداکثر اندازه Chunk | 1000 |
| Chunk بیشتر از 1000 کاراکتر | 0 |
| اطلاعیه تک‌Chunkی | 6 |
| اطلاعیه چندChunkی | 4 |

## Chunking Policies

- Markdown: Fixed-size, Structure-aware, and Semantic BGE-M3 comparison.
- Fixed-size: Character-based chunks with overlap.
- Structure-aware: Markdown section and table-aware chunks.
- Semantic BGE-M3: Sentence embeddings and semantic-distance breakpoints.
- Announcements: One complete chunk when length is up to 1000 characters.
- Long announcements: Split at paragraph boundaries, with a maximum chunk size of 1000 characters.
- Oversized paragraphs are split when necessary.