<div dir="rtl">

# BASELINE RAG

**پروژه:** Zarvan AI — دستیار فارسی بازار طلا و ارز  
**نسخه سند:** 1.0  
**تاریخ مبنای وضعیت:** ۲۱ دسامبر ۲۰۲۶  
**وضعیت:** مستند هم‌راستا با کد و گزارش‌های موجود در Snapshot پروژه  
**دامنه:** زنجیره Ingestion/Chunking فاز دوم، Indexing، Embedding، Qdrant، Retrieval، Generator و اتصال فعلی آن‌ها در `Assistant`

---

## ۱. هدف و تعریف Baseline

هدف این نسخه، ساخت یک مسیر پایه و قابل بازبینی برای پاسخ‌گویی دانشی فارسی بر اساس اسناد پروژه است. برای هر پاسخ دانشی باید بتوان مشخص کرد چه Chunkهایی بازیابی شده‌اند، هر Chunk متعلق به کدام سند است و مدل از کدام شناسه‌های Citation استفاده کرده است.

این Baseline عمداً ساده نگه داشته شده است تا در آزمایش‌های بعدی بتوان اثر هر تغییر را جداگانه سنجید؛ برای مثال تغییر Chunker، مدل Embedding، تعداد نتایج بازیابی، روش رتبه‌بندی یا System Prompt.

**Baseline جاری در کد Snapshot** با یک Dense Retriever روی Qdrant و یک Generator متصل به OpenRouter پیاده‌سازی شده است. برخلاف بعضی طرح‌های قدیمی‌تر، در مسیر فعلی کد نه Reranker مستقلی اجرا می‌شود، نه Tool Calling مبتنی بر `tool_choice="auto"` در Generator وجود دارد و نه برای هر Chunker یک Collection مجزا ساخته می‌شود. جزئیات واقعی در بخش‌های بعد آمده‌اند.

### ۱.۱. تفکیک سطح شواهد

در این سند سه نوع گزاره از هم جدا شده‌اند:

- **پیاده‌سازی‌شده:** مستقیماً در کد Snapshot وجود دارد.
- **دارای نتیجه ثبت‌شده:** در گزارش یا Trace پروژه نتیجه اجرای آن ثبت شده است.
- **طراحی‌شده یا برنامه‌ریزی‌شده:** در اسناد معماری آمده، اما اتصال یا نتیجه اجرایی آن در مسیر فعلی `Assistant` وجود ندارد.

وجود یک فایل کد به‌تنهایی به معنی اعتبارسنجی عملیاتی آن نیست؛ همچنین یک اجرای موفق آزمایشی، پایداری عمومی سیستم را اثبات نمی‌کند.

---

## ۲. نمای کلی معماری پیاده‌سازی‌شده

```mermaid
flowchart TD
    A["اسناد پاک‌سازی‌شده فاز دوم"] --> B["سه فایل Chunk JSONL"]
    B --> C["Indexing"]
    C --> D["SentenceTransformer: BAAI/bge-m3"]
    D --> E[("Qdrant local: gold_market_chunks")]
    U["پرسش کاربر"] --> R["Router"]
    R -->|rag| Q["ساخت Query Embedding"]
    Q --> E
    E --> F["Top-K با فیلتر chunker_name"]
    F --> G["ساخت Context و Source Map"]
    G --> H["Generator / OpenRouter"]
    H --> I["پاسخ + Citationهای استخراج‌شده"]
    R -->|clarification| J["پاسخ ثابت شفاف‌سازی"]
    R -->|out_of_scope| K["پاسخ ثابت خارج از حوزه"]
    R -->|rate / calculation / divar| L["پیام عدم اتصال Handler"]
```

اجزای اصلی در کد:

| جزء | محل پیاده‌سازی | مسئولیت |
|---|---|---|
| Embedding | `src/rag/embedding.py` | تبدیل متن و Query به بردار با `BAAI/bge-m3` |
| Vector Store | `src/rag/vector_store.py` | ایجاد و نگهداری Collection محلی Qdrant |
| Indexer | `src/rag/indexer.py` | خواندن سه JSONL، ساخت Point و Upsert |
| Retriever | `src/rag/retriever.py` | بازیابی Dense با فیلتر نوع Chunker |
| Generator | `src/rag/generator.py` | ساخت Context، فراخوانی مدل و استخراج Citation Labelها |
| Assistant | `src/assistant.py` | اتصال Router، Retriever و Generator برای مسیرهای موجود |
| Routerها | `src/routing/` | انتخاب یکی از شش مسیر درخواست |
| استخراج نرخ | `src/tools/rate_extractor.py` | استخراج مستقل داده بازار از صفحات TGJU؛ هنوز به مسیر `Assistant` متصل نیست |

---

## ۳. ورودی RAG: اسناد و خروجی‌های Chunking

### ۳.۱. خروجی‌های فاز دوم

Pipeline فاز دوم در `src/ingestion/phase2_ingestion.py` سه فایل اصلی تولید می‌کند:

| فایل | روش ثبت‌شده در Indexer | نام `chunker_name` در Payload |
|---|---|---|
| `data/processed/chunks_fixed.jsonl` | Fixed-size | `fixed_size` |
| `data/processed/chunks_semantic.jsonl` | Semantic BGE-M3 | `semantic_bge_m3` |
| `data/processed/chunks_structure.jsonl` | Structure-aware | `structure_aware` |

فایل `data/processed/documents_cleaned.jsonl` نیز به‌عنوان خروجی اسناد پاک‌سازی‌شده در Pipeline تعریف شده است؛ Indexer فعلی مستقیماً سه فایل Chunk را می‌خواند.

### ۳.۲. نتایج ثبت‌شده Chunking

گزارش `reports/phase-2.md` اجرای Pipeline را روی ۳۹ سند ثبت می‌کند: ۲۹ سند Markdown و ۱۰ اطلاعیه. آمار گزارش‌شده برای اسناد Markdown:

| شاخص | Fixed-size | Structure-aware | Semantic BGE-M3 |
|---|---:|---:|---:|
| تعداد Chunk | ۳۳۲ | ۵۳۶ | ۴۶۰ |
| میانگین اندازه، کاراکتر | ۹۵۴٫۹۱ | ۶۱۱٫۵۷ | ۶۹۶٫۵۱ |
| میانه اندازه، کاراکتر | ۹۹۰ | ۶۴۲٫۵ | ۶۷۰٫۵ |
| حداقل اندازه، کاراکتر | ۱۸۹ | ۱۰۰ | ۱۱۷ |
| حداکثر اندازه، کاراکتر | ۱۰۹۳ | ۱۰۲۹ | ۱۳۵۷ |
| دارای Section Path | ۳۲۵ | ۵۲۱ | ۴۴۸ |

برای اطلاعیه‌ها ۱۸ Chunk ثبت شده است که در هر سه خروجی وجود دارند. بر اساس گزارش، ۶ اطلاعیه تک‌Chunk و ۴ اطلاعیه چندChunk بوده‌اند.

| روش | Markdown | اطلاعیه | مجموع گزارش‌شده |
|---|---:|---:|---:|
| Fixed-size | ۳۳۲ | ۱۸ | ۳۵۰ |
| Structure-aware | ۵۳۶ | ۱۸ | ۵۵۴ |
| Semantic BGE-M3 | ۴۶۰ | ۱۸ | ۴۷۸ |

گزارش فاز دوم هیچ Chunk خالی و هیچ شناسه تکراری را در آمار بررسی‌شده ثبت نکرده است. این آمار، ارزیابی اندازه و ساختار خروجی است؛ به‌تنهایی ثابت نمی‌کند که هر مرزبندی از نظر معنایی بهترین است یا همه جدول‌ها و ارتباطات بین بخش‌ها بدون افت حفظ شده‌اند.

### ۳.۳. ویژگی روش‌ها

- **Fixed-size:** قطعه‌بندی مبتنی بر تعداد کاراکتر با هم‌پوشانی. مقدار اصلی `FIXED_CHUNK_SIZE` در Pipeline برابر ۱۰۰۰ کاراکتر است.
- **Structure-aware:** قطعه‌بندی با توجه به ساختار Markdown، بخش‌ها و جدول‌ها. اندازه هدف پیکربندی‌شده در کد ۸۰۰ کاراکتر است؛ ساختار سند می‌تواند باعث Chunkهای کوچک‌تر یا بزرگ‌تر شود.
- **Semantic BGE-M3:** قطعه‌بندی مبتنی بر جمله و فاصله معنایی با استفاده از Embeddingهای BGE-M3. تنظیمات ثبت‌شده شامل حداقل ۲۰۰، هدف ۸۰۰ و حداکثر ۱۲۰۰ کاراکتر است؛ این مقادیر در گزارش خروجی، سقف سخت تضمین‌شده نیستند و حداکثر ۱۳۵۷ کاراکتر نیز مشاهده شده است.
- **Announcements:** اطلاعیه‌ها از سیاست اختصاصی مشترک در هر سه خروجی استفاده می‌کنند؛ متن تا ۱۰۰۰ کاراکتر یک Chunk و متن طولانی‌تر در مرز پاراگراف‌ها تقسیم می‌شود.

### ۳.۴. قرارداد Metadata

قرارداد مرجع در `docs/CHUNK_METADATA_SCHEMA.json` ثبت شده است. فیلدهای اصلی شامل موارد زیرند:

- شناسه‌ها: `chunk_id`، `document_id` و `source_id`
- منشأ: `source_uri`، `source_title`، `source_type`، `publisher` و `permission_status`
- زمان: `retrieved_at` و `published_at`
- ساختار: `section_path`، `chunk_index` و اطلاعات `chunker.name/version`
- اندازه: `chunk_size_chars` و `overlap_chars`
- محتوا: `content`

برای اطلاعیه‌ها فیلدهای تکمیلی مانند `parent_document_id`، `part_index` و `total_parts` تعریف شده‌اند. فیلدهای مرتبط با OCR و جدول نیز در Schema پیش‌بینی شده‌اند، اما وجود آن‌ها در Schema به معنی حضورشان در تمام رکوردها نیست.

---

## ۴. Embedding

### ۴.۱. مدل و کتابخانه

کلاس `EmbeddingModel` در `src/rag/embedding.py` از کتابخانه `sentence-transformers` استفاده می‌کند و مدل زیر را بارگذاری می‌کند:

- **Model ID:** `BAAI/bge-m3`
- **Dimension:** ۱۰۲۴
- **Normalization:** فعال (`normalize_embeddings=True`)
- **Output:** آرایه NumPy
- **Progress Bar:** غیرفعال

مدل در سمت پروژه بارگذاری و اجرا می‌شود؛ فراخوانی Embedding به سرویس OpenRouter ارسال نمی‌شود. انتخاب Device در کد صریحاً تعیین نشده و به رفتار پیش‌فرض `SentenceTransformer` و محیط اجرا وابسته است. گزارش فاز دوم اجرای Semantic Chunking را روی `cuda:0` ثبت کرده است؛ این گزارش تضمین نمی‌کند که اجرای بعدی روی هر ماشین نیز GPU در اختیار داشته باشد.

### ۴.۲. یکسان بودن مدل در Indexing و Query

همان کلاس `EmbeddingModel` هم در Indexer و هم در Retriever استفاده می‌شود. بنابراین بردارهای سند و Query از یک مدل ساخته می‌شوند. در Indexing، متن‌ها با Batch Size برابر ۳۲ به `encode` داده می‌شوند؛ مقدار پیش‌فرض متد `encode` در خود کلاس ۱۶ است، مگر آنکه فراخواننده مقدار دیگری تعیین کند.

---

## ۵. Indexing و ذخیره‌سازی در Qdrant

### ۵.۱. تنظیمات Vector Store

تنظیمات در `src/rag/vector_store.py` تعریف شده‌اند:

| تنظیم | مقدار جاری |
|---|---|
| Client | `QdrantClient` محلی |
| مسیر ذخیره‌سازی | `data/processed/qdrant_db` |
| نام Collection | `gold_market_chunks` |
| اندازه بردار | ۱۰۲۴ |
| Distance | Cosine |
| محل Vector DB | فایل‌محور و پایدار روی دیسک محلی |

در نسخه فعلی یک Collection مشترک برای هر سه روش Chunking استفاده می‌شود. تفاوت روش هر Chunk در Payload با فیلد `chunker_name` ذخیره می‌شود و Retriever هنگام جست‌وجو بر اساس همین فیلد فیلتر می‌کند. بنابراین روش‌ها در Collection جدا ذخیره نشده‌اند، ولی هنگام Retrieval می‌توان آن‌ها را جداگانه هدف گرفت.

### ۵.۲. نحوه Indexing

Indexer در `src/rag/indexer.py` سه فایل JSONL را به ترتیب در فهرست `CHUNK_FILES` می‌خواند. هر رکورد باید دست‌کم `content` غیرخالی و `chunk_id` داشته باشد. مقدار `chunker_name` از نام فایل تعیین می‌شود؛ بنابراین نام فایل‌ها بخشی از قرارداد اجرای فعلی است.

شناسه Point از ترکیب زیر ساخته می‌شود:

`chunker_name : document_id : chunk_id`

سپس این کلید با UUID5 به شناسه ثابت تبدیل می‌شود. Point شامل بردار و Payload کامل رکورد به‌علاوه `chunker_name` است و با عملیات `upsert` در Batchهای ۳۲تایی ذخیره می‌شود. استفاده از شناسه قطعی و Upsert باعث می‌شود Indexing مجدد همان Chunk با همان شناسه، Point تکراری جدید ایجاد نکند؛ البته این تضمین به ثابت ماندن کلیدهای سازنده شناسه وابسته است.

### ۵.۳. جداسازی روش‌های Chunking در آزمایش

برای مقایسه روش‌ها، هر بار باید مقدار `chunker_name` درست به Retriever داده شود. به این ترتیب می‌توان یک Collection واحد را برای روش‌های `fixed_size`، `semantic_bge_m3` و `structure_aware` به‌صورت مجزا Query کرد.

این طراحی به معنای انجام خودکار مقایسه نیست. کد فعلی فقط امکان انتخاب روش و بازیابی از آن را فراهم می‌کند؛ مقایسه منصفانه مستلزم اجرای همان Queryها با تنظیمات یکسان و داشتن برچسب‌های Gold در سطح `document_id` یا `source_id` است.

---

## ۶. Retrieval

کلاس `Retriever` در `src/rag/retriever.py` مراحل زیر را انجام می‌دهد:

1. ورودی خالی را رد می‌کند.
2. Query را با `EmbeddingModel` به بردار نرمال‌شده تبدیل می‌کند.
3. در Collection `gold_market_chunks` درخواست `query_points` اجرا می‌کند.
4. با شرط `chunker_name` فقط Chunkهای روش منتخب را در جست‌وجو نگه می‌دارد.
5. حداکثر `top_k` نتیجه را همراه Payload و بدون Vector برمی‌گرداند.

مقدار پیش‌فرض `top_k` در Retriever برابر ۵ است. `Assistant` و اسکریپت ارزیابی Prompt نیز در Snapshot با `top_k=5` و `chunker_name="semantic_bge_m3"` تنظیم شده‌اند.

### ۶.۱. اجزای موجود و غایب در Retrieval فعلی

| قابلیت | وضعیت در مسیر فعلی |
|---|---|
| Dense Vector Search | پیاده‌سازی شده |
| فیلتر بر اساس نوع Chunker | پیاده‌سازی شده |
| دریافت Payload و Score از Qdrant | پیاده‌سازی شده |
| Top-K قابل تنظیم | پیاده‌سازی شده |
| Reranking پس از بازیابی | در کد فعلی وجود ندارد |
| Hybrid Search یا ترکیب Dense و Sparse | در کد فعلی وجود ندارد |
| Query Rewriting / Multi-Query | در کد فعلی وجود ندارد |
| Score Threshold | در کد فعلی اعمال نمی‌شود |
| فیلتر زمانی یا فیلتر Metadata پیشرفته | در Retriever فعلی پیاده‌سازی نشده است |

بنابراین نباید نسخه جاری را دارای مسیر Top-20 سپس Rerank تا Top-5 معرفی کرد. آن توصیف در بعضی مستندات قبلی آمده بود، اما با `Retriever` و `VectorStore` موجود در Snapshot منطبق نیست.

---

## ۷. Generation

### ۷.۱. مدل و سرویس

کلاس `Generator` در `src/rag/generator.py` از SDK سازگار با OpenAI استفاده می‌کند و Endpoint زیر را برای OpenRouter تنظیم می‌کند:

`https://openrouter.ai/api/v1`

تنظیمات خوانده‌شده از Environment:

- `OPENROUTER_API_KEY`
- `OPENROUTER_MODEL`

پارامترهای ثبت‌شده در فراخوانی Chat Completion:

| پارامتر | مقدار |
|---|---|
| Temperature | `0.1` |
| حداکثر توکن خروجی | `2500` |
| Timeout | `90` ثانیه |
| Max Retries | `2` |

Embedding محلی است، اما Generation از مدل انتخاب‌شده در OpenRouter استفاده می‌کند؛ بنابراین این Baseline از نظر تولید پاسخ، کاملاً Local نیست.

### ۷.۲. بارگذاری System Prompt

متن Prompt از فایل `docs/prompts/system-v1.md` خوانده می‌شود. Loader بخش متنی مشخص‌شده با عنوان `## متن System Prompt` و حصار `text` را با Regex استخراج می‌کند. بنابراین متن اجرایی Prompt باید در همان بخش نگهداری شود؛ صرف تغییر توضیحات خارج از بلوک متن لزوماً Prompt ارسالی به مدل را تغییر نمی‌دهد.

مقدار `SYSTEM_PROMPT` هنگام بارگذاری ماژول `generator.py` ساخته می‌شود. در نتیجه تغییر فایل Prompt در حین اجرای یک Process موجود، به‌خودی‌خود مقدار بارگذاری‌شده در حافظه را تازه نمی‌کند؛ اجرای مجدد Process یا بارگذاری دوباره ماژول لازم است.

### ۷.۳. ساخت Context

متد `_build_context()` روی نتایج بازیابی‌شده حرکت می‌کند و برای همان درخواست، Labelهای ترتیبی می‌سازد:

- اولین Point: `[C1]`
- دومین Point: `[C2]`
- و به همین ترتیب

برای هر Label یک ورودی در `source_map` ثبت می‌شود که شامل این شناسه‌ها و اطلاعات است:

- `citation`
- `chunk_id`
- `source_id`
- `source_title`
- `section_path`

متن ارسالی به مدل، Label، عنوان سند، شناسه سند، شناسه Chunk، مسیر بخش و `content` همان رکورد را در خود دارد. Labelها شناسه دائمی اسناد نیستند؛ فقط در محدوده یک Context/درخواست معنا دارند و باید از Source Map همان درخواست تفسیر شوند.

### ۷.۴. رفتار هنگام نبود نتیجه بازیابی

اگر فهرست Pointهای بازیابی‌شده خالی باشد، Generator بدون فراخوانی مدل یک پاسخ ثابت برمی‌گرداند:

`اطلاعات کافی برای پاسخ‌گویی در اسناد بازیابی‌شده وجود ندارد.`

در این حالت فهرست `retrieved_sources`، `cited_sources` و `unknown_citations` خالی است.

توجه: خالی نبودن نتایج لزوماً به معنی مرتبط بودن آن‌ها نیست. Retriever در کد فعلی آستانه ارتباط یا Answerability مستقل ندارد؛ ممکن است چند Chunk نامرتبط برگرداند و Generator باید بر اساس محتوای واقعی Context تصمیم بگیرد که پاسخ دهد یا Abstain کند.

---

## ۸. قرارداد Citation و ردیابی منبع

Generator با Regex شناسه‌های مطابق الگوی `[Cعدد]` را از پاسخ استخراج می‌کند. سپس:

- Label موجود در Source Map به `cited_sources` اضافه می‌شود.
- Label استفاده‌شده در پاسخ که در Source Map همین درخواست وجود ندارد، در `unknown_citations` ثبت می‌شود.
- تمام منابع Context در `retrieved_sources` برگردانده می‌شوند؛ فارغ از اینکه مدل به آن‌ها ارجاع داده باشد یا نه.

این اعتبارسنجی **شکلی** است. وجود `[C1]` و تطبیق آن با Source Map ثابت نمی‌کند که Chunk شماره ۱ واقعاً ادعای مجاور را پشتیبانی می‌کند. بررسی معنایی رابطه ادعا و شاهد در کد Generation خودکار نشده است و در ارزیابی باید جداگانه انجام شود.

همچنین Generator در Source Map فعلی، `source_uri`، `publisher`، `published_at` و `retrieved_at` را وارد نمی‌کند؛ هرچند Schema فاز دوم این نوع Metadata را تعریف کرده است. بنابراین شناسه‌های منبعی که در خروجی فعلی `AssistantResponse` دیده می‌شوند، عمدتاً عنوان و شناسه سند/Chunk و مسیر بخش را شامل‌اند، نه یک Citation Link کامل.

---

## ۹. Orchestration در Assistant

کلاس `Assistant` در `src/assistant.py` یک Router، Retriever و Generator را از بیرون دریافت می‌کند؛ بنابراین خود کلاس به یک پیاده‌سازی Router خاص وابسته نیست.

تنظیمات پیش‌فرض آن:

- `top_k=5`
- `chunker_name="semantic_bge_m3"`

### ۹.۱. رفتار هر Route

| Route | رفتار `Assistant.process()` در Snapshot |
|---|---|
| `rag` | فراخوانی Retriever و سپس Generator |
| `clarification` | پاسخ ثابت برای درخواست توضیح بیشتر؛ بدون اجرای RAG |
| `out_of_scope` | پاسخ ثابت خارج از محدوده؛ بدون اجرای RAG |
| `rate` | بازگرداندن پیام «سرویس دریافت قیمت لحظه‌ای هنوز به دستیار متصل نشده است.» |
| `calculation` | بازگرداندن پیام «سرویس محاسبات هنوز به دستیار متصل نشده است.» |
| `divar` | بازگرداندن پیام «سرویس جست‌وجوی دیوار هنوز به دستیار متصل نشده است.» |

پس Routeهای `rate`، `calculation` و `divar` در طبقه‌بندی تعریف شده‌اند، ولی Handler اجرایی آن‌ها در این Orchestrator متصل نیست. وجود فایل Rate Extractor مستقل، این اتصال را ایجاد نمی‌کند.

### ۹.۲. خروجی Assistant

`AssistantResponse` شامل این فیلدهاست:

- `answer`
- `route`
- `latency_ms`
- `retrieved_sources`
- `cited_sources`
- `unknown_citations`

در مسیر فعلی `latency_ms` که به Response منتقل می‌شود، زمان اعلام‌شده Router است؛ نه مجموع زمان Router، Retrieval و Generation. همچنین `Assistant` یک Trace کامل و مستقل از هر درخواست در فایل JSONL ثبت نمی‌کند.

---

## ۱۰. Routerهای موجود و نتیجه مقایسه

شش Route در `src/routing/routes.py` تعریف شده‌اند:

`rag`, `rate`, `calculation`, `divar`, `clarification`, `out_of_scope`

سه رویکرد Router در Snapshot وجود دارند:

1. **Jev Router:** Adapter برای مدل‌های Jev-Style 0.8B v3 و 2B v4؛ خروجی شامل Route و اطلاعات تشخیصی است. امتیازهای خام آن نباید بدون کالیبراسیون احتمال معتبر تلقی شوند.
2. **LLM Router:** مدل پیش‌فرض `qwen/qwen3.8-27b` از طریق Groq؛ پاسخ مدل به‌صورت JSON شامل دقیقاً یک کلید `route` Parse و اعتبارسنجی می‌شود.
3. **Rule-Based Router:** قوانین ترتیبی و قابل تفسیر با نرمال‌سازی حروف فارسی؛ ترتیب تشخیص ممنوعیت عملیات، جست‌وجوی دیوار، ابهام، محاسبه، نرخ، پرسش دانشی و در نهایت حالت محافظه‌کارانه است.

## ۱۰. استخراج نرخ و مرز آن با RAG

فایل `src/tools/rate_extractor.py` یک مسیر جداگانه برای دریافت HTML صفحات طلا و ارز TGJU، استخراج داده از جدول‌ها و ذخیره CSVها دارد. در کد فعلی نام خروجی‌های موردنظر `gold_prices.csv` و `market_data.csv` است.

این داده‌ها نباید با اسناد توضیحی RAG مخلوط شوند؛ چون معنای عدد به دارایی، واحد، نوع قیمت و زمان دریافت وابسته است. این جداسازی در سطح طراحی و اسکریپت مستقل دیده می‌شود، اما `Assistant.process()` هنوز Route مربوط به `rate` را به این Extractor متصل نکرده است.

همین مرزبندی درباره محاسبات نیز برقرار است: Generator دانشی نباید نقش سرویس محاسبه قطعی را جعل کند. مسیر `calculation` در Router تعریف شده، اما Handler آن در Assistant فعلی پیام عدم اتصال برمی‌گرداند.

---

## ۱۱. شواهد ارزیابی Baseline

### ۱۱.۱. فاز صفر: نمونه اولیه Vector KB

`docs/PHASE0_VECTOR_KB.md` یک PoC قدیمی‌تر را ثبت می‌کند: یک مقاله ESTJT، پنج Chunk، مدل BGE-M3 و چهار Query فارسی. در آن آزمایش، Collection موقت با نام `zarvan_knowledge` استفاده شده بود. این PoC، امکان‌پذیری اولیه Embedding و Retrieval را نشان می‌دهد؛ اما با Collection پایدار Baseline فعلی (`gold_market_chunks`) یکی نیست و نباید نتیجه آن به‌عنوان Benchmark کامل Retriever فعلی گزارش شود.

### ۱۱.۲. فاز دو: آمار Chunking

آمار تعداد و اندازه Chunkها در بخش ۳.۲ از `reports/phase-2.md` آمده است. این گزارش ارزیابی آماری ساختار Chunkهاست، نه رتبه‌بندی کیفیت Retrieval سه روش.

### ۱۱.۳. فاز سه: اجرای Prompt با Retrieval واقعی

اسکریپت `tests/run_prompt_tests.py` ماتریس `docs/prompts/phase-3-prompt-matrix.csv` را می‌خواند، برای هر Query از Qdrant نتایج واقعی می‌گیرد و سپس Generator را اجرا می‌کند. تنظیمات ثبت‌شده:

- Prompt: `system-v1`
- Chunker: `semantic_bge_m3`
- `top_k=5`
- مدل: `nvidia/nemotron-3.5-super-vl:free`
- تعداد سناریو: ۲۰
- تعداد Chunk بازیابی‌شده برای هر سناریو: ۵

گزارش `docs/prompts/report_system_prompt_v1_evaluation.md`، ۲۰ اجرای فنی موفق را ثبت می‌کند؛ اما نتیجه رفتاری را این‌گونه تفکیک می‌کند:

| وضعیت ارزیابی کیفی | تعداد |
|---|---:|
| قبول | ۷ |
| قبول نسبی | ۴ |
| ضعف رفتاری مشخص | ۲ |
| غیرقابل ارزیابی برای هدف اصلی تست | ۷ |

دو ضعف صریح ثبت‌شده عبارت‌اند از: پاسخ ندادن به ابهام در P06 با یک سؤال روشن‌کننده، و ناقص ماندن متن پاسخ در P10. در P20 نیز Generator مستقیماً محاسبه ۵ × ۰٫۷۵ را انجام داده است؛ گزارش صحت عددی را ثبت می‌کند، اما چون Router/Assistant در این تست اجرا نشده‌اند، مسیریابی به سرویس محاسباتی ارزیابی نشده است. تست‌های تعارض منابع و Prompt Injection نیز در بعضی موارد به دلیل عدم حضور شواهد موردنیاز در Context واقعی، هدف طراحی‌شده را نسنجیده‌اند. گزارش به‌درستی یک درصد قبولی کلی برای Prompt ارائه نمی‌کند.

این Run، مقایسه سه Chunker یا ارزیابی End-to-End Router نیست؛ فقط Generator را پس از Retrieval واقعی با Chunker منتخب اجرا کرده است.

### ۱۱.۴. Traceهای اکتشافی جداگانه

در `results/prompt_evaluation/` دو Run جداگانه از یک مسیر ارزیابی دیگر ذخیره شده‌اند. فایل اول شامل دو Trace خطادار با `JSONDecodeError` و فایل دوم شامل ۹ Trace است که فقط یک مورد آن کامل شده و هشت مورد با خطای محدودیت نرخ `429` خاتمه یافته‌اند. این Runها با اجرای ۲۰ تست موفق ثبت‌شده در `docs/prompts/phase-3-traces.jsonl` یکی نیستند و نباید با هم تجمیع شوند.

---

## ۱۲. محدودیت‌ها و موارد خارج از پیاده‌سازی فعلی

| موضوع | وضعیت قابل مشاهده در Snapshot |
|---|---|
| Dense Retrieval روی Qdrant | موجود |
| سه روش Chunking و فیلتر مستقل آن‌ها | موجود |
| Reranking مستقل | متصل نیست |
| مقایسه Retrieval سه Chunker روی یک مجموعه Gold | گزارش نهایی/نتیجه مقایسه در Snapshot ثبت نشده است |
| اعتبارسنجی معنایی Citation | در کد انجام نمی‌شود؛ فقط تطبیق Label با Source Map وجود دارد |
| ثبت `finish_reason` در GenerationResult | فیلد در Dataclass تعریف شده، اما مقدار آن در خروجی فعلی پر نمی‌شود |
| ثبت Token Usage در GenerationResult | فیلد تعریف شده، اما مقدار Usage استخراج‌شده در خروجی قرار نمی‌گیرد |
| Trace کامل در Assistant | وجود ندارد |
| Empty/Irrelevant Context کنترل‌شده در تست Prompt | Run ثبت‌شده از Retrieval واقعی و پنج Chunk استفاده کرده است |
| اتصال Rate Handler به Assistant | انجام نشده |
| اتصال Calculation Handler | انجام نشده |
| اتصال Divar Handler | انجام نشده |
| Gmail MCP در مسیر Assistant | در این Orchestrator متصل نیست |
| FastAPI، Cache و Docker | در ساختار کد موجود در این Snapshot پیاده‌سازی نشده‌اند |

دو نکته اجرایی مرتبط با ارزیابی نیز باید حفظ شوند:

1. `tests/run_prompt_tests.py` با وجود توضیح کامنت درباره Append، فایل Trace را با حالت `w` باز می‌کند؛ بنابراین اجرای مجدد، فایل خروجی همان مسیر را از نو می‌نویسد.
2. Traceهای Prompt موجود `finish_reason` و Token Usage را ثبت نمی‌کنند. بنابراین از این Traceها نمی‌توان علت فنی قطع پاسخ P10 یا مصرف واقعی توکن هر درخواست را استخراج کرد.

---

## ۱۳. جمع‌بندی وضعیت Baseline

در Snapshot پروژه، یک مسیر قابل تشخیص برای RAG دانشی وجود دارد:

- سه خروجی Chunking فاز دوم تولید شده‌اند و برای هرکدام نام Chunker مشخص است.
- BGE-M3 از طریق `sentence-transformers` در سمت پروژه Embedding تولید می‌کند.
- یک Collection پایدار محلی Qdrant برای نگهداری بردارها استفاده می‌شود.
- Retriever با Dense Search و فیلتر `chunker_name` حداکثر پنج Chunk را برمی‌گرداند.
- Generator متن Prompt را از `system-v1.md` می‌خواند، Context را با Labelهای `[C#]` به مدل می‌دهد و Citation Labelها را از نظر وجود در Source Map بررسی می‌کند.
- Assistant این اجزا را برای مسیر `rag` به هم متصل می‌کند و برای `clarification` و `out_of_scope` پاسخ ثابت دارد.
- سه گزینه Router پیاده‌سازی شده‌اند و روی Benchmark ۴۲ نمونه‌ای مقایسه شده‌اند؛ Rule-Based در همان مجموعه بهترین نتیجه عددی را ثبت کرده، اما انتخاب نهایی Router را نباید صرفاً از روی این یک Benchmark قطعی دانست.

این نسخه، **Baseline Dense RAG با Generation ابری و Orchestration محلی ساده** است؛ نه یک سامانه Production یا یک RAG کامل شامل Hybrid Search، Reranking، Trace جامع و ابزارهای متصل. همین تعریف باید نقطه شروع آزمایش‌های فاز بعد باشد تا تغییر هر مؤلفه با نسخه پایه قابل مقایسه بماند.

---

## ۱۴. فایل‌های مرجع داخل پروژه

- `src/rag/embedding.py`
- `src/rag/vector_store.py`
- `src/rag/indexer.py`
- `src/rag/retriever.py`
- `src/rag/generator.py`
- `src/assistant.py`
- `docs/prompts/system-v1.md`
- `docs/prompts/phase-3-prompt-matrix.csv`
- `docs/prompts/phase-3-traces.jsonl`
- `docs/prompts/report_system_prompt_v1_evaluation.md`
