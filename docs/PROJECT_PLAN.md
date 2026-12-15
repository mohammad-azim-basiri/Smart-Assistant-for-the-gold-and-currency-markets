# Zarvan AI — Project Plan

**Project:** Zarvan AI  
**Document:** Project Plan  
**Version:** 0.1  
**Status:** Draft  
**Last Updated:** 2026-12-14

---

## 1. Project Overview

Zarvan AI is a Persian-language intelligent assistant focused on the Iranian gold and foreign exchange markets.

The system aims to provide users with reliable, source-grounded answers by combining:

- Retrieval-Augmented Generation (RAG)
- Real-time and periodically collected market information
- Structured price extraction
- Intelligent query routing
- External tools through the Model Context Protocol (MCP)
- A REST API for application integration

The system will combine structured market data, unstructured documents, and external tools to answer different types of user queries.

The primary language of interaction is Persian.

## 2. Problem Statement

Information about gold and foreign exchange markets is distributed across multiple websites, market-data sources, news pages, and classified advertisements.

Users often need to:

- Retrieve current market prices.
- Understand market-related news and information.
- Compare prices and listings.
- Search for relevant market information.
- Receive answers supported by identifiable sources.

A conventional LLM-based chatbot may generate outdated, unsupported, or inaccurate information.

Zarvan AI aims to reduce these limitations through source-aware retrieval, structured data extraction, tool-based execution, and explicit evaluation.

## 3. Project Objectives

The main objectives are:

1. Build a Persian-language assistant for gold and foreign exchange information.
2. Collect and process information from approved data sources.
3. Extract structured market prices with units, timestamps, and source references.
4. Build a searchable knowledge base using vector retrieval.
5. Implement an intelligent query router to select the appropriate execution path.
6. Integrate external capabilities through MCP tools.
7. Expose the assistant through a FastAPI service.
8. Implement caching and error handling.
9. Evaluate answer quality, retrieval performance, data accuracy, and system reliability.

## 4. Scope

### 4.1 In Scope

The initial project scope includes:

- Crawling approved public information sources.
- Extracting relevant textual content.
- OCR processing when required by supported sources.
- Document cleaning, normalization, and chunking.
- Embedding generation.
- Vector storage and retrieval using Qdrant.
- Persian-language RAG.
- Structured gold and currency price extraction.
- Query routing through the selected router architecture.
- Divar MCP integration for supported advertisement-related queries.
- Gmail MCP integration for draft-related operations.
- FastAPI endpoints.
- Caching.
- Docker-based deployment.
- Automated evaluation and testing.

### 4.2 Out of Scope

The following capabilities are not part of the initial release unless explicitly approved later:

- Executing financial transactions.
- Providing guaranteed investment recommendations.
- Autonomous trading.
- Accessing private data without authorization.
- Bypassing website access restrictions.
- Guaranteeing the accuracy of third-party market information.

## 5. Target Users and Main Use Cases

### Target Users

- Persian-speaking users interested in gold and currency markets.
- Users who need to search and understand market-related information.
- Users who want to compare market prices and relevant listings.

### Main Use Cases

| ID | Use Case | Expected Behavior |
|---|---|---|
| UC-01 | Current price query | Retrieve structured price information with source and timestamp. |
| UC-02 | Historical or explanatory question | Retrieve relevant documents and generate a grounded answer. |
| UC-03 | Market news query | Retrieve relevant market-related information and explain it. |
| UC-04 | Divar search | Use Divar MCP to search relevant advertisements. |
| UC-05 | Advertisement comparison | Compare retrieved advertisements using available attributes. |
| UC-06 | Email draft request | Use Gmail MCP to prepare a draft when authorized. |
| UC-07 | Unsupported question | Return a clear limitation or request additional information. |

## 6. High-Level System Components

The planned system consists of the following components:

1. **Data Ingestion:** Collects information from approved sources.
2. **Content Processing:** Cleans, normalizes, and prepares collected content.
3. **OCR Pipeline:** Extracts text from supported image-based sources.
4. **Rate Extraction:** Converts market price information into structured records.
5. **Knowledge Base:** Stores document chunks and embeddings in Qdrant.
6. **Retrieval System:** Finds relevant information for user questions.
7. **Query Router:** Selects the appropriate processing path.
8. **LLM Layer:** Generates Persian-language responses.
9. **MCP Integration:** Provides access to external tools such as Divar and Gmail.
10. **API Layer:** Exposes functionality through FastAPI.
11. **Caching:** Reduces unnecessary repeated operations.
12. **Evaluation:** Measures retrieval, answer quality, extraction accuracy, and reliability.

Detailed component interactions and technical decisions are documented in `ARCHITECTURE.md`.

## 7. Project Phases

### Phase 0 — Feasibility and Technical Validation

**Goal:** Validate the feasibility of the required services, data sources, models, and infrastructure before building the complete system.

Main activities:

- Validate access to required data sources.
- Test Divar and Gmail MCP connectivity and permissions.
- Test crawling feasibility.
- Validate the initial Qdrant and vector retrieval pipeline.
- Test structured price extraction.
- Define the evaluation benchmark.
- Compare candidate embedding and retrieval models.
- Document technical risks and decisions.

**Expected deliverables:**

- `docs/PROJECT_PLAN.md`
- `docs/ARCHITECTURE.md`
- `docs/PHASE0_FEASIBILITY.md`
- `reports/phase-0-mcp-checks.csv`
- `docs/SOURCE_REGISTER.csv`
- `docs/ACCESS_AND_PERMISSIONS.md`
- `src/ingestion/crawl_sources.py`
- `docs/PHASE0_VECTOR_KB.md`
- `reports/phase-0-vector-retrieval.csv`
- `data/processed/phase0-vector-kb.sample.jsonl`
- `src/tools/rate_extractor.py`
- `reports/phase-0-rate-extraction.csv`
- `docs/BENCHMARK_SCHEMA.md`
- `data/benchmark/benchmark_v1.jsonl`
- `docs/MODEL_SELECTION.md`
- `reports/model-benchmark-evidence.csv`
- Conceptual architecture diagrams in SVG and Mermaid formats.

**Exit Criteria:**

- Required source access has been tested and documented.
- MCP connectivity and permissions have evidence.
- At least one end-to-end vector indexing and retrieval experiment succeeds.
- Price extraction has been tested against manually verified examples.
- A reproducible benchmark and model-selection protocol exists.
- Critical technical risks have documented mitigation decisions.

### Phase 1 — Data Ingestion and Knowledge Base

**Goal:** Build a repeatable pipeline for collecting, processing, and storing information.

Main activities:

- Implement source-specific crawlers.
- Add scheduling and retry mechanisms.
- Implement document normalization.
- Add OCR where required.
- Implement chunking and metadata extraction.
- Generate embeddings.
- Index documents in Qdrant.
- Implement update and duplicate-detection mechanisms.

**Expected outcome:** A reproducible and searchable knowledge base.

### Phase 2 — Retrieval and RAG Pipeline

**Goal:** Build a reliable Persian-language retrieval and answer-generation pipeline.

Main activities:

- Implement query preprocessing.
- Generate query embeddings.
- Retrieve relevant chunks.
- Evaluate retrieval quality.
- Integrate reranking if experiments justify it.
- Generate grounded answers.
- Include source references.
- Handle insufficient evidence safely.

**Expected outcome:** A RAG pipeline capable of answering supported questions with traceable sources.

### Phase 3 — Query Routing and MCP Integration

**Goal:** Route different user requests to the appropriate tools and processing paths.

Main activities:

- Implement the query router.
- Define routing rules and tool interfaces.
- Integrate Divar MCP.
- Integrate Gmail MCP.
- Validate tool inputs and outputs.
- Handle tool failures and permission errors.
- Test multi-step execution where required.

**Expected outcome:** A system that can distinguish between information retrieval, market-data queries, and external tool operations.

### Phase 4 — API and Application Integration

**Goal:** Expose the system through a stable service interface.

Main activities:

- Implement FastAPI endpoints.
- Add request validation.
- Implement response schemas.
- Integrate the RAG and routing layers.
- Add caching.
- Add logging and error handling.
- Implement health checks.

**Expected outcome:** A usable API for interacting with Zarvan AI.

### Phase 5 — Evaluation and Reliability

**Goal:** Evaluate the complete system and identify remaining weaknesses.

Main activities:

- Run benchmark questions.
- Measure retrieval quality.
- Evaluate answer correctness and grounding.
- Measure structured price extraction accuracy.
- Test routing decisions.
- Test MCP failure scenarios.
- Test security and access-control boundaries.
- Measure latency and resource consumption.
- Fix high-priority issues.

**Expected outcome:** An evaluation report with reproducible results and documented limitations.

### Phase 6 — Deployment and Finalization

**Goal:** Package and prepare the system for reproducible execution.

Main activities:

- Prepare Docker configuration.
- Configure environment variables and secrets.
- Add deployment documentation.
- Validate service startup.
- Run end-to-end tests.
- Document operational limitations.
- Prepare final project documentation.

**Expected outcome:** A reproducible, documented deployment of Zarvan AI.

## 8. Evaluation Strategy

The system will be evaluated across several dimensions.

| Area | Example Metrics |
|---|---|
| Retrieval | Recall@K, Precision@K, MRR |
| Answer Quality | Correctness, relevance, groundedness |
| Citation Quality | Citation correctness and source coverage |
| Price Extraction | Exact match, numeric error, unit accuracy |
| Query Routing | Accuracy, precision, recall |
| MCP Integration | Success rate, error rate |
| Performance | Latency, throughput |
| Reliability | Failure rate, recovery behavior |

Exact metrics, datasets, and acceptance thresholds will be defined in the benchmark and evaluation documentation.

## 9. Risks and Mitigation

| Risk | Impact | Mitigation |
|---|---|---|
| Source structure changes | Ingestion failures | Monitoring, retries, source-specific tests |
| Inaccurate price extraction | Incorrect market information | Validation rules and manually verified samples |
| Poor Persian retrieval quality | Irrelevant answers | Model comparison and retrieval evaluation |
| Unsupported LLM claims | Misleading responses | Grounding, citations, and abstention |
| MCP service failure | Tool unavailability | Timeouts, error handling, and fallback behavior |
| Unauthorized access | Security and privacy risks | Permission checks and least-privilege access |
| API or model costs | Increased operating cost | Caching and usage monitoring |
| Deployment differences | Runtime instability | Docker and reproducible configuration |

## 10. Project Management and Completion Rules

Each phase must have:

- Clearly defined tasks.
- Identifiable deliverables.
- Reproducible tests.
- Recorded test results.
- Explicit acceptance criteria.
- Documented unresolved issues.

A phase must not be marked as completed solely because its files exist.

A deliverable is considered complete only when:

1. The required file exists at the specified path.
2. Its content satisfies the documented requirements.
3. Relevant tests have been executed.
4. Test evidence is recorded.
5. Known limitations are documented.

## 11. Open Decisions

The following decisions must be finalized during the project:

- Final list of approved data sources.
- Update frequency for each source.
- Final embedding and reranking models.
- Query router implementation and configuration.
- LLM provider and model selection.
- OCR technology.
- Benchmark size and acceptance thresholds.
- Deployment environment and operational requirements.
- Authentication and user access-control strategy.

These decisions must be recorded in the relevant technical documents when validated.

## 12. Current Project Status

**Current Phase:** Phase 0 — Feasibility and Technical Validation

**Status:** In Progress

Some preliminary experiments and source-access checks have been performed. However, the complete Phase 0 deliverables and acceptance criteria have not yet been verified.

No later phase should be considered complete until its required deliverables and test evidence are available.

---

**End of Document**


<div dir="rtl">

# طرح اجرایی پروژه Zarvan AI

**نسخه:** ۰.۱  
**وضعیت:** پیش‌نویس (Draft)  
**تاریخ آخرین به‌روزرسانی:** ۱۴ دسامبر ۲۰۲۶

---

## ۱. معرفی پروژه

**Zarvan AI** یک دستیار هوشمند فارسی‌زبان برای دسترسی، بازیابی، تحلیل و پاسخ‌گویی به پرسش‌های مرتبط با بازار طلا و ارز ایران است.

این سامانه با ترکیب روش‌های بازیابی اطلاعات (RAG)، پایگاه داده برداری، استخراج داده‌های ساختاریافته، ابزارهای هوشمند و رابط‌های برنامه‌نویسی (API) تلاش می‌کند اطلاعات معتبر و به‌روز را از منابع مشخص جمع‌آوری کرده و در قالب پاسخ‌هایی مستند و قابل فهم در اختیار کاربران قرار دهد.

هدف پروژه، ساخت یک سامانه یکپارچه و قابل توسعه است؛ نه صرفاً یک چت‌بات ساده متصل به مدل زبانی.

## ۲. مسئله اصلی

اطلاعات مربوط به بازار طلا و ارز در منابع مختلف و با ساختارهای متفاوت منتشر می‌شوند. دسترسی به این اطلاعات، مقایسه آن‌ها و استخراج پاسخ دقیق از میان محتوای پراکنده می‌تواند دشوار باشد.

از طرف دیگر، مدل‌های زبانی ممکن است اطلاعات نادرست تولید کنند یا در پاسخ به پرسش‌هایی که به داده‌های به‌روز نیاز دارند، به اطلاعات قدیمی متکی باشند.

Zarvan AI با هدف کاهش این مشکلات طراحی می‌شود و تلاش می‌کند:

- اطلاعات موردنیاز را از منابع مجاز جمع‌آوری کند.
- داده‌های متنی و ساختاریافته را پردازش و ذخیره کند.
- اطلاعات مرتبط را با استفاده از روش‌های بازیابی مناسب پیدا کند.
- پاسخ‌ها را تا حد امکان به منابع معتبر متصل کند.
- برای درخواست‌های مختلف از ابزارها و سرویس‌های مناسب استفاده کند.

## ۳. اهداف پروژه

اهداف اصلی پروژه عبارت‌اند از:

1. پیاده‌سازی یک خط لوله جمع‌آوری داده (Data Ingestion Pipeline) برای منابع تعیین‌شده.
2. استخراج و پردازش محتوای متنی و در صورت نیاز اطلاعات موجود در تصاویر با استفاده از OCR.
3. ایجاد پایگاه دانش قابل جست‌وجو با استفاده از Qdrant.
4. پیاده‌سازی سامانه RAG برای پاسخ‌گویی مبتنی بر اسناد و اطلاعات بازیابی‌شده.
5. استخراج اطلاعات ساختاریافته، به‌ویژه قیمت‌های طلا و ارز.
6. مسیریابی هوشمند درخواست‌ها و انتخاب ابزار مناسب برای هر درخواست.
7. یکپارچه‌سازی ابزارهای خارجی از طریق MCP.
8. ارائه قابلیت‌های سامانه از طریق FastAPI.
9. استفاده از کش (Caching) برای کاهش تأخیر و هزینه پردازش.
10. ارزیابی کیفیت، دقت، پایداری و عملکرد سامانه.
11. فراهم کردن امکان اجرا و استقرار پروژه با استفاده از Docker.

## ۴. محدوده پروژه

### ۴.۱. موارد داخل محدوده (In Scope)

موارد زیر در محدوده پروژه قرار دارند:

- جمع‌آوری داده از منابع تأییدشده و مجاز.
- استخراج محتوای صفحات وب.
- پردازش متن و OCR در موارد موردنیاز.
- پاک‌سازی و نرمال‌سازی داده‌ها.
- ذخیره‌سازی داده‌های متنی و برداری.
- پیاده‌سازی بازیابی اطلاعات و RAG.
- استخراج قیمت‌ها و اطلاعات ساختاریافته بازار.
- مسیریابی درخواست‌ها و انتخاب ابزار.
- یکپارچه‌سازی MCP با ابزارهای موردنیاز.
- اتصال به سرویس Gmail برای ایجاد پیش‌نویس ایمیل.
- اتصال به ابزارهای Divar از طریق MCP.
- ارائه API با FastAPI.
- پیاده‌سازی کش.
- تست، ارزیابی و ثبت نتایج.
- آماده‌سازی زیرساخت اجرای پروژه با Docker.

### ۴.۲. موارد خارج از محدوده (Out of Scope)

موارد زیر جزو اهداف این نسخه از پروژه نیستند:

- انجام مستقیم معاملات مالی.
- اجرای معاملات خودکار یا الگوریتمی.
- ارائه تضمین درباره صحت قیمت‌ها یا پیش‌بینی بازار.
- ارائه توصیه سرمایه‌گذاری قطعی و تضمین‌شده.
- دسترسی غیرمجاز به داده‌ها یا سرویس‌های خصوصی.
- دور زدن محدودیت‌های دسترسی منابع.
- انجام خودکار عملیات حساس بدون مجوز و تأیید لازم از سوی کاربر.

## ۵. کاربران هدف و موارد استفاده

سامانه باید بتواند از موارد استفاده زیر پشتیبانی کند:

| شناسه | مورد استفاده | توضیح |
|---|---|---|
| UC-01 | پرسش درباره اطلاعات بازار | پاسخ به پرسش‌های مرتبط با طلا و ارز بر اساس اطلاعات موجود |
| UC-02 | بازیابی اطلاعات از منابع | پیدا کردن اطلاعات مرتبط در اسناد و صفحات جمع‌آوری‌شده |
| UC-03 | دریافت قیمت‌ها | استخراج و نمایش قیمت‌های ساختاریافته |
| UC-04 | پرسش‌های ترکیبی | پاسخ‌گویی به پرسش‌هایی که به چند منبع یا ابزار نیاز دارند |
| UC-05 | جست‌وجو در Divar | استفاده از ابزارهای MCP برای جست‌وجو و دریافت اطلاعات آگهی‌ها |
| UC-06 | ایجاد پیش‌نویس ایمیل | استفاده از Gmail MCP برای آماده‌سازی پیش‌نویس ایمیل |
| UC-07 | پاسخ مستند | ارائه پاسخ همراه با ارجاع به منابع مورد استفاده |

## ۶. اجزای اصلی سامانه

معماری کلی پروژه از اجزای زیر تشکیل می‌شود:

### ۶.۱. لایه جمع‌آوری داده (Data Ingestion)

وظایف:

- دریافت اطلاعات از منابع مجاز.
- خزش صفحات وب (Web Crawling).
- استخراج محتوای صفحات.
- پردازش و پاک‌سازی اطلاعات.
- تشخیص محتوای تکراری.
- آماده‌سازی داده برای ذخیره‌سازی.

### ۶.۲. لایه پردازش و استخراج اطلاعات

وظایف:

- پاک‌سازی و نرمال‌سازی متن.
- پردازش محتوای فارسی.
- OCR برای استخراج اطلاعات از تصاویر در صورت نیاز.
- استخراج قیمت‌ها و داده‌های عددی.
- تبدیل داده‌های استخراج‌شده به ساختارهای استاندارد.

### ۶.۳. لایه پایگاه دانش (Knowledge Base)

وظایف:

- مدیریت اسناد و قطعه‌های متنی (Chunks).
- تولید Embedding.
- ذخیره‌سازی بردارها در Qdrant.
- مدیریت شناسه و اطلاعات منبع.
- فراهم کردن امکان بازیابی اطلاعات.

### ۶.۴. لایه RAG

وظایف:

- دریافت پرسش کاربر.
- تبدیل پرسش به بردار.
- بازیابی اسناد مرتبط.
- مرتب‌سازی مجدد نتایج (Reranking) در صورت نیاز.
- آماده‌سازی زمینه مناسب برای مدل زبانی.
- تولید پاسخ مبتنی بر اطلاعات بازیابی‌شده.
- ارائه ارجاع به منابع.

### ۶.۵. لایه مسیریابی و ابزارها

وظایف:

- تشخیص نوع درخواست کاربر.
- انتخاب مسیر پردازش مناسب.
- تشخیص نیاز به RAG یا ابزارهای خارجی.
- اجرای ابزارهای موردنیاز.
- مدیریت خطاهای ابزارها.
- ترکیب نتایج چند ابزار در صورت نیاز.

### ۶.۶. لایه MCP

این لایه امکان اتصال سامانه به ابزارها و سرویس‌های خارجی را فراهم می‌کند.

یکپارچه‌سازی‌های موردنظر:

- Divar MCP
- Gmail MCP

### ۶.۷. لایه API

این لایه با استفاده از FastAPI قابلیت‌های سامانه را در اختیار کلاینت‌ها و سایر سرویس‌ها قرار می‌دهد.

### ۶.۸. لایه زیرساخت و استقرار

شامل:

- Docker
- مدیریت تنظیمات
- Logging
- مدیریت خطا
- Caching
- مدیریت متغیرهای محیطی
- آماده‌سازی برای استقرار

## ۷. فازهای اجرایی پروژه

پروژه در هفت فاز اصلی اجرا می‌شود.

### فاز صفر: امکان‌سنجی و اعتبارسنجی فنی (Feasibility & Technical Validation)

**هدف:** بررسی امکان پیاده‌سازی اجزای اصلی پروژه پیش از شروع توسعه کامل.

فعالیت‌ها:

1. شناسایی منابع داده و بررسی دسترسی مجاز به آن‌ها.
2. بررسی امکان استخراج محتوای صفحات وب.
3. بررسی ابزارهای Crawl و Scrape.
4. آزمایش اتصال به Qdrant.
5. آزمایش Embedding و بازیابی برداری.
6. بررسی مدل‌های Embedding مناسب.
7. آزمایش استخراج قیمت‌ها و داده‌های عددی.
8. بررسی اتصال اولیه به Divar MCP.
9. بررسی اتصال اولیه به Gmail MCP.
10. ثبت مشکلات، محدودیت‌ها و تصمیم‌های فنی.

**خروجی‌های مورد انتظار:**

- سند امکان‌سنجی فنی.
- فهرست منابع داده.
- گزارش آزمایش‌های MCP.
- نمونه اولیه پایگاه دانش برداری.
- گزارش اولیه کیفیت بازیابی.
- نمونه اولیه استخراج قیمت.
- گزارش مقایسه مدل‌های Embedding.
- مستندات تصمیم‌های فنی.

**معیار تکمیل فاز:**

اجزای حیاتی پروژه باید حداقل یک بار به‌صورت عملی آزمایش شده باشند و نتایج آزمایش‌ها مستند باشند. صرف نصب کتابخانه یا اجرای بدون خطای یک قطعه کد، به‌تنهایی معیار تکمیل نیست.

### فاز یک: جمع‌آوری داده و ایجاد پایگاه دانش (Data Ingestion & Knowledge Base)

**هدف:** ایجاد زیرساخت قابل تکرار برای جمع‌آوری، پردازش و ذخیره داده‌ها.

فعالیت‌ها:

1. پیاده‌سازی ماژول خزش منابع.
2. استخراج محتوای صفحات.
3. پیاده‌سازی پاک‌سازی و نرمال‌سازی داده‌ها.
4. پیاده‌سازی تشخیص محتوای تکراری.
5. پیاده‌سازی OCR در صورت نیاز.
6. طراحی ساختار اسناد.
7. طراحی فرایند Chunking.
8. تولید Embedding.
9. ذخیره داده‌ها در Qdrant.
10. ثبت اطلاعات منبع و زمان جمع‌آوری.

**خروجی‌های مورد انتظار:**

- ماژول جمع‌آوری داده.
- ماژول پردازش و پاک‌سازی.
- ماژول Chunking.
- ماژول تولید Embedding.
- مجموعه داده پردازش‌شده.
- پایگاه دانش اولیه در Qdrant.
- مستندات ساختار داده.

**معیار تکمیل فاز:**

امکان جمع‌آوری و پردازش مجدد داده‌ها، ذخیره موفق آن‌ها و بازیابی نمونه‌های ذخیره‌شده باید با تست قابل تکرار اثبات شود.

### فاز دو: پیاده‌سازی بازیابی و RAG

**هدف:** ایجاد سامانه پاسخ‌گویی مبتنی بر اطلاعات بازیابی‌شده.

فعالیت‌ها:

1. پیاده‌سازی دریافت و اعتبارسنجی پرسش.
2. تولید Embedding برای پرسش.
3. پیاده‌سازی جست‌وجوی برداری در Qdrant.
4. تنظیم تعداد نتایج بازیابی‌شده.
5. بررسی روش‌های Reranking.
6. طراحی Prompt مناسب.
7. اتصال به مدل زبانی.
8. تولید پاسخ مبتنی بر اسناد.
9. اضافه کردن ارجاع به منابع.
10. مدیریت پرسش‌هایی که پاسخ مناسبی برای آن‌ها پیدا نمی‌شود.

**خروجی‌های مورد انتظار:**

- ماژول Retrieval.
- ماژول Reranking در صورت تأیید نیاز.
- ماژول تولید پاسخ.
- ساختار Promptها.
- سیستم ارجاع به منابع.
- مجموعه تست پرسش و پاسخ.
- گزارش ارزیابی اولیه RAG.

**معیار تکمیل فاز:**

سامانه باید بتواند پرسش‌های آزمایشی را دریافت کند، اطلاعات مرتبط را بازیابی کند و پاسخ‌هایی مبتنی بر اطلاعات موجود ارائه دهد. کیفیت بازیابی و پاسخ‌گویی باید با معیارهای مشخص ارزیابی شود.

### فاز سه: مسیریابی درخواست‌ها و یکپارچه‌سازی MCP

**هدف:** ایجاد امکان تشخیص نوع درخواست و انتخاب ابزار مناسب.

فعالیت‌ها:

1. طراحی ساختار Router.
2. تعریف دسته‌بندی درخواست‌ها.
3. تشخیص درخواست‌های قابل پاسخ با RAG.
4. تشخیص درخواست‌های نیازمند استخراج داده ساختاریافته.
5. تشخیص درخواست‌های نیازمند ابزار خارجی.
6. اتصال Router به ابزارهای MCP.
7. پیاده‌سازی مدیریت خطا و Timeout.
8. مدیریت خروجی ابزارها.
9. ترکیب نتایج چند ابزار در صورت نیاز.
10. ثبت و ارزیابی تصمیم‌های Router.

**ابزارهای موردنظر:**

- Divar MCP
- Gmail MCP

**خروجی‌های مورد انتظار:**

- ماژول Router.
- تعریف ابزارها و ورودی و خروجی آن‌ها.
- یکپارچه‌سازی Divar MCP.
- یکپارچه‌سازی Gmail MCP.
- مدیریت خطاهای ابزارها.
- مجموعه تست مسیریابی.
- گزارش دقت Router.

**معیار تکمیل فاز:**

درخواست‌های آزمایشی باید به مسیر درست هدایت شوند و ابزارهای متصل باید با ورودی‌های معتبر، خروجی قابل استفاده تولید کنند. خطاهای ابزار نیز باید به شکل کنترل‌شده مدیریت شوند.

### فاز چهار: توسعه API و یکپارچه‌سازی اجزا

**هدف:** تبدیل اجزای توسعه‌یافته به یک سامانه یکپارچه و قابل استفاده.

فعالیت‌ها:

1. طراحی ساختار API با FastAPI.
2. تعریف Endpointهای اصلی.
3. اتصال API به RAG.
4. اتصال API به Router.
5. اتصال API به ابزارهای MCP.
6. پیاده‌سازی اعتبارسنجی ورودی‌ها.
7. پیاده‌سازی مدیریت خطا.
8. اضافه کردن Logging.
9. پیاده‌سازی Caching.
10. یکپارچه‌سازی اجزای پروژه.

**خروجی‌های مورد انتظار:**

- سرویس FastAPI.
- Endpointهای مستندشده.
- ساختار استاندارد پاسخ‌ها.
- سیستم مدیریت خطا.
- سیستم Logging.
- سیستم Cache.
- تست‌های یکپارچگی.

**معیار تکمیل فاز:**

درخواست‌های اصلی باید از طریق API قابل اجرا باشند و ارتباط میان اجزای مختلف سامانه با تست‌های یکپارچگی تأیید شود.

### فاز پنج: ارزیابی، بهبود کیفیت و پایداری

**هدف:** سنجش کیفیت سامانه و شناسایی نقاط ضعف آن.

فعالیت‌ها:

1. ایجاد مجموعه داده ارزیابی.
2. ارزیابی کیفیت بازیابی.
3. ارزیابی کیفیت پاسخ‌ها.
4. ارزیابی صحت استخراج قیمت‌ها.
5. ارزیابی دقت مسیریابی.
6. ارزیابی عملکرد ابزارهای MCP.
7. اندازه‌گیری زمان پاسخ‌گویی.
8. بررسی رفتار سامانه در شرایط خطا.
9. بررسی موارد پاسخ نادرست یا بدون پشتوانه.
10. اصلاح مشکلات شناسایی‌شده.

**خروجی‌های مورد انتظار:**

- مجموعه داده Benchmark.
- گزارش ارزیابی RAG.
- گزارش ارزیابی استخراج قیمت.
- گزارش ارزیابی Router.
- گزارش عملکرد MCP.
- گزارش زمان پاسخ‌گویی.
- گزارش خطاها و محدودیت‌ها.
- نسخه بهبودیافته سامانه.

**معیار تکمیل فاز:**

نتایج ارزیابی باید ثبت شده باشند، مشکلات مهم شناسایی شده باشند و اصلاحات انجام‌شده با اجرای مجدد تست‌ها بررسی شوند.

### فاز شش: استقرار و نهایی‌سازی (Deployment & Finalization)

**هدف:** آماده‌سازی نسخه نهایی برای اجرا و ارائه.

فعالیت‌ها:

1. آماده‌سازی Dockerfile.
2. آماده‌سازی Docker Compose در صورت نیاز.
3. مدیریت تنظیمات و متغیرهای محیطی.
4. آماده‌سازی فایل نمونه تنظیمات.
5. مستندسازی نصب و اجرا.
6. اجرای تست نهایی.
7. بررسی وابستگی‌ها.
8. بررسی امنیت تنظیمات و کلیدهای دسترسی.
9. تهیه مستندات معماری.
10. آماده‌سازی README نهایی.

**خروجی‌های مورد انتظار:**

- فایل‌های Docker.
- فایل تنظیمات نمونه.
- مستندات نصب.
- مستندات اجرا.
- مستندات API.
- مستندات معماری.
- گزارش تست نهایی.
- نسخه قابل اجرای پروژه.

**معیار تکمیل فاز:**

یک کاربر دیگر باید بتواند با دنبال کردن مستندات، محیط پروژه را آماده کند، سامانه را اجرا کند و قابلیت‌های اصلی را آزمایش کند.

## ۸. راهبرد ارزیابی پروژه (Evaluation Strategy)

ارزیابی باید برای هر بخش متناسب با وظیفه آن انجام شود.

### ۸.۱. ارزیابی بازیابی اطلاعات

معیارهای پیشنهادی:

- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)

### ۸.۲. ارزیابی کیفیت پاسخ‌ها

معیارهای پیشنهادی:

- صحت پاسخ (Correctness)
- ارتباط پاسخ با پرسش (Relevance)
- اتکا به اطلاعات بازیابی‌شده (Groundedness)
- کیفیت ارجاع به منابع (Citation Quality)

### ۸.۳. ارزیابی استخراج قیمت

معیارهای پیشنهادی:

- Exact Match
- خطای عددی استخراج قیمت
- صحت واحد اندازه‌گیری
- صحت تشخیص نوع دارایی
- صحت تشخیص زمان ثبت قیمت

### ۸.۴. ارزیابی Router

معیارهای پیشنهادی:

- دقت مسیریابی (Routing Accuracy)
- نرخ انتخاب ابزار صحیح
- نرخ انتخاب مسیر اشتباه
- نرخ درخواست‌های بدون مسیر مشخص

### ۸.۵. ارزیابی MCP

معیارهای پیشنهادی:

- نرخ موفقیت اجرای ابزارها
- نرخ خطا
- زمان اجرای ابزار
- صحت ورودی و خروجی
- پایداری اتصال

### ۸.۶. ارزیابی عملکرد کلی

معیارهای پیشنهادی:

- میانگین زمان پاسخ‌گویی
- تأخیر صدک ۹۵ (P95 Latency)
- تعداد درخواست قابل پردازش در واحد زمان
- نرخ خطا
- پایداری سرویس

مقادیر هدف برای این معیارها باید پس از ایجاد Benchmark و اجرای آزمایش‌های اولیه تعیین شوند؛ نباید بدون اندازه‌گیری، اعداد دلخواه به‌عنوان معیار موفقیت ثبت شوند.

## ۹. ریسک‌ها و راهکارهای کاهش آن‌ها

| ریسک | تأثیر احتمالی | راهکار پیشنهادی |
|---|---|---|
| تغییر ساختار صفحات وب | اختلال در جمع‌آوری داده | طراحی Crawler قابل نگهداری و ثبت خطا |
| محدودیت دسترسی منابع | ناقص ماندن داده‌ها | استفاده از منابع جایگزین مجاز |
| کیفیت پایین داده | کاهش کیفیت بازیابی و پاسخ | پاک‌سازی و اعتبارسنجی داده |
| خطای OCR | استخراج نادرست اطلاعات | ارزیابی OCR و کنترل خروجی |
| انتخاب نامناسب Embedding | کاهش کیفیت Retrieval | اجرای Benchmark واقعی |
| پاسخ نادرست مدل زبانی | کاهش اعتمادپذیری | ارجاع به منبع و امکان خودداری از پاسخ |
| خطای استخراج قیمت | نمایش اطلاعات مالی اشتباه | اعتبارسنجی ساختاری و تست عددی |
| خطای Router | انتخاب ابزار نامناسب | ارزیابی مسیریابی و تعریف مسیر جایگزین |
| قطعی MCP | اختلال در قابلیت‌های خارجی | Timeout و مدیریت خطا |
| افزایش زمان پاسخ‌گویی | تجربه کاربری نامناسب | Caching و بهینه‌سازی پردازش |
| افشای اطلاعات حساس | ریسک امنیتی | مدیریت امن کلیدها و کنترل دسترسی |

## ۱۰. مدیریت پروژه و قواعد تکمیل

برای جلوگیری از اعلام زودهنگام تکمیل بخش‌ها، قواعد زیر باید رعایت شوند:

1. هر فاز باید خروجی مشخص و قابل بررسی داشته باشد.
2. هر قابلیت باید حداقل یک تست مرتبط داشته باشد.
3. صرف نوشته شدن کد به معنی تکمیل قابلیت نیست.
4. صرف اجرای موفق یک نمونه آزمایشی به معنی پایداری سیستم نیست.
5. نتایج ارزیابی باید از اجرای واقعی تست‌ها به دست آمده باشند.
6. تصمیم‌های فنی مهم باید مستند شوند.
7. خطاها و محدودیت‌ها باید ثبت شوند.
8. نتایج آزمایش‌ها باید قابل بازتولید باشند.
9. تغییرات مهم معماری باید در مستندات ثبت شوند.
10. هیچ قابلیتی نباید بدون شواهد کافی، تکمیل‌شده اعلام شود.

## ۱۱. تصمیم‌های باز (Open Decisions)

موارد زیر هنوز نیازمند تصمیم‌گیری و نهایی‌سازی هستند:

- منابع نهایی جمع‌آوری داده.
- ابزار و روش نهایی Crawling.
- مدل Embedding نهایی.
- مدل زبانی مورد استفاده.
- روش Chunking.
- نیاز به Reranking و انتخاب مدل آن.
- روش و ابزار OCR.
- ساختار دقیق استخراج قیمت‌ها.
- آستانه‌های ارزیابی RAG.
- معماری نهایی Router.
- نحوه مدیریت حافظه و تاریخچه مکالمات.
- روش احراز هویت و کنترل دسترسی API.
- نحوه استقرار نهایی.
- اولویت و ضرورت Divar MCP و Gmail MCP در نسخه MVP.

این تصمیم‌ها باید پیش از تثبیت معماری نهایی یا در فازهای مرتبط با آن‌ها گرفته شوند.

## ۱۲. وضعیت فعلی پروژه

**وضعیت کلی: فاز صفر در حال انجام است.**

بر اساس آزمایش‌های اولیه، برخی از اجزا بررسی شده‌اند؛ از جمله:

- جمع‌آوری آزمایشی محتوا از منابع وب.
- بررسی اولیه اتصال به Divar MCP.
- اجرای آزمایشی برخی ابزارهای Divar.
- تحقیق اولیه درباره مدل‌های Embedding.
- آزمایش اولیه Qdrant و بازیابی برداری.

با این حال، انجام این آزمایش‌ها به معنی تکمیل فاز صفر نیست. برخی از تست‌های بازیابی به دلیل آماده نبودن یا پیدا نشدن Collection موردنظر به نتیجه معتبر نرسیده‌اند و انتخاب مدل Embedding نیز به Benchmark تجربی نیاز دارد.

بنابراین، پیش از ورود کامل به فاز یک باید خروجی‌های فاز صفر تکمیل و معیارهای پذیرش آن تأیید شوند.

---

**اصل راهنمای پروژه:** هدف، ساخت یک سامانه هوشمند یکپارچه، قابل ارزیابی، قابل توسعه و قابل بازتولید است؛ نه صرفاً مجموعه‌ای از اسکریپت‌ها یا یک چت‌بات متصل به مدل زبانی.