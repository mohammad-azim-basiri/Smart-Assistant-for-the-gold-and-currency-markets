# Zarvan AI — Benchmark Schema

## 1. Purpose

This benchmark evaluates four capabilities of Zarvan AI:

1. Route classification
2. Answerability assessment
3. RAG retrieval quality
4. Tool selection

All methods must be evaluated on the same benchmark samples.

## 2. Dataset Format

The dataset is stored as JSONL:
`data/benchmark/benchmark_v1.jsonl`

Each line represents one benchmark sample.

### Fields

| Field | Description |
|---|---|
| id | Unique sample identifier |
| task_type | Evaluation task |
| split | Dataset split: dev or test |
| query | Persian user query |
| expected_route | Expected system route; null when not applicable |
| answerability | answerable, unanswerable, clarification_required, or null |
| relevant_chunk_ids | Relevant knowledge-base chunk IDs |
| expected_tool | Expected tool name, if applicable |
| expected_arguments | Expected tool arguments; null until verified |
| constraints | Safety or execution constraints |
| notes | Additional explanation |

## 3. Task Types

- `route`: Evaluate routing decisions.
- `retrieval`: Evaluate retrieval of relevant knowledge chunks.
- `answerability`: Evaluate whether available evidence is sufficient.
- `tool`: Evaluate tool selection and, when defined, tool arguments.

## 4. Allowed Route Labels

- `rag`
- `rate`
- `calculation`
- `divar`
- `clarification`
- `out_of_scope`

Use `null` when a route label is not applicable to the sample.

## 5. Answerability Labels

- `answerable`: The available evidence is sufficient to answer.
- `unanswerable`: The available evidence does not support an answer.
- `clarification_required`: Essential information is missing.

Answerability must be judged against the evidence available to the evaluated component.
For RAG-only evaluation, this means the indexed knowledge base, not information that
could potentially be obtained from a live external tool.

## 6. Dataset Splits

- `dev`: Used for development, debugging, and tuning.
- `test`: Reserved for final evaluation.

The current initial dataset contains development samples only.
A separate test set must be prepared before final performance claims.
Do not tune models or prompts using test samples.

## 7. Evaluation Metrics

### Route
- Route Accuracy
- Per-class Precision, Recall, and F1

### Answerability
- Accuracy
- Precision, Recall, and F1
- Abstention quality
- Unsupported-answer rate

### Retrieval
- Precision@K
- Recall@K
- MRR
- nDCG@K

### Tool
- Tool Selection Accuracy
- Argument Accuracy
- Invalid Tool Call Rate
- Unsafe Tool Call Rate

Argument metrics can only be calculated after expected arguments
and tool schemas have been defined and validated.

## 8. Benchmark Quality Rules

- All evaluated methods must use the same samples.
- Queries must reflect Persian gold and foreign-exchange use cases.
- Relevant chunk IDs must refer to existing knowledge-base chunks.
- Expected labels must be reviewed before final evaluation.
- Do not invent live market prices or tool results.
- Keep development and test data separate.
- Record benchmark version and evaluation configuration.

<div dir="rtl">

# زرون AI — ساختار بنچمارک

## ۱. هدف

این بنچمارک برای ارزیابی چهار قابلیت اصلی زرون طراحی شده است:

1. تشخیص مسیر مناسب درخواست (Route Classification)
2. تشخیص امکان پاسخ‌گویی (Answerability)
3. ارزیابی کیفیت بازیابی اطلاعات (RAG Retrieval)
4. انتخاب ابزار مناسب (Tool Selection)

تمام مدل‌ها و روش‌ها باید با استفاده از نمونه‌های یکسان ارزیابی شوند.

## ۲. قالب داده‌ها

داده‌های بنچمارک در قالب JSONL ذخیره می‌شوند:

`data/benchmark/benchmark_v1.jsonl`

هر خط از فایل، یک نمونه ارزیابی مستقل است.

### فیلدهای هر نمونه

| فیلد | توضیح |
|---|---|
| id | شناسه یکتای نمونه |
| task_type | نوع وظیفه مورد ارزیابی |
| split | بخش داده: dev یا test |
| query | پرس‌وجوی کاربر به زبان فارسی |
| expected_route | مسیر مورد انتظار سیستم؛ در صورت نامرتبط بودن null |
| answerability | وضعیت امکان پاسخ‌گویی |
| relevant_chunk_ids | شناسه قطعه‌های متنی مرتبط |
| expected_tool | نام ابزار مورد انتظار، در صورت کاربرد |
| expected_arguments | آرگومان‌های مورد انتظار ابزار؛ تا زمان تأیید قرارداد ابزار null |
| constraints | محدودیت‌های ایمنی یا اجرایی |
| notes | توضیحات تکمیلی |

## ۳. انواع وظایف (Task Types)

- `route`: ارزیابی صحت تصمیم سیستم برای انتخاب مسیر مناسب.
- `retrieval`: ارزیابی توانایی سیستم در بازیابی قطعه‌های اطلاعاتی مرتبط.
- `answerability`: ارزیابی اینکه آیا شواهد موجود برای پاسخ‌گویی کافی هستند یا خیر.
- `tool`: ارزیابی انتخاب ابزار مناسب و در صورت تعریف‌شدن، آرگومان‌های آن.

## ۴. برچسب‌های مجاز مسیر (Route Labels)

- `rag`: بازیابی اطلاعات از پایگاه دانش و تولید پاسخ.
- `rate`: دریافت نرخ‌های طلا و ارز.
- `calculation`: انجام محاسبات.
- `divar`: جست‌وجو و بررسی آگهی‌های دیوار.
- `clarification`: درخواست اطلاعات تکمیلی از کاربر.
- `out_of_scope`: درخواست خارج از محدوده پروژه.

اگر تعیین مسیر برای یک نمونه کاربرد ندارد، مقدار آن `null` خواهد بود.

## ۵. برچسب‌های امکان پاسخ‌گویی (Answerability)

- `answerable`: شواهد موجود برای ارائه پاسخ کافی هستند.
- `unanswerable`: شواهد موجود برای پشتیبانی از پاسخ کافی نیستند.
- `clarification_required`: برای پاسخ‌گویی، اطلاعات ضروری از کاربر کم است.

امکان پاسخ‌گویی باید بر اساس شواهد در دسترس مؤلفه مورد ارزیابی تعیین شود.

برای مثال، در ارزیابی RAG، منظور از شواهد موجود محتوای پایگاه دانش است؛ نه اطلاعاتی که ممکن است از طریق ابزارهای خارجی و زنده دریافت شوند.

## ۶. تقسیم‌بندی داده‌ها (Dataset Splits)

- `dev`: برای توسعه، اشکال‌زدایی و تنظیم مدل‌ها و روش‌ها.
- `test`: برای ارزیابی نهایی و مستقل.

مجموعه اولیه فعلی فقط شامل نمونه‌های توسعه (`dev`) است.

پیش از اعلام نتایج نهایی، باید مجموعه آزمون (`test`) جداگانه‌ای تهیه شود. از داده‌های test برای تنظیم مدل، پرامپت یا روش‌ها استفاده نکنید.

## ۷. معیارهای ارزیابی (Evaluation Metrics)

### تشخیص مسیر (Route)
- Route Accuracy: درصد انتخاب مسیر صحیح.
- Precision، Recall و F1 برای هر کلاس.

### امکان پاسخ‌گویی (Answerability)
- Accuracy
- Precision، Recall و F1
- کیفیت خودداری از پاسخ در شرایط نامطمئن (Abstention Quality)
- نرخ پاسخ‌های بدون پشتوانه (Unsupported-answer Rate)

### بازیابی اطلاعات (Retrieval)
- Precision@K
- Recall@K
- MRR
- nDCG@K

### انتخاب ابزار (Tool)
- Tool Selection Accuracy
- Argument Accuracy
- Invalid Tool Call Rate
- Unsafe Tool Call Rate

محاسبه معیارهای مربوط به آرگومان‌ها، تنها پس از تعریف و تأیید آرگومان‌های مورد انتظار و قرارداد ابزارها امکان‌پذیر است.

## ۸. اصول اعتبار بنچمارک (Benchmark Quality Rules)

- تمام روش‌های مورد مقایسه باید با نمونه‌های یکسان ارزیابی شوند.
- پرس‌وجوها باید کاربردهای فارسی مرتبط با بازار طلا و ارز را پوشش دهند.
- شناسه قطعه‌های متنی مرتبط باید در پایگاه دانش وجود داشته باشند.
- برچسب‌های مورد انتظار باید پیش از ارزیابی نهایی بازبینی شوند.
- نرخ‌های زنده بازار یا نتایج ابزارها نباید به‌صورت ساختگی وارد داده‌ها شوند.
- داده‌های توسعه و آزمون باید از یکدیگر جدا باشند.
- نسخه بنچمارک و تنظیمات هر ارزیابی باید ثبت شوند.
