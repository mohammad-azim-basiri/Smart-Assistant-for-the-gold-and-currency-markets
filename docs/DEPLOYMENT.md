<div dir="rtl">

# اجرای پروژه با Docker

این سند مراحل اجرای Zarvan AI را با Docker و Docker Compose توضیح می‌دهد.

## ۱. پیش‌نیازها

- Docker Desktop (یا Docker Engine) با پشتیبانی از Docker Compose v2
- حداقل ۸ گیگابایت رم و حدود ۸ گیگابایت فضای خالی دیسک
- اتصال اینترنت برای بارگذاری مدل Embedding و فراخوانی APIها

بررسی نصب:

```bash
docker --version
docker compose version
```

## ۲. فایل‌های Docker

| فایل | نقش |
| --- | --- |
| `Dockerfile` | ساخت ایمیج FastAPI با Python 3.13 و PyTorch نسخه CPU |
| `requirements-docker.txt` | فقط وابستگی‌های زمان اجرای API (بدون CUDA، Playwright و ابزارهای Ingestion) |
| `docker-compose.yml` | سرویس‌های `api`، `qdrant` و کار یک‌باره‌ی `qdrant-init` |
| `.dockerignore` | جلوگیری از ورود `.env`، داده‌ها، محیط مجازی و کش‌ها به ایمیج |
| `.env.example` | نمونه‌ی کامل متغیرهای محیطی |

## ۳. تنظیم Secrets

هیچ کلید یا رمزی داخل ایمیج قرار نمی‌گیرد؛ `.env` هم در `.gitignore` است و هم در `.dockerignore`.

1. فایل نمونه را کپی کنید:

   ```bash
   cp .env.example .env
   ```

2. کلیدها را در `.env` مقداردهی کنید:

   - `GROQ_API_KEY` (برای Router و Tool Agent)
   - `GEMINI_API_KEY` (برای Generator و Reranker)
   - `OPENROUTER_API_KEY` (در صورت استفاده)
   - `CACHE_ADMIN_TOKEN` (توکن Endpointهای مدیریت Cache)
   - `GMAIL_ALLOWED_RECIPIENTS` (لیست ایمیل‌های مجاز)

3. روش جایگزین: Docker Secrets. اگر مقدار هر متغیر را در فایل `/run/secrets/...` بگذارید، کافی است متغیر `<NAME>_FILE` را تنظیم کنید. برنامه آن را در `src/bootstrap.py` می‌خواند:

   ```yaml
   # نمونه در docker-compose.yml
   secrets:
     groq_api_key:
       file: ./secrets/groq_api_key.txt
   services:
     api:
       environment:
         GROQ_API_KEY_FILE: /run/secrets/groq_api_key
       secrets:
         - groq_api_key
   ```

   پوشه‌ی `secrets/` در `.gitignore` و `.dockerignore` قرار دارد.

> فایل `.env` را هرگز Commit یا منتشر نکنید. در صورت لو رفتن کلید، آن را در پنل سرویس‌دهنده باطل و کلید جدید بسازید.

## ۴. اجرا

```bash
# ساخت ایمیج و اجرای همه سرویس‌ها
docker compose up -d --build

# مشاهده وضعیت و سلامت
docker compose ps

# مشاهده لاگ‌ها
docker compose logs -f api
docker compose logs -f qdrant
```

- رابط کاربری: <http://localhost:8000>
- مستندات API: <http://localhost:8000/docs>
- سلامت سرویس: <http://localhost:8000/health>
- داشبورد Qdrant (فقط از خود سیستم): <http://localhost:6333/dashboard>

**نکته‌ی اولین اجرا:** مدل `BAAI/bge-m3` (حدود ۲.۳ گیگابایت) در اولین راه‌اندازی دانلود می‌شود و در حجم `hf_cache` ذخیره می‌ماند. به همین دلیل `start_period` سلامت API برابر ۱۸۰ ثانیه است؛ اجرای بعدی سریع‌تر است (در آزمایش ما حدود ۴۰ ثانیه). در ایمیج `HF_HUB_DISABLE_XET=1` تنظیم شده تا دانلود از CDN معمولی Hugging Face انجام شود؛ در شبکه‌های ناپایدار این حالت پایدارتر است. اگر دانلود قطع شد، فقط کانتینر `api` را دوباره اجرا کنید؛ فایل‌های نیمه‌دانلودشده از سر گرفته می‌شوند.

## ۵. ذخیره‌سازی پایدار (Persistent Storage)

| داده | محل ذخیره | نوع |
| --- | --- | --- |
| پایگاه برداری Qdrant | `/qdrant/storage` در کانتینر | حجم نام‌دار `qdrant_data` |
| کش مدل Hugging Face | `/app/.cache/huggingface` | حجم نام‌دار `hf_cache` |
| قیمت‌های بازار (`gold_prices.csv`، `market_data.csv`) | `./data/processed` روی میزبان | Bind Mount |

در اولین اجرا، سرویس یک‌باره‌ی `qdrant-init` با اسکریپت `scripts/seed_qdrant.py` نقاط پایگاه محلی `data/processed/qdrant_db` را داخل Qdrant سرور کپی می‌کند (در این پروژه ۱۳۸۲ نقطه). اگر حجم از قبل داده داشته باشد، این کار تکرار نمی‌شود. اگر پوشه‌ی محلی وجود نداشته باشد، کالکشن خالی ساخته می‌شود و باید دوباره Indexing انجام شود.

## ۶. Health Check

- **API:** درخواست `GET /health` با `curl`. پاسخ ۲۰۰ یعنی FastAPI پاسخ می‌دهد. اگر `status` برابر `degraded` باشد، API بالاست ولی Snapshot قیمت‌ها کهنه یا ناموجود است یا سرویس قیمت مشکل دارد.
- **Qdrant:** برقراری اتصال TCP به پورت 6333.
- `api` فقط بعد از `healthy` شدن Qdrant و موفقیت `qdrant-init` اجرا می‌شود.

```bash
docker inspect --format '{{.State.Health.Status}}' zarvan-api
docker inspect --format '{{.State.Health.Status}}' zarvan-qdrant
```

## ۷. آزمایش قطع و وصل سرویس‌های خارجی

۱. **قطع Qdrant:**

```bash
docker compose stop qdrant
curl http://localhost:8000/health
# درخواست به /api/v1/chat باید خطای کنترل‌شده بدهد، نه کرش کل سرویس
docker compose start qdrant
```

۲. **قطع اینترنت / سرویس‌های LLM:** اتصال اینترنت را قطع کنید یا کلید را موقتاً نامعتبر کنید. انتظار: پاسخ خطا یا پیام جایگزین از سمت API، و برگشت به حالت عادی بعد از وصل شدن. `/health` باید همچنان پاسخ دهد.

۳. **قطع Divar MCP:** مقدار `DIVAR_MCP_URL` را به یک آدرس در دسترس‌ناپذیر تغییر دهید و `/api/v1/divar-search` را صدا بزنید. بعد از برگرداندن مقدار، سرویس باید بدون Restart کار کند.

۴. **سرور را دوباره راه‌اندازی کنید (`docker compose restart api`) تا مطمئن شوید هیچ Cache یا اتصال شکسته‌ای باقی نمانده است.**

### نتیجه‌ی آزمایش‌های واقعی (۲۰۲۶-۱۲-۳۰)

- `docker compose up -d --build`: ایمیج API ساخته شد (۲.۰۶ گیگابایت) و هر سه سرویس بالا آمدند.
- `qdrant-init`: تعداد ۱۳۸۲ نقطه از پایگاه محلی داخل حجم `qdrant_data` کپی شد. در اجرای دوم پیام `already has 1382 points; skip seed` آمد.
- `GET /health`: کد ۲۰۰ و در حالت عادی `status: ok`. در شروع اولیه تا قبل از Crawl قیمت‌ها `status: degraded` بود و بعد از Crawl به `ok` رسید.
- `POST /api/v1/quote` برای `gold_18k`: داده‌ی تازه از TGJU دریافت شد.
- جست‌وجوی RAG داخل کانتینر با مدل `BAAI/bge-m3` و Qdrant سرور: سه منبع با امتیاز ۰.۷۵، ۰.۷۳۸ و ۰.۷۳۵ برگشت.
- قطع Qdrant با `docker compose stop qdrant`: `/health` و `/api/v1/quote` همچنان ۲۰۰ برگرداندند و API از کار نیفتاد؛ بعد از `docker compose start qdrant` همه چیز به حالت عادی برگشت.
- `docker compose down` و سپس `up -d`: داده‌ی Qdrant و مدل Cache‌شده حفظ شدند و API بعد از ۳۸ ثانیه `healthy` شد.
- آزمایش با کلیدهای نامعتبر LLM: API کرش نکرد و پاسخ ۲۰۰ داد (Router به مسیر جایگزین برگشت). مسیر کامل RAG با کلید واقعی Groq/Gemini در این آزمایش بررسی نشد.

## ۸. محدودیت‌ها در Docker

- در این ایمیج **فقط FastAPI و Qdrant** کانتینری شده‌اند. سرویس Gmail MCP به Node.js و فایل‌های اعتبارنامه‌ی OAuth نیاز دارد و در ایمیج نیست؛ بنابراین ساخت پیش‌نویس Gmail در Docker خطای کنترل‌شده برمی‌گرداند. برای فعال کردن آن باید Node.js و پوشه‌ی `external/Gmail-MCP-Server` را به ایمیج اضافه و اعتبارنامه‌ها را با Volume یا Secret تزریق کرد.
- ابزارهای Ingestion و Benchmark (مثل Playwright، Tesseract و OCR) در `requirements-docker.txt` نیستند و باید روی میزبان اجرا شوند.
- فقط یک Worker اجرا می‌شود؛ چون Cache و توکن‌های تأیید ایمیل در حافظه‌ی همین پروسه‌اند.
- پوشه‌ی `data/processed` روی میزبان Bind Mount است؛ پس کانتینر به نوشتن در آن نیاز دارد. اگر روی لینوکس با خطای دسترسی مواجه شدید، مالکیت پوشه را برای کاربر کانتینر تنظیم کنید.

## ۹. دستورهای پرکاربرد

```bash
# توقف و حذف کانتینرها (داده‌ها می‌مانند)
docker compose down

# حذف کامل داده‌های Qdrant و کش مدل (اجرای از صفر)
docker compose down -v

# اجرای مجدد فقط سرویس API
docker compose up -d --build --force-recreate api

# بررسی لاگ Qdrant و Seed
docker compose logs qdrant qdrant-init
```

## ۱۰. عیب‌یابی

| مشکل | علت احتمالی | راه حل |
| --- | --- | --- |
| `api` بالا نمی‌آید | `GEMINI_API_KEY` یا `GROQ_API_KEY` خالی است | `.env` را کامل کنید و `docker compose up -d` بزنید |
| `status: degraded` در `/health` | Snapshot قیمت کهنه یا ناموجود است | اتصال اینترنت و لاگ `rate_service` را بررسی کنید |
| پاسخ‌های RAG بدون منبع | کالکشن خالی است | `docker compose logs qdrant-init` و سپس ایندکس مجدد |
| ساخت ایمیج کند یا حافظه کم | نصب PyTorch و دانلود مدل | فضای دیسک و رم را بررسی کنید |

</div>
