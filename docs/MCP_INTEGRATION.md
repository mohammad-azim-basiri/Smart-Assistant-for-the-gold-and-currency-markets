# اتصال MCP در Zarvan AI

## ۱. معماری

```mermaid
flowchart TD
    U[کاربر] --> A[assistant.py + Router]
    A -->|rag| R[Retriever و Generator]
    A -->|rate / calculation / divar / email| T[tool_agent.py]
    T --> Z[src/mcp/server.py - قیمت و محاسبه]
    T --> D[Divar MCP]
    T --> G[Gmail MCP]
```

| سرور | منبع | روش اتصال | ابزار مورد استفاده |
|---|---|---|---|
| Zarvan Market MCP | کد خود پروژه | stdio | `get_latest_quote`، `calculate_market_value` |
| Divar MCP | github.com/mmdju/divar-mcp | HTTP (سرور عمومی) یا stdio محلی | `search_ads`، `divar_suggest` |
| Gmail MCP | github.com/GongRzhe/Gmail-MCP-Server | stdio | فقط `draft_email` |

مدل ابزارهای سرورهای بیرونی را مستقیم نمی‌بیند. من چهار ابزار با Schema محدود تعریف کرده‌ام: `get_latest_quote`، `calculate_market_value`، `search_divar_ads` و `create_gmail_draft`. Schemaهای آن‌ها در `schemas/mcp/` است.

## ۲. تنظیمات

| متغیر `.env` | کاربرد |
|---|---|
| `GROQ_API_KEY` | کلید مدل |
| `GROQ_AGENT_MODEL` | مدل انتخاب ابزار (پیش‌فرض `openai/gpt-oss-120b`) |
| `DIVAR_MCP_URL` / `DIVAR_MCP_PATH` | اختیاری؛ آدرس یا مسیر محلی Divar MCP |
| `GMAIL_MCP_PATH` | اختیاری؛ پیش‌فرض `external/Gmail-MCP-Server/dist/index.js` |
| `GMAIL_ALLOWED_RECIPIENTS` | حساب‌های آزمایشی تأییدشده |

**دسترسی Gmail:** دسترسی‌های پیش‌فرض سرور (`gmail.modify` و `gmail.settings.basic`) را با `gmail.compose` جایگزین کردم. گوگل دسترسی «فقط Draft» ندارد و `compose` اجازه ارسال هم می‌دهد؛ بنابراین محدودیت «عدم ارسال» در کد اعمال می‌شود و فقط `draft_email` فراخوانی می‌شود.

## ۳. جست‌وجوی دیوار

- دسته‌بندی طلا: `jewelry` به‌همراه کلمه «طلا». دسته‌های دیگر: `coin`، `watch`، `antique`.
- شهر اجباری است و باید در پیام کاربر آمده باشد. محله با `divar_suggest` به شناسه تبدیل می‌شود و اگر مبهم باشد از کاربر پرسیده می‌شود.
- از هر آگهی فقط عنوان، قیمت درخواستی فروشنده و URL نگه داشته می‌شود و زمان بازیابی ثبت می‌شود.
- تعداد نتایج پیش‌فرض ۵ و حداکثر ۱۰ است.

## ۴. چرخه Tool Calling

1. دریافت درخواست و تعیین مسیر توسط Router.
2. پیشنهاد نام ابزار و آرگومان‌ها توسط مدل. در درخواست ایمیل فقط ابزار Draft در اختیار مدل است.
3. اعتبارسنجی نام ابزار.
4. اعتبارسنجی Schema.
5. بررسی مجوز و Intent.
6. در ساخت Draft: افزودن قیمت طلا توسط Host (در صورت نیاز)، نمایش متن و گرفتن تأیید.
7. اجرای ابزار و دریافت نتیجه ساخت‌یافته.
8. تولید پاسخ با قالب ثابت و برچسب منبع.
9. ثبت Trace در `logs/tool-traces.jsonl`.

## ۵. محدودیت‌های امنیتی

| محدودیت | روش اعمال |
|---|---|
| عدم نمایش شماره تلفن | فقط فیلدهای مجاز نگه داشته می‌شود و شماره از عنوان حذف می‌شود |
| عدم تماس، مذاکره، خرید و معامله | هیچ ابزاری برای این کارها وجود ندارد |
| عدم اجرای آرگومان نامعتبر | JSON Schema با `additionalProperties: false` |
| عدم اعتماد به متن LLM به‌عنوان مجوز | مجوز از پیام کاربر، فهرست مجاز و تأیید صریح گرفته می‌شود |
| قیمت آگهی قیمت رسمی نیست | برچسب «قیمت درخواستی فروشنده» و هشدار ثابت |

## ۶. مدیریت خطا

| وضعیت | رفتار |
|---|---|
| نتیجه خالی دیوار | پیشنهاد تغییر شهر، عبارت یا بازه قیمت |
| خطای سرویس | پیام خطا و ثبت در Trace |
| قیمت قدیمی | استعلام با هشدار؛ محاسبه انجام نمی‌شود |
| اطلاعات ناقص یا مبهم | پرسیدن از کاربر |

## ۷. اجرا و تست

```
python -m src.app
python -m src.tool_agent
python -m pytest tests/test_tool_agent.py tests/test_mcp_server.py -v
```
