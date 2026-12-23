import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

MODEL = "openai/gpt-oss-120b"
PROMPT = """پرسش کاربر درباره بازار طلا و ارز را برای بازیابی اطلاعات از اسناد بازنویسی کن.

قوانین:
- معنای اصلی، هدف و نیت پرسش را دقیقاً حفظ کن.
- به پرسش پاسخ نده و هیچ توضیحی ارائه نکن.
- هیچ اطلاعات، عدد، تاریخ، نام، شرط یا فرض جدیدی اضافه نکن.
- تمام اعداد، درصدها، واحدها، عیارها، نام دارایی‌ها و محدوده‌های زمانی را حفظ کن.
- نفی‌ها، شروط، مقایسه‌ها و روابط میان مفاهیم را تغییر نده.
- عبارت‌های محاوره‌ای را در صورت نیاز به شکل رسمی تبدیل کن.
- فقط در صورت وجود معادل مستقیم، از اصطلاح تخصصی استفاده کن.
- اگر پرسش از ابتدا واضح و تخصصی است، آن را بی‌دلیل تغییر نده.
- خروجی باید فقط یک خط شامل پرسش بازنویسی‌شده باشد."""

class QueryRewriter:
    def __init__(self, cache_path: Path = ROOT / "results/phase4_retrieval/rewrites.json"):
        self.client = Groq(api_key=os.environ["GROQ_API_KEY"], max_retries=5)
        self.path = cache_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = (json.loads(self.path.read_text(encoding="utf-8"))
                      if self.path.exists() else {})

    def rewrite(self, query: str) -> dict:
        key = hashlib.sha256(f"{MODEL}|{PROMPT}|{query}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]

        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": PROMPT},
                      {"role": "user", "content": query}],
            temperature=0,
            reasoning_effort="low",
            max_completion_tokens=1024,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"Empty rewrite for: {query}")

        item = {
            "original": query,
            "rewritten": text,
            "latency_ms": (time.perf_counter() - start) * 1000,
            "total_tokens": response.usage.total_tokens,
        }
        self.cache[key] = item
        self.path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        return item