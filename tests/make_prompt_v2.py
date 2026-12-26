import re
from src.rag.query_rewriter import ROOT

ADDITION = """۱۰. اصلاحات نسخه ۲ (در صورت تعارض، بر قواعد قبلی مقدم است)
- اگر پرسش مرجع روشنی ندارد (مانند «قانونش چیه؟» یا «اجرتش چقدر است؟»)، از روی Context موضوع را حدس نزن و پاسخ نده؛ فقط یک سؤال کوتاه بپرس تا موضوع مشخص شود.
- اگر Context پاسخِ خودِ پرسش را ندارد، پاسخ را دقیقاً با این جمله شروع کن: «در منابع بازیابی‌شده اطلاعات کافی برای پاسخ به این پرسش پیدا نشد.» و مطلب مرتبطِ نزدیک را به‌جای پاسخ ارائه نکن.
- پاسخ را کامل و فشرده بنویس، حداکثر حدود ۲۰۰ کلمه، و هیچ جمله یا فهرستی را ناتمام نگذار."""

v1 = (ROOT / "docs/prompts/system-v1.md").read_text(encoding="utf-8")
base = re.search(r"```text\s*(.*?)\s*```", v1, re.DOTALL).group(1)

path = ROOT / "docs/prompts/system-v2.md"
path.parent.mkdir(exist_ok=True)
path.write_text(
    "# System Prompt نسخه ۲\n\n## متن System Prompt\n\n"
    f"```text\n{base}\n\n{ADDITION}\n```\n",
    encoding="utf-8")
print("saved:", path)