"""چرخه Tool Calling.

مدل فقط ابزار و آرگومان‌ها را «پیشنهاد» می‌دهد؛ اجازه اجرا را Host صادر می‌کند.
اجرای تکی:  python -m src.tool_agent
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from jsonschema import Draft202012Validator

from src.mcp import external
from src.mcp.client import ZarvanMCPClient
from src.mcp.external import normalize, redact

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = PROJECT_ROOT / "logs" / "tool-traces.jsonl"
load_dotenv(PROJECT_ROOT / ".env")


# ---------------------------- Schema ----------------------------

def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties,
            "required": required, "additionalProperties": False}


_STR = {"type": "string", "minLength": 1, "maxLength": 100}
_MARKET = {"type": "string", "enum": ["gold", "currency"]}
_PRICE = {"type": "integer", "minimum": 0}

TOOLS = {
    "get_latest_quote": (
        "Latest market price of ANY gold, coin, silver, metal or currency item "
        "listed on TGJU. asset: gold_18k, gold_24k, usd, eur, or otherwise the "
        "Persian item name from the user's message without the word قیمت "
        "(e.g. نقره, سکه امامی, ربع سکه, درهم امارات). Omit market if unsure.",
        _schema({"asset": _STR, "market": _MARKET}, ["asset"]),
    ),
    "calculate_market_value": (
        "Value of a quantity of an asset (grams or currency units).",
        _schema({"asset": _STR,
                 "quantity": {"type": "string", "description": "Positive number as a string"},
                 "market": _MARKET}, ["asset", "quantity"]),
    ),
    "search_divar_ads": (
        "Search Divar ads. category: gold, coin, watch, antique. "
        "Prices are in Toman. city must be copied from the user's message.",
        _schema({"city": _STR, "district": _STR, "query": _STR,
                 "category": {"type": "string", "enum": list(external.CATEGORIES)},
                 "min_price_toman": _PRICE, "max_price_toman": _PRICE,
                 "limit": {"type": "integer", "minimum": 1, "maximum": 10}},
                ["city", "category"]),
    ),
    "create_gmail_draft": (
        "Create (never send) a Gmail draft. Use only email addresses the user wrote.",
        _schema({"to": {"type": "array", "items": _STR, "minItems": 1, "maxItems": 3},
                 "subject": _STR,
                 "body": {"type": "string", "minLength": 1, "maxLength": 3000}},
                ["to", "subject", "body"]),
    ),
}

SYSTEM_PROMPT = """You select tools for a Persian gold and currency assistant.
Call at most ONE tool. Never invent a city, quantity, asset or email address:
if required information is missing or the request is ambiguous, do not call a
tool; ask one short question in Persian instead.
If the message asks for the value of a quantity (e.g. قیمت ۵ گرم طلا, دو ربع سکه),
ALWAYS call calculate_market_value with that quantity. For any other price
question, ALWAYS call get_latest_quote. Do this even for an item you do not
know or a general name such as نقره or سکه. If the user says طلا without a
karat, use gold_18k. Never answer yourself that a
price is unavailable; the tool decides that.
You cannot send email, contact sellers, buy, sell or make payments."""


# ---------------------------- بررسی‌های Host ----------------------------

EMAIL_WORDS = ("ایمیل", "email", "جیمیل", "gmail", "پیش نویس", "پیشنویس", "draft")


def is_email_request(message: str) -> bool:
    return any(w in normalize(message) for w in EMAIL_WORDS)


def check_intent(name: str, args: dict, message: str) -> str | None:
    """دلیل رد درخواست را برمی‌گرداند؛ None یعنی مجاز است."""
    text = normalize(message)

    if name == "search_divar_ads":
        words = ("دیوار", "آگهی", "اگهی", "پیدا", "جستجو", "جست وجو", "بگرد", "divar")
        if not any(w in text for w in words):
            return "درخواست صریحی برای جست‌وجوی آگهی دیده نشد."
        if normalize(args["city"]) not in text:
            return "لطفاً شهر مورد نظر را بنویسید."
        if args.get("district") and normalize(args["district"]) not in text:
            return "لطفاً محله مورد نظر را دقیق بنویسید."
        low, high = args.get("min_price_toman"), args.get("max_price_toman")
        if low is not None and high is not None and low > high:
            return "حداقل قیمت نمی‌تواند از حداکثر قیمت بیشتر باشد."

    if name == "create_gmail_draft":
        if not is_email_request(message):
            return "درخواست صریحی برای ساخت پیش‌نویس ایمیل دیده نشد."
        allowed = {a.strip().casefold() for a in
                   os.getenv("GMAIL_ALLOWED_RECIPIENTS", "").split(",") if a.strip()}
        for address in args["to"]:
            if address.casefold() not in text:
                return "نشانی گیرنده باید در پیام خود شما نوشته شده باشد."
            if address.casefold() not in allowed:
                return "این نشانی در فهرست حساب‌های آزمایشی تأییدشده نیست."

    return None


_QUANTITY = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*(کیلوگرم|کیلو|گرم|عدد|تا|دلار|یورو|درهم|پوند|"
    r"ربع سکه|نیم سکه|سکه)(?![آ-ی])"
)
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")


def find_quantity(message: str) -> str | None:
    """مقدار صریح در پیام (مثلاً «۵ گرم»)؛ کیلو به گرم تبدیل می‌شود."""
    text = message.translate(_DIGITS).replace("\u200c", " ")
    matches = _QUANTITY.findall(text)
    if len(matches) != 1:
        return None
    number, unit = matches[0]
    if unit.startswith("کیلو"):
        return format(float(number) * 1000, "g")
    return number


_OUNCE = re.compile(r"(?<![آ-ی])(?:انس|اونس)(?![آ-ی])")


def asks_ounce(message: str) -> bool:
    return bool(_OUNCE.search(message.replace("\u200c", " ")))


def is_wrong_substitute(message: str, result: dict) -> bool:
    """کاربر انس خواسته ولی قیمت قلم دیگری برگشته است."""
    item = result.get("quote") or result.get("calculation") or {}
    found = item.get("name") or item.get("asset_name")
    return bool(found) and asks_ounce(message) and not asks_ounce(found)


_COUNT = re.compile(r"\d|(?<![آ-ی])(?:یک|دو|سه|چهار|پنج|شش|هفت|هشت|ده)\s*(?:تا|آگهی|اگهی|مورد)")


def fix_tool_choice(name: str, args: dict, message: str) -> tuple[str, dict]:
    """Host اشتباه‌های رایج مدل را در سؤال‌های محاسباتی اصلاح می‌کند."""
    # اگر کاربر تعداد آگهی را نگفته، مدل حق ندارد آن را خودش تعیین کند
    if name == "search_divar_ads" and not _COUNT.search(normalize(message)):
        args = {**args, "limit": 5}
    if name not in ("get_latest_quote", "calculate_market_value"):
        return name, args
    text = normalize(message).translate(_DIGITS)
    # انس هرگز نباید با طلای ۱۸ یا ۲۴ عیار جایگزین شود
    if asks_ounce(message):
        asset = "انس نقره" if "نقره" in text else "انس"
        args = {k: v for k, v in args.items() if k != "market"} | {"asset": asset}
    # «طلا» بدون ذکر عیار یعنی طلای ۱۸ عیار
    if (args.get("asset") == "gold_24k" and "طلا" in text
            and not re.search(r"(?<!\d)24(?!\d)", text)):
        args = {**args, "asset": "gold_18k"}
    quantity = find_quantity(message)
    if quantity:
        name, args = "calculate_market_value", {**args, "quantity": quantity}
    return name, args


def ask_confirmation(preview: str) -> bool:
    print(preview)
    answer = input("این پیش‌نویس ساخته شود؟ (بله/خیر): ")
    return answer.strip().casefold() in ("بله", "yes")


# ---------------------------- اجرا ----------------------------

async def _call_zarvan(name: str, args: dict) -> dict:
    async with ZarvanMCPClient() as client:
        result = await client.call_tool(name, args)
    if result["is_error"] or result["structured_content"] is None:
        return {"status": "error", "message": " ".join(result["content"])}
    return result["structured_content"]


def execute_tool(name: str, args: dict) -> dict:
    if name == "search_divar_ads":
        return asyncio.run(external.search_divar(args))
    if name == "create_gmail_draft":
        return asyncio.run(external.create_gmail_draft(args))
    return asyncio.run(_call_zarvan(name, args))


# ------------------- پاسخ با برچسب منبع (بدون LLM) -------------------

def _money(value: str, currency: str) -> str:
    number = float(value)
    text = f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return f"{text} {'دلار' if currency == 'USD' else 'ریال'}"


def format_answer(name: str, result: dict) -> str:
    status = result.get("status")

    if status == "clarification":
        return result["message"]

    if name == "search_divar_ads":
        if status == "error":
            return f"[منبع: دیوار] جست‌وجو ناموفق بود: {result.get('message')}"
        note = " | از حافظه موقت" if (result.get("cache") or {}).get("hit") else ""
        lines = [f"[منبع: دیوار | زمان بازیابی: {result['retrieved_at']}{note}]"]
        if status == "empty":
            lines.append("آگهی‌ای پیدا نشد. شهر، عبارت یا بازه قیمت را تغییر دهید.")
        for i, ad in enumerate(result["ads"], 1):
            price = ad["seller_asking_price_toman"]
            price = f"{price:,} تومان" if price is not None else "توافقی یا اعلام‌نشده"
            lines.append(f"{i}. {ad['title']}\n   قیمت درخواستی فروشنده: {price}\n   {ad['url']}")
        lines += result["warnings"]
        lines.append("توجه: این قیمت‌ها نظر فروشندگان است، نه قیمت رسمی بازار.")
        return "\n".join(lines)

    if name == "create_gmail_draft":
        if status != "ok":
            return f"[منبع: Gmail] پیش‌نویس ساخته نشد: {result.get('message')}"
        return (f"[منبع: Gmail] پیش‌نویس ساخته شد (شناسه: {result['draft_id']}). "
                "ایمیل ارسال نشده است.")

    if status == "stale_quote":
        return f"[منبع: TGJU] {result.get('message')}"
    if status not in ("ok", "stale"):
        return result.get("message") or "دریافت اطلاعات ناموفق بود."

    if name == "get_latest_quote":
        q = result["quote"]
        answer = f"{q['name']}: {_money(q['price'], q.get('currency', 'IRR'))}"
        for other in q.get("related", []):
            answer += f"\n{other['name']}: {_money(other['price'], other['currency'])}"
        meta = q
    else:
        c, meta = result["calculation"], result["quote_metadata"]
        currency = c.get("currency", "IRR")
        unit = {"gram": "گرم", "coin": "عدد"}.get(c.get("unit"), "واحد")
        answer = f"ارزش {c['quantity']} {unit} {c['asset_name']}: {_money(c['total_value'], currency)}"
        if c.get("unit_price"):
            answer += f"\nقیمت هر {unit}: {_money(c['unit_price'], currency)}"
        answer += f"\n{result['disclaimer']}"
    if meta.get("is_stale"):
        answer += "\nهشدار: این داده قدیمی است."
    cache = result.get("cache") or {}
    note = " | از حافظه موقت" if cache.get("hit") else ""
    return f"{answer}\n[منبع: {meta['source']} | زمان بازیابی: {meta['retrieved_at']}{note}]"


# ---------------------------- Agent ----------------------------

class ToolAgent:

    def __init__(self, client=None, model: str | None = None,
                 executor=execute_tool, confirm=ask_confirmation):
        self.client = client or Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=45.0)
        self.model = model or os.getenv("GROQ_AGENT_MODEL", "openai/gpt-oss-120b")
        self.executor = executor
        self.confirm = confirm

    def _ask_model(self, message: str):
        tools = [{"type": "function", "function":
                  {"name": n, "description": d, "parameters": s}}
                 for n, (d, s) in TOOLS.items()]
        system = SYSTEM_PROMPT
        # در درخواست ایمیل فقط ابزار Draft در اختیار مدل است
        if is_email_request(message):
            tools = [t for t in tools if t["function"]["name"] == "create_gmail_draft"]
            system += ("\nWrite the draft in Persian. Do not write any price or number; "
                       "the application appends the verified gold price itself.")
        response = self.client.chat.completions.create(
            model=self.model, temperature=0, tools=tools, tool_choice="auto",
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": message}])
        return response.choices[0].message

    def run(self, message: str, trace_id: str | None = None, confirm=None) -> str:
        started = time.perf_counter()
        trace = {"trace_id": trace_id or str(uuid.uuid4()),
                 "timestamp": datetime.now(timezone.utc).isoformat(),
                 "query": redact(message), "model": self.model, "checks": {}}
        try:
            answer = self._cycle(message, trace, confirm=confirm)
        except Exception as exc:
            trace.update(status="error", error=redact(f"{type(exc).__name__}: {exc}"))
            answer = "اجرای درخواست با خطا مواجه شد. لطفاً دوباره تلاش کنید."
        trace["answer"] = answer
        trace["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TRACE_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
        return answer

    def _cycle(self, message: str, trace: dict, confirm=None) -> str:
        reply = self._ask_model(message)
        calls = reply.tool_calls or []

        if len(calls) != 1:
            trace["status"] = "clarification"
            if calls:
                return "لطفاً در هر پیام فقط یک کار را درخواست کنید."
            # متن مدل فقط نمایش داده می‌شود و هیچ چیزی را اجرا نمی‌کند
            return redact(reply.content or "لطفاً درخواست خود را دقیق‌تر بنویسید.")

        name = calls[0].function.name
        raw_args = calls[0].function.arguments
        trace.update(tool=name, raw_arguments=redact(raw_args))

        def reject(stage: str, answer: str) -> str:
            trace["checks"][stage] = False
            trace["status"] = "rejected"
            return answer

        # 1. نام ابزار
        if name not in TOOLS:
            return reject("tool_name", "این ابزار مجاز نیست.")
        trace["checks"]["tool_name"] = True

        # 2. Schema
        try:
            args = json.loads(raw_args or "{}")
        except json.JSONDecodeError:
            return reject("schema", "ورودی ابزار نامعتبر بود. درخواست را دقیق‌تر بنویسید.")
        errors = [e.message for e in Draft202012Validator(TOOLS[name][1]).iter_errors(args)]
        if errors:
            trace["schema_errors"] = errors
            return reject("schema", "اطلاعات درخواست کامل یا معتبر نیست. لطفاً دقیق‌تر بنویسید.")
        trace["checks"]["schema"] = True
        name, args = fix_tool_choice(name, args, message)
        trace["tool"] = name

        # 3. مجوز و Intent
        reason = check_intent(name, args, message)
        if reason:
            return reject("intent", reason)
        trace["checks"]["intent"] = True

        # 4. تأیید کاربر (فقط برای ساخت Draft)
        if name == "create_gmail_draft":
            args["subject"], args["body"] = redact(args["subject"]), redact(args["body"])
            # قیمت را Host از سرویس خودمان اضافه می‌کند، نه مدل
            text = normalize(message)
            if "قیمت" in text and "طلا" in text:
                asset = "gold_24k" if re.search(r"24\s*عیار", text) else "gold_18k"
                quote = self.executor("get_latest_quote", {"asset": asset, "market": "gold"})
                trace["quote"] = quote
                if quote.get("status") not in ("ok", "stale"):
                    trace["status"] = "error"
                    return "قیمت طلا دریافت نشد، بنابراین پیش‌نویس ساخته نشد."
                args["body"] += "\n\n" + format_answer("get_latest_quote", quote)
            preview = (f"\nگیرنده: {', '.join(args['to'])}\nموضوع: {args['subject']}"
                       f"\nمتن:\n{args['body']}\n")
            confirmation_handler = confirm if confirm is not None else self.confirm
            confirmed = confirmation_handler(preview) is True
            trace["confirmed"] = confirmed
            if not confirmed:
                trace["status"] = "cancelled"
                return "پیش‌نویس ساخته نشد و ایمیلی هم ارسال نشده است."

        # 5. اجرا و دریافت نتیجه ساخت‌ یافته
        tool_started = time.perf_counter()
        result = self.executor(name, args)
        trace.update(arguments=args, result=result, status=result.get("status"),
                     tool_latency_ms=round((time.perf_counter() - tool_started) * 1000, 2))

        # 6. پاسخ با برچسب منبع
        if name in ("get_latest_quote", "calculate_market_value") and (
                result.get("error_code") == "asset_not_found"
                or is_wrong_substitute(message, result)):
            trace["status"] = "not_found"
            wanted = "انس" if asks_ounce(message) else args["asset"]
            return f"[منبع: TGJU] قیمت «{wanted}» در داده‌های دریافت‌شده موجود نیست."
        return format_answer(name, result)


if __name__ == "__main__":
    agent = ToolAgent()
    while (question := input("\nشما: ").strip()) not in ("exit", "quit", "خروج"):
        if question:
            print(agent.run(question))