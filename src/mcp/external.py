"""اتصال به Divar MCP و Gmail MCP."""
from __future__ import annotations
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from mcp import Client, StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# دسته‌بندی‌های پشتیبانی‌شده: نام داخلی -> (slug دیوار، کلمه‌ای که باید در جست‌وجو باشد)
CATEGORIES = {
    "gold": ("jewelry", "طلا"),
    "coin": ("coin-stamp", "سکه"),
    "watch": ("watches", "ساعت"),
    "antique": ("historical-objects", "عتیقه"),
}

# شماره موبایل یا تلفن ثابت (ارقام فارسی و انگلیسی)
PHONE_RE = re.compile(
    r"(?<!\d)(?:(?:\+|00)?[9۹][8۸][\s\-_.]*|[0۰])?[9۹](?:[\s\-_.]*\d){9}(?!\d)"
    r"|(?<!\d)[0۰][1-8۱-۸]\d[\s\-_.]*\d{8}(?!\d)"
)

# شماره تلفن را از عنوان آگهی حذف می‌کند.
def redact(text: str) -> str:
    return PHONE_RE.sub("[شماره حذف شد]", text or "")


def normalize(text: str) -> str:
    """یکسان‌سازی متن فارسی برای مقایسه."""
    table = str.maketrans("يك۰۱۲۳۴۵۶۷۸۹\u200c", "یک0123456789 ")
    return " ".join((text or "").translate(table).casefold().split())


# ---------------------------- MCP ----------------------------

def divar_server():
    """پیش‌فرض: سرور عمومی. برای اجرای محلی، DIVAR_MCP_PATH را تنظیم کنید."""
    path = os.getenv("DIVAR_MCP_PATH")
    if path:
        return StdioServerParameters(command="node", args=[path])
    return os.getenv("DIVAR_MCP_URL", "https://divar-mcp.mmdju2.workers.dev/mcp")


def gmail_server():
    path = os.getenv("GMAIL_MCP_PATH") or str(
        PROJECT_ROOT / "external" / "Gmail-MCP-Server" / "dist" / "index.js"
    )
    return StdioServerParameters(command="node", args=[path])


def _text(result) -> str:
    return "\n".join(getattr(item, "text", "") for item in result.content)


# ---------------------------- Divar ----------------------------

async def search_divar(args: dict) -> dict:
    slug, keyword = CATEGORIES[args.get("category", "gold")]
    query = args.get("query", "").strip() or keyword
    if keyword not in query:
        query = f"{query} {keyword}"

    request = {"city": args["city"], "category": slug, "query": query,
               "limit": args.get("limit", 5)}
    for key in ("min_price_toman", "max_price_toman"):
        if key in args:
            request[key] = args[key]

    async with Client(divar_server(), read_timeout_seconds=30) as client:
        district = args.get("district")
        if district:
            found = await client.call_tool(
                "divar_suggest", {"query": district, "city": args["city"]})
            if found.is_error:
                return {"status": "error", "message": _text(found)}
            options = json.loads(_text(found)).get("neighbourhoods", [])
            exact = [o for o in options if normalize(o["name"]) == normalize(district)]
            matches = exact or [o for o in options
                                if normalize(district) in normalize(o["name"])]
            if len(matches) != 1:
                names = "، ".join(o["name"] for o in (matches or options))
                return {"status": "clarification",
                        "message": "محله دقیق مشخص نشد. نام محله را دقیق‌تر بنویسید."
                                   + (f" گزینه‌ها: {names}" if names else "")}
            request["districts"] = [str(matches[0]["id"])]

        result = await client.call_tool("search_ads", request)

    if result.is_error:
        return {"status": "error", "message": _text(result)}

    data = json.loads(_text(result))
    retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ads = []
    for item in data.get("items", []):
        url = str(item.get("url", ""))
        if not url.startswith("https://divar.ir/"):
            continue
        # فقط فیلدهای مجاز؛ بقیه پاسخ سرور دور ریخته می‌شود
        price = item.get("price_toman")
        if item.get("price_is_placeholder"):
            price = None
        ads.append({"title": redact(str(item.get("title", ""))),
                    "seller_asking_price_toman": price,
                    "url": url})

    # اگر سرور فیلتری را اعمال نکرده باشد، باید به کاربر گفته شود
    warnings = []
    if data.get("filters_not_applied"):
        warnings.append("این فیلترها اعمال نشدند: "
                        + "، ".join(data["filters_not_applied"]))
    if data.get("city_applied") is False:
        warnings.append("نتایج ممکن است به شهر انتخابی محدود نباشند.")

    return {"status": "ok" if ads else "empty", "source": "Divar",
            "retrieved_at": retrieved_at, "ads": ads, "warnings": warnings}


# ---------------------------- Gmail ----------------------------

async def create_gmail_draft(args: dict) -> dict:
    """فقط draft_email صدا زده می‌شود؛ هیچ مسیری برای ارسال وجود ندارد."""
    async with Client(gmail_server(), read_timeout_seconds=60) as client:
        result = await client.call_tool("draft_email", {
            "to": args["to"], "subject": args["subject"], "body": args["body"]})

    text = _text(result)
    # این سرور خطا را بدون is_error و به شکل متن "Error: ..." برمی‌گرداند
    if result.is_error or "draft created successfully" not in text:
        return {"status": "error", "message": text}
    return {"status": "ok", "source": "Gmail", "sent": False,
            "draft_id": text.rsplit(":", 1)[-1].strip()}