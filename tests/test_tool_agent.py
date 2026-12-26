import json
from types import SimpleNamespace as NS
import pytest
from src import tool_agent
from src.mcp.external import redact


class FakeLLM:
    def __init__(self, name, args):
        call = NS(function=NS(name=name, arguments=json.dumps(args, ensure_ascii=False)))
        message = NS(tool_calls=[call], content=None)
        self.chat = NS(completions=NS(create=lambda **_: NS(choices=[NS(message=message)])))


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(tool_agent, "TRACE_PATH", tmp_path / "trace.jsonl")
    monkeypatch.setenv("GMAIL_ALLOWED_RECIPIENTS", "test@example.com")


def run(name, args, message, confirm=True, result=None):
    executed = []

    def executor(n, a):
        executed.append((n, a))
        return result or {"status": "ok", "source": "Gmail", "sent": False, "draft_id": "r1"}

    agent = tool_agent.ToolAgent(FakeLLM(name, args), "fake", executor, lambda _: confirm)
    return agent.run(message), executed


DRAFT = {"to": ["test@example.com"], "subject": "آزمایش", "body": "سلام"}
MESSAGE = "یک پیش‌نویس ایمیل برای test@example.com بساز"


def test_draft_after_confirmation():
    answer, executed = run("create_gmail_draft", DRAFT, MESSAGE)
    assert len(executed) == 1
    assert "ارسال نشده" in answer


def test_gold_price_is_added_by_host():
    quote = {"status": "ok", "quote": {"name": "طلا", "price": "1000", "source": "TGJU",
                                       "retrieved_at": "t", "is_stale": False}}
    drafts = []

    def executor(name, args):
        if name == "get_latest_quote":
            return quote
        drafts.append(args)
        return {"status": "ok", "draft_id": "r1"}

    agent = tool_agent.ToolAgent(FakeLLM("create_gmail_draft", DRAFT), "fake",
                                 executor, lambda _: True)
    agent.run(MESSAGE + " درباره قیمت طلا")
    assert "1,000 ریال" in drafts[0]["body"]


@pytest.mark.parametrize("args,message,confirm", [
    (DRAFT, MESSAGE, False),                                    # بدون تأیید
    (DRAFT, "قیمت طلا چنده؟", True),                            # بدون درخواست صریح
    ({**DRAFT, "to": ["x@evil.com"]}, MESSAGE, True),           # گیرنده ساختگی
    ({**DRAFT, "attachments": [".env"]}, MESSAGE, True),        # فیلد اضافه
])
def test_draft_blocked(args, message, confirm):
    assert run("create_gmail_draft", args, message, confirm)[1] == []


def test_unknown_tool_is_not_executed():
    assert run("send_email", DRAFT, MESSAGE)[1] == []


def test_city_must_come_from_user():
    args = {"city": "تهران", "category": "gold"}
    assert run("search_divar_ads", args, "آگهی انگشتر طلا پیدا کن")[1] == []


def test_divar_answer_is_labelled():
    result = {"status": "ok", "retrieved_at": "t", "warnings": [],
              "ads": [{"title": "انگشتر", "seller_asking_price_toman": 5000000,
                       "url": "https://divar.ir/v/abc"}]}
    answer, executed = run("search_divar_ads", {"city": "تهران", "category": "gold"},
                           "آگهی طلا در تهران پیدا کن", result=result)
    assert executed and "قیمت درخواستی فروشنده" in answer
    assert "نه قیمت رسمی" in answer


@pytest.mark.parametrize("text", ["09121234567", "۰۹۱۲ ۱۲۳ ۴۵۶۷", "+98-912-123-4567", "02188776655"])
def test_phone_is_redacted(text):
    assert redact(f"تماس {text}") == "تماس [شماره حذف شد]"