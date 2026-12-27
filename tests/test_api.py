from types import SimpleNamespace
from fastapi.testclient import TestClient

from src.api.main import create_app


class FakeToolAgent:
    def __init__(self):
        self.calls = []

    def executor(self, name, args):
        self.calls.append((name, args))
        if name == "get_latest_quote":
            return {"status": "ok", "quote": {"name": "طلای ۱۸ عیار", "price": "100", "is_stale": False}}
        if name == "calculate_market_value":
            return {"status": "ok", "calculation": {"total_value": "200"}}
        return {"status": "ok"}

    def run(self, message, trace_id=None, confirm=None):
        accepted = confirm("preview") if confirm else False
        return "[منبع: Gmail] پیش‌نویس ساخته شد؛ ایمیل ارسال نشده است." if accepted else "پیش‌نویس ساخته نشد."


class FakeAssistant:
    def __init__(self):
        self.tool_agent = FakeToolAgent()

    def process(self, message, tool_confirm=None):
        return SimpleNamespace(
            answer=f"پاسخ: {message}",
            route="rag",
            trace_id="trace-test",
            total_latency_ms=12.5,
            stage_latencies_ms={"router_ms": 1.2},
            retrieved_sources=[{"citation": "C1", "source_title": "سند آزمایشی"}],
            cited_sources=[],
            unknown_citations=[],
            usage=None,
            finish_reason="stop",
        )


class FakeApplication:
    def __init__(self):
        self.assistant = FakeAssistant()

    def close(self):
        pass


def make_client(monkeypatch):
    from src.api import main
    monkeypatch.setattr(main.rate_service, "get_rate_service_health", lambda: {"status": "ok", "markets": {}})
    app = create_app(application=FakeApplication())
    return TestClient(app)


def test_health(monkeypatch):
    client = make_client(monkeypatch)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post("/api/v1/chat", json={"message": "سلام"})
    assert response.status_code == 200
    assert response.json()["route"] == "rag"
    assert response.json()["answer"] == "پاسخ: سلام"


def test_chat_rejects_empty_message(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post("/api/v1/chat", json={"message": "  "})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_quote(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post("/api/v1/quote", json={"asset": "gold_18k", "market": "gold"})
    assert response.status_code == 200
    assert response.json()["data"]["status"] == "ok"


def test_calculate(monkeypatch):
    client = make_client(monkeypatch)
    response = client.post("/api/v1/calculate", json={
        "asset": "gold_18k", "quantity": "2", "market": "gold"
    })
    assert response.status_code == 200
    assert response.json()["data"]["calculation"]["total_value"] == "200"


def test_email_preview_then_confirmation(monkeypatch):
    client = make_client(monkeypatch)
    preview = client.post("/api/v1/email-draft", json={
        "message": "برای test@example.com پیش‌نویس ایمیل بساز",
        "confirmed": False,
    })
    assert preview.status_code == 200
    assert preview.json()["created"] is False
    assert preview.json()["preview"] == "preview"
    confirmed = client.post("/api/v1/email-draft", json={
        "message": "برای test@example.com پیش‌نویس ایمیل بساز",
        "confirmed": True,
        "approved_preview": "preview",
        "confirmation_token": preview.json()["confirmation_token"],
    })
    assert confirmed.status_code == 200
    assert confirmed.json()["created"] is True
    assert confirmed.json()["email_sent"] is False
    replay = client.post("/api/v1/email-draft", json={
        "message": "برای test@example.com پیش‌نویس ایمیل بساز",
        "confirmed": True,
        "approved_preview": "preview",
        "confirmation_token": preview.json()["confirmation_token"],
    })
    assert replay.status_code == 409


def test_email_confirmation_token_binds_preview(monkeypatch):
    client = make_client(monkeypatch)
    preview = client.post("/api/v1/email-draft", json={
        "message": "برای test@example.com پیش‌نویس ایمیل بساز",
        "confirmed": False,
    }).json()
    response = client.post("/api/v1/email-draft", json={
        "message": "برای test@example.com پیش‌نویس ایمیل بساز",
        "confirmed": True,
        "approved_preview": "not the approved preview",
        "confirmation_token": preview["confirmation_token"],
    })
    assert response.status_code == 409


def test_browser_chat_and_openapi_are_served(monkeypatch):
    client = make_client(monkeypatch)
    page = client.get("/")
    schema = client.get("/openapi.json")
    assert page.status_code == 200
    assert "Zarvan AI" in page.text
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert "/api/v1/chat" in paths
    assert "/api/v1/email-draft" in paths
    assert "/api/v1/divar/search" in paths
