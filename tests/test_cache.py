from datetime import datetime, timezone
from types import SimpleNamespace

from src.api import cache as cache_module
from src.api.cache import TTLCache, cache_key
from src.api.cache_policy import CachingExecutor
from src.rag.answer_cache import RagAnswerCache
from tests.test_api import make_client


def test_expiry(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now[0])
    cache = TTLCache()
    cache.set("a", 1, 15)
    assert cache.get("a") == 1
    now[0] += 15
    assert cache.get("a") is None


def test_max_size():
    cache = TTLCache(max_size=2)
    for key in "abc":
        cache.set(key, key, 60)
    assert cache.get("a") is None
    assert cache.get("c") == "c"


def test_key_ignores_order():
    assert cache_key("q", {"a": 1, "b": 2}) == cache_key("q", {"b": 2, "a": 1})


def test_invalidate_and_stats():
    cache = TTLCache()
    cache.set("quote:1", 1, 60)
    cache.set("rag:1", 2, 60)
    assert cache.invalidate("quote") == 1
    assert cache.get("quote:1") is None
    assert cache.get("rag:1") == 2
    assert cache.stats()["namespaces"]["rag"]["hits"] == 1


def fake_executor(results):
    calls = []

    def run(name, args):
        calls.append(name)
        return results.pop(0)

    return run, calls


def quote_result(status="ok"):
    return {"status": status, "quote": {
        "market": "gold", "price": "100",
        "retrieved_at": datetime.now(timezone.utc).isoformat()}}


def test_second_call_is_hit():
    run, calls = fake_executor([quote_result()])
    executor = CachingExecutor(run, TTLCache())
    assert executor("get_latest_quote", {"asset": "usd"})["cache"]["hit"] is False
    assert executor("get_latest_quote", {"asset": "usd"})["cache"]["hit"] is True
    assert len(calls) == 1


def test_errors_and_stale_are_not_cached():
    run, calls = fake_executor([{"status": "error"}, quote_result("stale"), quote_result()])
    executor = CachingExecutor(run, TTLCache())
    for _ in range(3):
        assert executor("get_latest_quote", {"asset": "usd"})["cache"]["hit"] is False
    assert len(calls) == 3


def test_gmail_is_never_cached():
    run, calls = fake_executor([{"status": "ok"}, {"status": "ok"}])
    executor = CachingExecutor(run, TTLCache())
    executor("create_gmail_draft", {})
    executor("create_gmail_draft", {})
    assert len(calls) == 2


def test_rag_cache_only_keeps_good_answers():
    rag = RagAnswerCache(TTLCache(), {"model": "m"})
    good = SimpleNamespace(answer="a [C1]", retrieved_sources=[], cited_sources=[{}],
                           unknown_citations=[], finish_reason="stop")
    cut = SimpleNamespace(**{**vars(good), "finish_reason": "length"})
    rag.set("سوال دوم", cut)
    assert rag.get("سوال دوم") is None
    rag.set("عيار چیست؟", good)
    assert rag.get("عیار چیست")["answer"] == "a [C1]"


def test_second_quote_is_cached(monkeypatch):
    client = make_client(monkeypatch)
    agent = client.app.state.application.assistant.tool_agent
    fake = agent.executor
    agent.executor = CachingExecutor(fake, client.app.state.cache)
    body = {"asset": "gold_18k", "market": "gold"}
    assert client.post("/api/v1/quote", json=body).json()["cached"] is False
    assert client.post("/api/v1/quote", json=body).json()["cached"] is True
    assert len(agent.executor.executor.__self__.calls) == 1