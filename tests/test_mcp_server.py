from unittest.mock import patch
from src.mcp import server


def test_get_latest_quote_success():
    fake_quote = {
    "status": "ok",
    "market": "gold",
    "asset": "gold_18k",
    "name": "18 عیار",
    "price": "5000000",
    "currency": "IRR",
    "unit": "gram",
    "source": "TGJU",
    "source_url": "https://www.tgju.org",
    "is_stale": False,
    "age_seconds": 10,
}

    with patch.object(server.rate_service,"get_latest_price",return_value=fake_quote,):
        result = server.get_latest_quote("gold_18k", market="gold")

    assert result["status"] == "ok"
    assert result["quote"]["asset"] == "gold_18k"
    assert "trace_id" in result
    assert "execution_time_ms" in result


def test_get_latest_quote_empty_asset():
    result = server.get_latest_quote("")

    assert result["status"] == "error"


def test_get_latest_quote_asset_not_found():
    with patch.object(server.rate_service,"get_latest_price",side_effect=server.rate_service.AssetNotFoundError("Asset not found"),):
        result = server.get_latest_quote("unknown_asset")

    assert result["status"] == "error"


def test_calculate_market_value_success():
    fake_quote = {
    "status": "ok",
    "market": "gold",
    "asset": "gold_18k",
    "name": "18 عیار",
    "price": "5000000",
    "currency": "IRR",
    "unit": "gram",
    "source": "TGJU",
    "source_url": "https://www.tgju.org",
    "is_stale": False,
    "age_seconds": 10,
    "retrieved_at": "2026-12-26T20:00:00+03:30",
    "market_time": "2026-12-26T20:00:00+03:30",
}

    with patch.object(server.rate_service,"get_latest_price",return_value=fake_quote,):
        result = server.calculate_market_value(asset="gold_18k",quantity="2",market="gold",)

    assert result["status"] == "ok"
    assert "calculation" in result
    assert "trace_id" in result
    assert "execution_time_ms" in result
    

def test_calculate_market_value_invalid_quantity():
    result = server.calculate_market_value(asset="gold_18k",quantity="-2",market="gold",)

    assert result["status"] == "error"


def test_get_rate_service_health():
    fake_health = {
        "status": "ok",
        "markets": {},
    }

    with patch.object(server.rate_service,"get_rate_service_health",return_value=fake_health,):
        result = server.get_rate_service_health()

    assert result["status"] == "ok"
    assert "trace_id" in result
    assert "execution_time_ms" in result