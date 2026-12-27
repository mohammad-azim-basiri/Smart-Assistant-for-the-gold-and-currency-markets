"""Read and validate TGJU price snapshots, refreshing them on demand.

Every price query first crawls TGJU (see refresh_snapshots) and then reads the
processed CSV files. If the crawl fails, the previous snapshot is returned and
marked stale when it is too old. The health check never crawls.

Environment:
    RATE_AUTO_CRAWL=0            disable crawling (tests / offline use)
    RATE_MIN_CRAWL_INTERVAL=10   seconds during which a snapshot is reused

Public API:
    get_latest_price(asset, *, max_age_seconds=1800)
    list_latest_prices(*, market=None, max_age_seconds=1800)
    get_rate_service_health(*, max_age_seconds=1800)
    refresh_snapshots()
"""

from __future__ import annotations
import csv
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable
from src.tools import rate_extractor

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "crawl_data"
GOLD_CSV = PROCESSED_DIR / "gold_prices.csv"
CURRENCY_CSV = PROCESSED_DIR / "market_data.csv"
CRAWL_METADATA = RAW_DIR / "crawl_metadata.json"

DEFAULT_MAX_AGE_SECONDS = 30 * 60
MAX_RELATED = 10
_REFRESH_LOCK = threading.Lock()

# Generic words the LLM may send in English -> Persian text found in CSV names.
QUERY_WORDS = {"silver": "نقره", "coin": "سکه", "gold": "طلا"}
# Shown first when a generic query matches several rows.
PREFERRED_SLUGS = ("geram18", "silver_999", "sekee")
# Ounce quotes are published in US dollars, not rials.
USD_SLUGS = {"ons", "silver", "platinum", "palladium"}
SOURCE_NAME = "TGJU"
SOURCE_URLS = {
    "gold": "https://www.tgju.org/gold-chart",
    "currency": "https://www.tgju.org/currency",
}

# Common user-facing aliases. Exact slug matching is always attempted first.
ASSET_ALIASES: dict[str, tuple[str, str]] = {
    "gold_18k": ("gold", "geram18"),
    "18k_gold": ("gold", "geram18"),
    "طلای ۱۸ عیار": ("gold", "geram18"),
    "طلای 18 عیار": ("gold", "geram18"),
    "gold_24k": ("gold", "geram24"),
    "24k_gold": ("gold", "geram24"),
    "طلای ۲۴ عیار": ("gold", "geram24"),
    "طلای 24 عیار": ("gold", "geram24"),
    "usd": ("currency", "price_dollar_rl"),
    "دلار": ("currency", "price_dollar_rl"),
    "eur": ("currency", "price_eur"),
    "یورو": ("currency", "price_eur"),
}

_DIGIT_TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"
)


class RateServiceError(Exception):
    """Base exception for rate-service failures."""


class SnapshotUnavailableError(RateServiceError):
    """Raised when a required snapshot is missing or unreadable."""


class AssetNotFoundError(RateServiceError):
    """Raised when an asset cannot be found in the available snapshots."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_datetime(value: Any) -> datetime | None:
    if value is None or not str(value).strip():
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        # TGJU's displayed market time is often only HH:MM; it is not a
        # retrieval timestamp and must not be used for freshness decisions.
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _normalize_digits(value: Any) -> str:
    return str(value if value is not None else "").translate(_DIGIT_TRANSLATION)


def _normalize_name(value: Any) -> str:
    """Normalize digits, Arabic letter forms, half-spaces and whitespace."""
    text = _normalize_digits(value).casefold()
    text = text.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    return " ".join(text.split())


def _parse_decimal(value: Any) -> Decimal | None:
    """Parse a localized numeric string without silently accepting junk."""
    text = _normalize_digits(value).strip()
    if not text or text in {"-", "—", "N/A", "n/a"}:
        return None
    text = text.replace(",", "").replace("٬", "").replace("٫", ".")
    text = text.replace(" ", "")
    # Strip common currency labels while retaining sign and decimal point.
    text = re.sub(r"[^0-9.+-]", "", text)
    if not text or text in {".", "+", "-"}:
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    if not number.is_finite() or number <= 0:
        return None
    return number


def _load_metadata() -> dict[str, dict[str, Any]]:
    """Return metadata indexed by source name; tolerate absent old metadata."""
    if not CRAWL_METADATA.is_file():
        return {}
    try:
        payload = json.loads(CRAWL_METADATA.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Could not read crawl metadata %s: %s", CRAWL_METADATA, exc)
        return {}

    if isinstance(payload, dict):
        items: Iterable[Any] = payload.get("sources", payload.get("crawl", []))
    elif isinstance(payload, list):
        items = payload
    else:
        return {}

    result: dict[str, dict[str, Any]] = {}
    for item in items:
        if isinstance(item, dict) and item.get("name"):
            result[str(item["name"])] = item
    return result


def _snapshot_retrieved_at(market: str, csv_path: Path) -> datetime | None:
    """Use crawler metadata, then file mtime; never trust extraction-time CSV fields.

    In --no-crawl mode the extractor may rewrite a CSV from an older HTML file.
    Therefore Crawl_Time in the CSV is not a reliable freshness timestamp.
    """
    metadata = _load_metadata()
    key = "tgju_gold" if market == "gold" else "tgju_currency"
    item = metadata.get(key, {})
    retrieved = _parse_datetime(item.get("retrieved_at"))
    if retrieved:
        return retrieved

    html_path = RAW_DIR / f"{key}.html"
    target = html_path if html_path.is_file() else csv_path
    try:
        return datetime.fromtimestamp(target.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SnapshotUnavailableError(f"Snapshot file does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error, UnicodeError) as exc:
        raise SnapshotUnavailableError(f"Could not read snapshot {path}: {exc}") from exc


def refresh_snapshots() -> bool:
    """Crawl TGJU and rewrite both CSV files. Return False if the crawl failed."""
    if os.getenv("RATE_AUTO_CRAWL", "1") == "0":
        return True
    interval = float(os.getenv("RATE_MIN_CRAWL_INTERVAL", "10"))
    with _REFRESH_LOCK:
        times = [
            _parse_datetime(item.get("retrieved_at"))
            for item in _load_metadata().values()
        ]
        if (
            len(times) >= 2 and all(times)
            and GOLD_CSV.is_file() and CURRENCY_CSV.is_file()
            and (_utc_now() - min(times)).total_seconds() < interval
        ):
            return True
        try:
            rate_extractor.run_pipeline(crawl=True)
        except Exception as exc:  # keep serving the previous snapshot
            LOGGER.warning("TGJU refresh failed: %s", exc)
            return False
    return True


def _canonical_asset(asset: str) -> tuple[str | None, str]:
    normalized = _normalize_digits(asset).strip().casefold()
    alias = ASSET_ALIASES.get(normalized)
    if alias:
        return alias
    # Accept a slug as supplied by TGJU. Market is resolved by searching both
    # datasets when it is not part of a known alias.
    return None, normalized


def _unit_for(market: str, slug: str, name: str) -> str:
    token = f"{slug} {name}".casefold()
    if market == "gold":
        if any(x in token for x in ("geram", "gram", "گرم")):
            return "gram"
        if any(x in token for x in ("sekke", "coin", "سکه")):
            return "coin"
        return "asset_unit"
    if any(x in token for x in ("ounce", "ons", "اونس")):
        return "ounce"
    return "currency_unit"


def _row_price(row: dict[str, str], market: str) -> Decimal | None:
    # Currency table has a data price and a live price. Live_Price is the
    # current displayed quote; Data_Price is retained in the response as well.
    raw = row.get("Price") if market == "gold" else row.get("Live_Price")
    return _parse_decimal(raw)


def _build_record(
    row: dict[str, str], market: str, retrieved_at: datetime | None,
    max_age_seconds: int,
) -> dict[str, Any]:
    slug = (row.get("Slug") or "").strip()
    name = (row.get("Name") or "").strip()
    price = _row_price(row, market)
    age_seconds: int | None = None
    if retrieved_at:
        age_seconds = max(0, int((_utc_now() - retrieved_at).total_seconds()))
    is_stale = age_seconds is None or age_seconds > max_age_seconds

    result: dict[str, Any] = {
        "status": "ok" if price is not None and not is_stale else (
            "stale" if price is not None else "invalid_price"
        ),
        "market": market,
        "asset": slug,
        "name": name,
        "price": format(price, "f") if price is not None else None,
        "currency": "USD" if (
            slug in USD_SLUGS or "انس" in name or "اونس" in name
        ) else "IRR",
        "unit": _unit_for(market, slug, name),
        "source": SOURCE_NAME,
        "source_url": SOURCE_URLS[market],
        "retrieved_at": retrieved_at.isoformat() if retrieved_at else None,
        "market_time": (row.get("Time") or "").strip() or None,
        "age_seconds": age_seconds,
        "max_age_seconds": max_age_seconds,
        "is_stale": is_stale,
        "change": (row.get("Change") or "").strip() or None,
        "lowest": (row.get("Lowest") or "").strip() or None,
        "highest": (row.get("Highest") or "").strip() or None,
    }
    if market == "currency":
        result["reference_price"] = _parse_decimal(row.get("Data_Price"))
        if result["reference_price"] is not None:
            result["reference_price"] = format(result["reference_price"], "f")
    return result


def _load_market(market: str, max_age_seconds: int) -> list[dict[str, Any]]:
    if market == "gold":
        path = GOLD_CSV
    elif market == "currency":
        path = CURRENCY_CSV
    else:
        raise ValueError("market must be 'gold' or 'currency'")
    rows = _read_rows(path)
    retrieved_at = _snapshot_retrieved_at(market, path)
    return [
        _build_record(row, market, retrieved_at, max_age_seconds)
        for row in rows
    ]


def list_latest_prices(
    market: str | None = None,
    *,
    max_age_seconds: int = DEFAULT_MAX_AGE_SECONDS,
    include_stale: bool = True,
) -> list[dict[str, Any]]:
    """List available quotes, optionally limited to one market.

    Stale records are included by default but explicitly marked. Callers must
    inspect ``status``/``is_stale`` before presenting a quote as current.
    """
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be >= 0")
    refresh_snapshots()
    markets = [market] if market else ["gold", "currency"]
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for current_market in markets:
        try:
            records.extend(_load_market(current_market, max_age_seconds))
        except SnapshotUnavailableError as exc:
            errors.append(str(exc))
            LOGGER.warning("Market snapshot unavailable: %s", exc)
    if not records and errors:
        raise SnapshotUnavailableError("; ".join(errors))
    if not include_stale:
        records = [record for record in records if not record["is_stale"]]
    return records


def get_latest_price(asset: str,*,market: str | None = None,max_age_seconds: int = DEFAULT_MAX_AGE_SECONDS,allow_stale: bool = True,) -> dict[str, Any]:
    """Get one quote by TGJU slug, common alias, or exact asset name.

    Returns a structured record. Raises AssetNotFoundError for unknown assets.
    If ``allow_stale`` is false, stale quotes raise SnapshotUnavailableError.
    """
    if not isinstance(asset, str) or not asset.strip():
        raise ValueError("asset must be a non-empty string")
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be >= 0")

    alias_market, lookup = _canonical_asset(asset)
    selected_market = market or alias_market
    lookup = _normalize_name(lookup)
    lookup = QUERY_WORDS.get(lookup, lookup)
    # Load both markets (one crawl); the caller's market is only a preference,
    # because the LLM sometimes guesses it wrong.
    records = list_latest_prices(max_age_seconds=max_age_seconds)

    def pick(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
        preferred = [r for r in found if r["market"] == selected_market]
        return preferred or found

    # Exact slug match, then exact name match, then every word of the query.
    candidates = pick([r for r in records if r["asset"].casefold() == lookup])
    if not candidates:
        candidates = pick(
            [r for r in records if _normalize_name(r["name"]) == lookup]
        )
    if not candidates:
        words = lookup.split()
        candidates = pick([
            r for r in records
            if all(w in _normalize_name(r["name"]) or w in r["asset"].casefold()
                   for w in words)
        ])
    if not candidates:
        raise AssetNotFoundError(f"Asset '{asset}' was not found in TGJU snapshots.")

    # Rows with a price first, rial quotes before dollar quotes.
    candidates.sort(key=lambda r: (
        r["price"] is None,
        r["currency"] != "IRR",
        r["asset"] not in PREFERRED_SLUGS,
    ))
    match = dict(candidates[0])
    # A generic query (e.g. "نقره") also returns the other matching rows.
    others = [r for r in candidates[1:] if r["price"] is not None]
    if others:
        match["related"] = [
            {k: r[k] for k in ("asset", "name", "price", "currency", "unit")}
            for r in others[:MAX_RELATED]
        ]
    if match["price"] is None:
        raise SnapshotUnavailableError(f"Price for '{asset}' is missing or invalid.")
    if match["is_stale"] and not allow_stale:
        raise SnapshotUnavailableError(
            f"Price for '{asset}' is stale (age_seconds={match['age_seconds']})."
        )
    return match


def get_rate_service_health(*, max_age_seconds: int = DEFAULT_MAX_AGE_SECONDS,) -> dict[str, Any]:
    """Return snapshot availability and freshness without exposing price data."""
    result: dict[str, Any] = {
        "status": "ok",
        "checked_at": _utc_now().isoformat(),
        "markets": {},
    }
    for market, path in (("gold", GOLD_CSV), ("currency", CURRENCY_CSV)):
        try:
            rows = _load_market(market, max_age_seconds)
            timestamp = rows[0]["retrieved_at"] if rows else None
            stale = rows[0]["is_stale"] if rows else True
            result["markets"][market] = {
                "available": True,
                "records": len(rows),
                "retrieved_at": timestamp,
                "is_stale": stale,
                "status": "stale" if stale else "ok",
            }
        except (SnapshotUnavailableError, ValueError) as exc:
            result["markets"][market] = {
                "available": False,
                "records": 0,
                "is_stale": True,
                "status": "unavailable",
                "error": str(exc),
            }
    if any(not item["available"] or item["is_stale"] for item in result["markets"].values()):
        result["status"] = "degraded"
    return result





# prices = list_latest_prices(market="gold")
# print(prices)