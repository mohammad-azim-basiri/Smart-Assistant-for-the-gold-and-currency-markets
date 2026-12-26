"""Fetch TGJU market pages, extract gold/currency tables, and export CSV files.

Run from the repository root with:
    python -m src.tools.rate_extractor

Or import and call run_pipeline() from another module. Importing this module
never performs network or filesystem operations.
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from typing import Any
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "crawl_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

GOLD_INPUT = RAW_DIR / "tgju_gold.html"
CURRENCY_INPUT = RAW_DIR / "tgju_currency.html"
GOLD_OUTPUT = PROCESSED_DIR / "gold_prices.csv"
CURRENCY_OUTPUT = PROCESSED_DIR / "market_data.csv"
METADATA_OUTPUT = RAW_DIR / "crawl_metadata.json"

SOURCES: dict[str, str] = {
    "tgju_currency": "https://www.tgju.org/currency",
    "tgju_gold": "https://www.tgju.org/gold-chart",
}

# None means extract all market rows. Example: {"gold_18k", "sek"}
WANTED_SLUGS: set[str] | None = None
REQUEST_TIMEOUT = 30
REQUEST_DELAY_SECONDS = 2
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

GOLD_FIELDS = [
    "crawl_time", "Section", "Name", "Slug", "Price", "Change",
    "Lowest", "Highest", "Time",
]
CURRENCY_FIELDS = [
    "Crawl_Time", "Section", "Name", "Slug", "Data_Price",
    "Live_Price", "Change", "Lowest", "Highest", "Time", "Title_Data",
]

LOGGER = logging.getLogger("rate_extractor")


# ---------------------------------------------------------------------------
# HTTP crawler
# ---------------------------------------------------------------------------

def build_session() -> requests.Session:
    """Create a reusable HTTP session with retry policy."""
    retry = Retry(
        total=3,
        connect=3,
        read=2,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "fa,en;q=0.8",
    })
    return session


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(content)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    _atomic_write_bytes(path, encoded)


def crawl_sources(
    session: requests.Session | None = None,
    delay_seconds: float = REQUEST_DELAY_SECONDS,
) -> list[dict[str, Any]]:
    """Download TGJU HTML pages and save snapshots plus crawl metadata."""
    own_session = session is None
    session = session or build_session()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    metadata: list[dict[str, Any]] = []

    try:
        for index, (name, url) in enumerate(SOURCES.items()):
            retrieved_at = datetime.now(timezone.utc).isoformat()
            LOGGER.info("Downloading %s", url)
            response = session.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()

            html_path = RAW_DIR / f"{name}.html"
            _atomic_write_bytes(html_path, response.content)

            metadata.append({
                "name": name,
                "url": url,
                "retrieved_at": retrieved_at,
                "status_code": response.status_code,
                "content_type": response.headers.get("Content-Type"),
                "html_file": str(html_path.relative_to(PROJECT_ROOT)),
                "content_length": len(response.content),
            })
            LOGGER.info("Saved %s (%s bytes)", html_path, len(response.content))

            if delay_seconds > 0 and index < len(SOURCES) - 1:
                time.sleep(delay_seconds)
    finally:
        if own_session:
            session.close()

    _atomic_write_json(METADATA_OUTPUT, metadata)
    return metadata


# ---------------------------------------------------------------------------
# HTML parsing and normalization
# ---------------------------------------------------------------------------

def clean_text(element: Any) -> str:
    return element.get_text(" ", strip=True) if element else ""


def normalize_digits(value: Any) -> str:
    digit_map = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
        "01234567890123456789",
    )
    return str(value or "").translate(digit_map)


def clean_number(value: Any) -> str:
    value = normalize_digits(value)
    return value.replace(",", "").replace("٬", "").replace(" ", "").strip()


def extract_title_data(value: str | None) -> str:
    if not value:
        return ""
    decoded = unescape(value)
    return BeautifulSoup(decoded, "html.parser").get_text(" ", strip=True)


def extract_market_data(
    input_file: str | Path,
    market_type: str,
    crawl_time: str | None = None,
    wanted_slugs: set[str] | None = WANTED_SLUGS,
) -> tuple[list[dict[str, str]], int]:
    """Extract records from a saved TGJU HTML snapshot.

    Returns (records, number_of_matching_tables). The CSV column names are
    intentionally kept compatible with the project's existing outputs.
    """
    if market_type not in {"gold", "currency"}:
        raise ValueError(f"Unknown market type: {market_type}")

    input_path = Path(input_file)
    if not input_path.is_file():
        raise FileNotFoundError(f"HTML snapshot not found: {input_path}")

    html = input_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.select("table.data-table")
    data: list[dict[str, str]] = []
    run_time = crawl_time or datetime.now(timezone.utc).isoformat()

    for table in tables:
        headers = [clean_text(th) for th in table.select("thead th")]
        section = headers[0] if headers else ""
        rows = table.select("tbody tr[data-market-nameslug]")

        for row in rows:
            slug = row.get("data-market-nameslug", "").strip()
            if wanted_slugs is not None and slug not in wanted_slugs:
                continue

            cells = row.find_all("td", recursive=False)
            if len(cells) < 5:
                continue

            name = clean_text(row.find("th", recursive=False))
            if not name or not slug:
                continue

            if market_type == "gold":
                price = row.get("data-price") or clean_text(cells[0])
                record = {
                    "crawl_time": run_time,
                    "Section": section,
                    "Name": name,
                    "Slug": slug,
                    "Price": clean_number(price),
                    "Change": normalize_digits(clean_text(cells[1])),
                    "Lowest": clean_number(clean_text(cells[2])),
                    "Highest": clean_number(clean_text(cells[3])),
                    "Time": normalize_digits(clean_text(cells[4])),
                }
            else:
                record = {
                    "Crawl_Time": run_time,
                    "Section": section,
                    "Name": name,
                    "Slug": slug,
                    "Data_Price": clean_number(row.get("data-price", "")),
                    "Live_Price": clean_number(clean_text(cells[0])),
                    "Change": normalize_digits(clean_text(cells[1])),
                    "Lowest": clean_number(clean_text(cells[2])),
                    "Highest": clean_number(clean_text(cells[3])),
                    "Time": normalize_digits(clean_text(cells[4])),
                    "Title_Data": extract_title_data(row.get("data-title", "")),
                }
            data.append(record)

    if not tables:
        raise ValueError(
            f"No table.data-table found in {input_path}. "
            "The source HTML structure may have changed."
        )
    if not data:
        raise ValueError(
            f"No market rows extracted from {input_path}. "
            "Refusing to overwrite the previous CSV with an empty result."
        )

    return data, len(tables)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_to_csv(data: list[dict[str, str]],output_file: str | Path,fieldnames: list[str],) -> Path:
    """Write CSV atomically; preserve UTF-8 BOM for spreadsheet compatibility."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
        text=True,
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)
        os.replace(temp_name, output_path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return output_path


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_pipeline(crawl: bool = True,delay_seconds: float = REQUEST_DELAY_SECONDS,) -> dict[str, Any]:
    """Optionally crawl, extract both markets, and export their CSV snapshots."""
    run_time = datetime.now(timezone.utc).isoformat()

    if crawl:
        crawl_metadata = crawl_sources(delay_seconds=delay_seconds)
    else:
        crawl_metadata = []
        for path in (GOLD_INPUT, CURRENCY_INPUT):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Cannot run with --no-crawl; missing snapshot: {path}"
                )

    gold_data, gold_tables = extract_market_data(
        GOLD_INPUT, "gold", crawl_time=run_time
    )
    currency_data, currency_tables = extract_market_data(
        CURRENCY_INPUT, "currency", crawl_time=run_time
    )

    gold_path = save_to_csv(gold_data, GOLD_OUTPUT, GOLD_FIELDS)
    currency_path = save_to_csv(currency_data, CURRENCY_OUTPUT, CURRENCY_FIELDS)

    report = {
        "run_time": run_time,
        "crawl": crawl_metadata,
        "gold": {
            "tables": gold_tables,
            "records": len(gold_data),
            "output": str(gold_path.relative_to(PROJECT_ROOT)),
        },
        "currency": {
            "tables": currency_tables,
            "records": len(currency_data),
            "output": str(currency_path.relative_to(PROJECT_ROOT)),
        },
        "total_records": len(gold_data) + len(currency_data),
    }

    LOGGER.info("Pipeline completed: %s", json.dumps(report, ensure_ascii=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch TGJU prices and export CSV files.")
    parser.add_argument(
        "--no-crawl",
        action="store_true",
        help="Extract from existing HTML snapshots without making HTTP requests.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=REQUEST_DELAY_SECONDS,
        help="Delay between source requests in seconds (default: 2).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        report = run_pipeline(crawl=not args.no_crawl, delay_seconds=args.delay)
    except (requests.RequestException, OSError, ValueError) as exc:
        LOGGER.exception("Rate extraction pipeline failed: %s", exc)
        return 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
