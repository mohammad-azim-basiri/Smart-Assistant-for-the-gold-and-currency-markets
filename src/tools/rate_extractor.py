from datetime import datetime
from bs4 import BeautifulSoup
from html import unescape
from pathlib import Path
import csv
import json
import time
import requests
from datetime import datetime, timezone



# ==========================================
# Configuration
# ==========================================

GOLD_INPUT = "../../data/raw/crawl_data/tgju_gold.html"
GOLD_OUTPUT = "../../data/processed/gold_prices.csv"

CURRENCY_INPUT = "../../data/raw/crawl_data/tgju_currency.html"
CURRENCY_OUTPUT = "../../data/processed/market_data.csv"

WANTED_SLUGS = None

CRAWL_TIME = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==========================================
# Helper Functions
# ==========================================


sources = {
    "tgju_currency": "https://www.tgju.org/currency",
    "tgju_gold": "https://www.tgju.org/gold-chart",
}

raw_dir = Path("../../data/raw/crawl_data")
raw_dir.mkdir(parents=True, exist_ok=True)

metadata = []

for name, url in sources.items():
    response = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()

    html_path = raw_dir / f"{name}.html"
    html_path.write_bytes(response.content)

    metadata.append({
        "name": name,
        "url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "status_code": response.status_code,
        "content_type": response.headers.get("Content-Type"),
        "html_file": str(html_path),
        "content_length": len(response.content)
    })

    print(f"Saved: {html_path}")
    time.sleep(2)

with open(raw_dir / "crawl_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

print("\nRaw snapshots saved successfully.")



def clean_text(element):
    """Extract text from an HTML element."""
    if element:
        return element.get_text(" ", strip=True)
    return ""


def normalize_digits(value):
    """Convert Persian and Arabic digits to English."""
    value = str(value)

    digit_map = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩","01234567890123456789")

    return value.translate(digit_map)


def clean_number(value):
    """Remove thousands separators."""
    return (
        normalize_digits(value)
        .replace(",", "")
        .replace("٬", "")
        .strip()
    )


def extract_title_data(value):
    """Extract text from data-title attribute."""
    if not value:
        return ""

    decoded = unescape(value)
    title_soup = BeautifulSoup(decoded, "html.parser")

    return title_soup.get_text(" ", strip=True)


# ==========================================
# Generic HTML Extraction Function
# ==========================================

def extract_market_data(input_file, market_type):

    with open(input_file, "r", encoding="utf-8") as file:
        soup = BeautifulSoup(file.read(), "html.parser")

    data = []

    tables = soup.select("table.data-table")

    for table in tables:

        headers = [
            clean_text(th)
            for th in table.select("thead th")
        ]

        section = headers[0] if headers else ""

        rows = table.select(
            "tbody tr[data-market-nameslug]"
        )

        for row in rows:

            slug = row.get("data-market-nameslug", "")

            # Optional slug filtering
            if WANTED_SLUGS is not None:
                if slug not in WANTED_SLUGS:
                    continue

            cells = row.find_all("td", recursive=False)

            if len(cells) < 5:
                continue

            name = clean_text(
                row.find("th", recursive=False)
            )

            # ==================================
            # Gold Data
            # ==================================

            if market_type == "gold":

                price = (
                    row.get("data-price")
                    or clean_text(cells[0])
                )

                record = {
                    "crawl_time": CRAWL_TIME,
                    "Section": section,
                    "Name": name,
                    "Slug": slug,
                    "Price": clean_number(price),
                    "Change": normalize_digits(
                        clean_text(cells[1])
                    ),
                    "Lowest": clean_number(
                        clean_text(cells[2])
                    ),
                    "Highest": clean_number(
                        clean_text(cells[3])
                    ),
                    "Time": normalize_digits(
                        clean_text(cells[4])
                    )
                }

            # ==================================
            # Currency Data
            # ==================================

            elif market_type == "currency":

                record = {
                    "Crawl_Time": CRAWL_TIME,
                    "Section": section,
                    "Name": name,
                    "Slug": slug,
                    "Data_Price": clean_number(
                        row.get("data-price", "")
                    ),
                    "Live_Price": clean_number(
                        clean_text(cells[0])
                    ),
                    "Change": normalize_digits(
                        clean_text(cells[1])
                    ),
                    "Lowest": clean_number(
                        clean_text(cells[2])
                    ),
                    "Highest": clean_number(
                        clean_text(cells[3])
                    ),
                    "Time": normalize_digits(
                        clean_text(cells[4])
                    ),
                    "Title_Data": extract_title_data(
                        row.get("data-title", "")
                    )
                }

            else:
                raise ValueError(
                    f"Unknown market type: {market_type}"
                )

            data.append(record)

    return data, len(tables)


# ==========================================
# CSV Export Function
# ==========================================

def save_to_csv(data, output_file, fieldnames):

    output_path = Path(output_file)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(data)


# ==========================================
# Gold Extraction
# ==========================================

gold_data, gold_tables = extract_market_data(
    GOLD_INPUT,
    "gold"
)

gold_fields = [
    "crawl_time",
    "Section",
    "Name",
    "Slug",
    "Price",
    "Change",
    "Lowest",
    "Highest",
    "Time"
]

save_to_csv(
    gold_data,
    GOLD_OUTPUT,
    gold_fields
)


# ==========================================
# Currency Extraction
# ==========================================

currency_data, currency_tables = extract_market_data(
    CURRENCY_INPUT,
    "currency"
)

currency_fields = [
    "Crawl_Time",
    "Section",
    "Name",
    "Slug",
    "Data_Price",
    "Live_Price",
    "Change",
    "Lowest",
    "Highest",
    "Time",
    "Title_Data"
]

save_to_csv(
    currency_data,
    CURRENCY_OUTPUT,
    currency_fields
)


# ==========================================
# Final Report
# ==========================================

print("--------------------------------")
print("Extraction completed successfully!")
print("--------------------------------")

print(f"Gold tables found: {gold_tables}")
print(f"Gold records extracted: {len(gold_data)}")
print(f"Gold output: {GOLD_OUTPUT}")

print("--------------------------------")

print(f"Currency tables found: {currency_tables}")
print(f"Currency records extracted: {len(currency_data)}")
print(f"Currency output: {CURRENCY_OUTPUT}")

print("--------------------------------")
print(
    f"Total records extracted: "
    f"{len(gold_data) + len(currency_data)}"
)
print("--------------------------------")
