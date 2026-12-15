
import asyncio
from pathlib import Path

from crawl4ai import AsyncWebCrawler


SOURCES = {
    "tgju_gold": "https://www.tgju.org/gold-chart",
    "tgju_currency": "https://www.tgju.org/currency",
    "estjt_notices": "https://www.estjt.ir/category/notices-and-circulars/",
}


OUTPUT_DIR = Path("../../data/raw/crawl4ai")


async def crawl_and_save():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    async with AsyncWebCrawler() as crawler:

        for name, url in SOURCES.items():

            print(f"\nCrawling: {name}")

            try:
                result = await crawler.arun(url=url)

                if not result.success:
                    print(f"Failed: {result.error_message}")
                    continue

                html = result.html or ""

                output_file = OUTPUT_DIR / f"{name}.html"

                output_file.write_text(
                    html,
                    encoding="utf-8"
                )

                print(f"Saved: {output_file}")
                print(f"HTML size: {len(html):,} characters")

            except Exception as error:
                print(f"Error: {error}")


if __name__ == "__main__":
    asyncio.run(crawl_and_save())


