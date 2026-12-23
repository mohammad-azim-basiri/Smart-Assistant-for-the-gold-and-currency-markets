#!/usr/bin/env python3
"""
general_crawler.py — کرولر عمومی بر پایه Crawl4AI (بدون نیاز به شناخت ساختار HTML)

فقط URL بده؛ خروجی شامل:
  - متن اصلی صفحه به صورت Markdown تمیز (fit_markdown) + Markdown خام
  - متادیتا (title, description, OpenGraph, Twitter, canonical, lang)
  - ساختار سرتیترها (h1..h6)
  - جدول‌ها (headers + rows)
  - JSON-LD / schema.org (اگر سایت داده ساختاریافته داشته باشد)
  - آیتم‌های تکراری (لیست محصولات، خبرها، کارت‌ها، ...) با تشخیص خودکار
  - لینک‌ها (internal/external) و تصاویر (src, alt)
  - اختیاری: خزش عمقی داخل همان دامنه با --depth

نصب:
    pip install -U crawl4ai
    crawl4ai-setup
    نمونه‌ها:
    python general_crawler.py https://www.tgju.org/gold-chart
    python general_crawler.py https://www.tgju.org/gold-chart https://www.tgju.org/gold-chart -o out
    python general_crawler.py --urls-file urls.txt --concurrency 3
    python general_crawler.py https://talasea.ir/mag/category/news --depth 2 --max-pages 30
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import requests
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
try:  # نسخه‌های جدید crawl4ai: PruningContentFilter قدیمی منسوخ شده
    from crawl4ai.content_filter_strategy import PruningContentFilterLXML as PruningContentFilter
except ImportError:
    from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

NOISE_PARENTS = ("nav", "footer", "header", "aside")


def clean(text: str | None, limit: int | None = None) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:limit] if limit else text


def slugify_url(url: str) -> str:
    p = urlparse(url)
    base = re.sub(r"[^\w\-]+", "_", f"{p.netloc}{p.path}", flags=re.UNICODE).strip("_")[:80]
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return f"{base or 'page'}_{digest}"


def abs_url(base: str, href: str | None) -> str | None:
    if not href:
        return None
    href = href.strip()
    if href.startswith(("javascript:", "mailto:", "tel:", "#", "data:")):
        return None
    return urljoin(base, href)


def first_img_src(node, base_url: str) -> str | None:
    img = node.find("img")
    if not img:
        return None
    for attr in ("src", "data-src", "data-lazy-src", "data-original"):
        if img.get(attr):
            return abs_url(base_url, img[attr])
    srcset = img.get("srcset") or img.get("data-srcset")
    if srcset:
        return abs_url(base_url, srcset.split(",")[0].strip().split(" ")[0])
    return None


# ----------------------------------------------------------------------------
# Generic extractors (all work on raw HTML, schema-free)
# ----------------------------------------------------------------------------

def extract_metadata(soup: BeautifulSoup, base_url: str) -> dict[str, Any]:
    meta: dict[str, Any] = {"title": clean(soup.title.string) if soup.title else None}
    html_tag = soup.find("html")
    meta["lang"] = html_tag.get("lang") if html_tag else None
    canonical = soup.find("link", rel="canonical")
    meta["canonical"] = abs_url(base_url, canonical.get("href")) if canonical else None

    og, tw, other = {}, {}, {}
    for m in soup.find_all("meta"):
        key = m.get("property") or m.get("name")
        val = m.get("content")
        if not key or not val:
            continue
        key = key.strip().lower()
        if key.startswith("og:"):
            og[key[3:]] = clean(val)
        elif key.startswith("twitter:"):
            tw[key[8:]] = clean(val)
        elif key in ("description", "keywords", "author", "robots", "article:published_time",
                     "article:modified_time"):
            other[key] = clean(val)
    meta.update(other)
    if og:
        meta["open_graph"] = og
    if tw:
        meta["twitter"] = tw
    return meta


def extract_headings(soup: BeautifulSoup) -> list[dict[str, Any]]:
    out = []
    for h in soup.find_all(re.compile(r"^h[1-6]$")):
        txt = clean(h.get_text(" "))
        if txt:
            out.append({"level": int(h.name[1]), "text": txt})
    return out


def extract_tables(soup: BeautifulSoup, max_tables: int = 30) -> list[dict[str, Any]]:
    tables = []
    for t in soup.find_all("table")[:max_tables]:
        rows = []
        for tr in t.find_all("tr"):
            cells = [clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(cells)
        if len(rows) < 2:
            continue
        has_th = t.find("th") is not None
        headers = rows[0] if has_th else []
        body = rows[1:] if has_th else rows
        cap = t.find("caption")
        tables.append({"caption": clean(cap.get_text()) if cap else None,
                       "headers": headers, "rows": body})
    return tables


def extract_json_ld(soup: BeautifulSoup) -> list[Any]:
    out = []
    for s in soup.find_all("script", type="application/ld+json"):
        raw = (s.string or s.get_text() or "").strip()
        if not raw:
            continue
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            try:  # بعضی سایت‌ها کاما یا کاراکتر اضافه دارند
                out.append(json.loads(re.sub(r",\s*([}\]])", r"\1", raw)))
            except json.JSONDecodeError:
                continue
    return out


def _item_from_node(node, base_url: str) -> dict[str, Any]:
    heading = node.find(re.compile(r"^h[1-6]$"))
    a = node.find("a", href=True)
    title = clean(heading.get_text(" ")) if heading else (clean(a.get_text(" ")) if a else None)
    return {
        "title": title or None,
        "text": clean(node.get_text(" "), 600),
        "link": abs_url(base_url, a["href"]) if a else None,
        "image": first_img_src(node, base_url),
    }


def detect_repeated_items(soup: BeautifulSoup, base_url: str, min_items: int = 4,
                          top_n: int = 3) -> list[dict[str, Any]]:
    """
    تشخیص خودکار گروه‌های تکراری (کارت محصول، خبر، ردیف لیست و ...):
    فرزندان مستقیم یک المان که تگ+کلاس یکسان دارند و تعدادشان >= min_items.
    """
    candidates = []
    for parent in soup.find_all(True):
        if parent.name in NOISE_PARENTS or parent.find_parent(NOISE_PARENTS):
            continue
        kids = [c for c in parent.find_all(recursive=False)
                if c.name not in ("script", "style", "noscript", "template")]
        if len(kids) < min_items:
            continue
        groups: dict[tuple, list] = defaultdict(list)
        for k in kids:
            groups[(k.name, tuple(sorted(k.get("class", []))))].append(k)
        for (tag, classes), members in groups.items():
            if len(members) < min_items:
                continue
            items = [_item_from_node(m, base_url) for m in members]
            items = [i for i in items if len(i["text"]) >= 8]
            if len(items) < min_items:
                continue
            avg_len = sum(len(i["text"]) for i in items) / len(items)
            with_link = sum(1 for i in items if i["link"])
            with_img = sum(1 for i in items if i["image"])
            score = len(items) * min(avg_len, 300) + 50 * with_link + 50 * with_img
            candidates.append({
                "score": round(score, 1),
                "selector_hint": f"{tag}" + ("." + ".".join(classes) if classes else ""),
                "count": len(items),
                "items": items,
            })
    candidates.sort(key=lambda c: c["score"], reverse=True)

    # حذف گروه‌های تو در تو / تکراری (آیتم‌های مشترک)
    picked, seen_links = [], set()
    for c in candidates:
        sig = {i["link"] or i["text"][:60] for i in c["items"]}
        if sig and len(sig & seen_links) / len(sig) > 0.5:
            continue
        picked.append(c)
        seen_links |= sig
        if len(picked) >= top_n:
            break
    return picked


def normalize_links(result_links: dict[str, list[dict]] | None, base_url: str,
                    max_links: int) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {"internal": [], "external": []}
    for kind in ("internal", "external"):
        seen = set()
        for l in (result_links or {}).get(kind, []):
            href = abs_url(base_url, l.get("href"))
            if not href or href in seen:
                continue
            seen.add(href)
            out[kind].append({"href": href, "text": clean(l.get("text"), 200)})
            if len(out[kind]) >= max_links:
                break
    return out


def normalize_images(result_media: dict[str, list[dict]] | None, base_url: str,
                     max_images: int) -> list[dict[str, str]]:
    out, seen = [], set()
    for img in (result_media or {}).get("images", []):
        src = abs_url(base_url, img.get("src"))
        if not src or src in seen:
            continue
        seen.add(src)
        out.append({"src": src, "alt": clean(img.get("alt"), 200),
                    "desc": clean(img.get("desc"), 200)})
        if len(out) >= max_images:
            break
    return out


# ----------------------------------------------------------------------------
# Notice images (WordPress: <img class="wp-image-NNNN">) -> save to disk
# ----------------------------------------------------------------------------

DEFAULT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def _best_img_url(img, base_url: str) -> str | None:
    """بزرگ‌ترین نسخهٔ موجود در srcset؛ اگر نبود خود src."""
    best, best_w = None, 0
    for part in (img.get("srcset") or "").split(","):
        bits = part.strip().split()
        if len(bits) == 2 and bits[1][:-1].isdigit() and bits[1].endswith("w"):
            w = int(bits[1][:-1])
            if w > best_w:
                best, best_w = bits[0], w
    return abs_url(base_url, best or img.get("src") or img.get("data-src"))


def find_notice_images(soup: BeautifulSoup, base_url: str) -> list[str]:
    urls: list[str] = []
    for img in soup.find_all("img", class_=re.compile(r"^wp-image-\d+$")):
        if img.find_parent(NOISE_PARENTS):
            continue
        u = _best_img_url(img, base_url)
        if u and u not in urls:
            urls.append(u)
    return urls


def _download_image(url: str, referer: str, user_agent: str | None, proxy: str | None) -> bytes:
    r = requests.get(
        url, timeout=30,
        headers={"User-Agent": user_agent or DEFAULT_UA, "Referer": referer},
        proxies={"http": proxy, "https": proxy} if proxy else None,
    )
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("image/"):
        raise ValueError(f"not an image: {r.headers.get('content-type')}")
    return r.content


async def save_notice_images(record: dict[str, Any], args, out_dir: Path) -> None:
    page_url = record["final_url"] or record["url"]
    slug = slugify_url(page_url)
    img_dir = out_dir / "images" / slug
    saved = []
    for u in record["notice_images"]:
        name = Path(urlparse(u).path).name or "image.jpg"
        path = img_dir / name
        try:
            if not path.exists():
                data = await asyncio.to_thread(_download_image, u, page_url, args.user_agent, args.proxy)
                img_dir.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            saved.append({"url": u, "file": f"images/{slug}/{name}"})
        except Exception as e:  # noqa: BLE001
            print(f"[IMG  ] {u}: {str(e)[:150]}", file=sys.stderr)
    record["notice_images"] = saved


# ----------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------

def build_page_record(res, args) -> dict[str, Any]:
    url = getattr(res, "redirected_url", None) or res.url
    html = res.html or ""
    soup = BeautifulSoup(html, "lxml") if html else BeautifulSoup("", "html.parser")

    md = res.markdown
    fit_md = getattr(md, "fit_markdown", None) or ""
    raw_md = getattr(md, "raw_markdown", None) or (str(md) if md else "")

    record: dict[str, Any] = {
        "url": res.url,
        "final_url": url,
        "status_code": getattr(res, "status_code", None),
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": extract_metadata(soup, url),
        "headings": extract_headings(soup),
        "markdown": fit_md or raw_md,
        "tables": extract_tables(soup),
        "json_ld": extract_json_ld(soup),
        "repeated_items": detect_repeated_items(soup, url),
        "links": normalize_links(getattr(res, "links", None), url, args.max_links),
        "images": normalize_images(getattr(res, "media", None), url, args.max_images),
        "notice_images": find_notice_images(soup, url),
        "word_count": len((fit_md or raw_md).split()),
    }
    if args.raw_markdown:
        record["markdown_raw"] = raw_md

    return record


def save_record(record: dict[str, Any], out_dir: Path) -> str:
    slug = slugify_url(record["final_url"] or record["url"])
    (out_dir / "json").mkdir(parents=True, exist_ok=True)
    (out_dir / "markdown").mkdir(parents=True, exist_ok=True)
    (out_dir / "json" / f"{slug}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "markdown" / f"{slug}.md").write_text(record["markdown"] or "", encoding="utf-8")

    index_path = out_dir / "index.jsonl"
    entries: dict[str, dict[str, Any]] = {}
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                entries[e["file"]] = e  # کلید یکتا: slug صفحه
            except (json.JSONDecodeError, KeyError):
                continue
    entries[slug] = {
        "url": record["final_url"], "title": record["metadata"].get("title"),
        "status": record["status_code"], "words": record["word_count"], "file": slug,
    }
    index_path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries.values()) + "\n",
        encoding="utf-8")
    return slug


def make_run_config(args) -> CrawlerRunConfig:
    md_gen = DefaultMarkdownGenerator(
        content_filter=PruningContentFilter(threshold=0.45, threshold_type="dynamic",
                                            min_word_threshold=5),
        options={"ignore_links": False, "body_width": 0},
    )
    kwargs: dict[str, Any] = dict(
        cache_mode=CacheMode.BYPASS,
        markdown_generator=md_gen,
        page_timeout=args.timeout * 1000,
        wait_until=args.wait_until,
        delay_before_return_html=args.delay,   # فرصت به JS برای رندر
        scan_full_page=True,                   # اسکرول برای lazy-load
        scroll_delay=0.3,
        remove_overlay_elements=True,          # بستن popup/cookie banner
        process_iframes=True,
        word_count_threshold=1,
        magic=args.magic,
        verbose=False,
    )

    if args.depth > 0:
        from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
        from crawl4ai.deep_crawling.filters import ContentTypeFilter, DomainFilter, FilterChain
        # دامنه مجاز بعداً در crawl_one ست می‌شود (per start URL)
        kwargs["_deep"] = (BFSDeepCrawlStrategy, FilterChain, DomainFilter, ContentTypeFilter)
    return kwargs  # type: ignore[return-value]


async def crawl_one(crawler: AsyncWebCrawler, url: str, base_kwargs: dict[str, Any], args,
                    sem: asyncio.Semaphore, out_dir: Path) -> int:
    kwargs = dict(base_kwargs)
    deep = kwargs.pop("_deep", None)
    if deep:
        BFS, FilterChain, DomainFilter, ContentTypeFilter = deep
        domain = urlparse(url).netloc
        kwargs["deep_crawl_strategy"] = BFS(
            max_depth=args.depth,
            include_external=False,
            max_pages=args.max_pages,
            filter_chain=FilterChain([
                DomainFilter(allowed_domains=[domain]),
                ContentTypeFilter(allowed_types=["text/html"]),
            ]),
        )
    config = CrawlerRunConfig(**kwargs)

    async with sem:
        results: list = []
        for attempt in range(1, args.retries + 2):
            try:
                results = list(await crawler.arun(url=url, config=config))
            except Exception as e:  # noqa: BLE001
                print(f"[ERROR] {url}: {e}", file=sys.stderr)
                results = []
            if any(r.success for r in results):
                break
            if attempt <= args.retries:
                print(f"[RETRY] {url} (attempt {attempt}/{args.retries})", file=sys.stderr)
                await asyncio.sleep(2 * attempt)

    saved = 0
    for res in list(results):
        if not res.success:
            print(f"[FAIL ] {res.url}: {getattr(res, 'error_message', '')}", file=sys.stderr)
            continue
        record = build_page_record(res, args)

        record = build_page_record(res, args)
        if record["notice_images"]:
            await save_notice_images(record, args, out_dir)
        slug = save_record(record, out_dir)

        slug = save_record(record, out_dir)
        saved += 1
        print(f"[ OK  ] {res.url}  ->  {slug}  "
              f"({record['word_count']} words, {len(record['tables'])} tables, "
              f"{len(record['repeated_items'])} item-groups)")
    return saved


async def main_async(args) -> None:
    urls = list(args.urls)
    if args.urls_file:
        urls += [l.strip() for l in Path(args.urls_file).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith("#")]
    urls = [u if re.match(r"^https?://", u) else f"https://{u}" for u in dict.fromkeys(urls)]
    if not urls:
        sys.exit("No URLs given. Usage: python general_crawler.py https://example.com")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    browser_kwargs: dict[str, Any] = dict(headless=not args.headed, verbose=False,
                                          java_script_enabled=True)
    if args.user_agent:  # پاس دادن None باعث خطا در نسخه‌های جدید crawl4ai می‌شود
        browser_kwargs["user_agent"] = args.user_agent
    if args.proxy:  # مثال: http://127.0.0.1:10809  یا  socks5://127.0.0.1:10808
        browser_kwargs["extra_args"] = [f"--proxy-server={args.proxy}"]
    browser_cfg = BrowserConfig(**browser_kwargs)
    base_kwargs = make_run_config(args)
    sem = asyncio.Semaphore(args.concurrency)

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        counts = await asyncio.gather(
            *(crawl_one(crawler, u, base_kwargs, args, sem, out_dir) for u in urls))
    print(f"\nDone: {sum(counts)} page(s) saved in '{out_dir}/'")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="General-purpose crawler built on Crawl4AI")
    p.add_argument("urls", nargs="*", help="one or more URLs")
    p.add_argument("--urls-file", help="text file with one URL per line")
    p.add_argument("-o", "--output", default="../../data/raw/crawl_data", help="output directory")
    p.add_argument("--depth", type=int, default=0, help="BFS depth inside the same domain (0 = single page)")
    p.add_argument("--max-pages", type=int, default=20, help="page cap for deep crawl")
    p.add_argument("--concurrency", type=int, default=2, help="parallel start URLs")
    p.add_argument("--timeout", type=int, default=60, help="page timeout (seconds)")
    p.add_argument("--delay", type=float, default=1.5, help="extra wait for JS rendering (seconds)")
    p.add_argument("--max-links", type=int, default=300)
    p.add_argument("--max-images", type=int, default=100)
    p.add_argument("--raw-markdown", action="store_true", help="also store unfiltered markdown in JSON")
    p.add_argument("--magic", action="store_true", help="Crawl4AI magic mode (anti-bot tricks)")
    p.add_argument("--user-agent", help="custom User-Agent")
    p.add_argument("--proxy", help="proxy for the browser, e.g. http://127.0.0.1:10809 or socks5://127.0.0.1:10808")
    p.add_argument("--headed", action="store_true", help="show the browser window (useful for debugging)")
    p.add_argument("--wait-until", default="domcontentloaded",
                   choices=["commit", "domcontentloaded", "load", "networkidle"],
                   help="navigation completion event")
    p.add_argument("--retries", type=int, default=2, help="retries per URL on failure")

    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))