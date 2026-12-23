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
  - اختیاری: OCR تصاویر صفحه (مثل اطلاعیه‌های اسکن‌شده) با --ocr
      نصب EasyOCR (پیش‌فرض):  pip install easyocr
      یا Tesseract:  pip install pytesseract  +  نصب برنامهٔ Tesseract با داده‌ی زبان fas
      خروجی: images/<slug>/ (تصاویر)، ocr/<slug>.md (متن) و فیلدهای ocr / ocr_text در JSON
  - اختیاری: استخراج هوشمند با LLM (مثلاً Ollama لوکال) با --llm
  - اختیاری: خزش عمقی داخل همان دامنه با --depth

نصب:
    pip install -U crawl4ai
    crawl4ai-setup

نمونه‌ها:
    python general_crawler.py https://example.com
    python general_crawler.py https://a.com https://b.com -o out
    python general_crawler.py --urls-file urls.txt --concurrency 3
    python general_crawler.py https://example.com/blog --depth 2 --max-pages 30
    python general_crawler.py https://example.com --llm ollama/qwen2.5:3b
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import re
import sys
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
# Optional LLM extraction (works with local Ollama or any LiteLLM provider)
# ----------------------------------------------------------------------------

def build_llm_strategy(provider: str, api_token: str | None, instruction: str | None):
    from pydantic import BaseModel, Field
    from crawl4ai import LLMConfig, LLMExtractionStrategy

    class Item(BaseModel):
        name: str | None = Field(None, description="نام/عنوان آیتم")
        description: str | None = None
        price: str | None = None
        date: str | None = None
        url: str | None = None

    class GenericPage(BaseModel):
        page_type: str = Field(..., description="article, product_list, product, notice, table, other, ...")
        title: str | None = None
        summary: str | None = Field(None, description="خلاصه کوتاه صفحه به زبان خود صفحه")
        main_points: list[str] = Field(default_factory=list)
        items: list[Item] = Field(default_factory=list, description="آیتم‌های تکراری صفحه")

    default_instruction = (
        "From the page content, extract the main information as JSON matching the schema. "
        "Keep the original language (do not translate). Copy numbers, dates and prices exactly. "
        "Do not invent anything that is not in the text. Ignore menus, ads and footers."
    )
    return LLMExtractionStrategy(
        llm_config=LLMConfig(provider=provider, api_token=api_token),
        schema=GenericPage.model_json_schema(),
        extraction_type="schema",
        instruction=instruction or default_instruction,
        input_format="fit_markdown",
        apply_chunking=True,
        chunk_token_threshold=1500,
        overlap_rate=0.1,
        extra_args={"temperature": 0.0, "max_tokens": 2000},
    )


# ----------------------------------------------------------------------------
# OCR (optional): download page images and extract text from them
# ----------------------------------------------------------------------------

_OCR_STATE: dict[str, Any] = {"reader": None, "key": None, "disabled": False}
_OCR_LOCK: asyncio.Lock | None = None
IMG_EXT_RE = re.compile(r"\.(png|jpe?g|webp|bmp|tiff?)(\?.*)?$", re.I)
SKIP_URL_WORDS = ("logo", "icon", "sprite", "avatar", "favicon", "emoji", "placeholder")
# وردپرس: image-300x200.jpg  ->  image.jpg (نسخهٔ اصلی)
WP_THUMB_RE = re.compile(r"-\d{2,4}x\d{2,4}(?=\.[A-Za-z]{3,4}(?:\?.*)?$)")
TESS_LANGS = {"fa": "fas", "en": "eng", "ar": "ara"}
DEFAULT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def extract_linked_images(soup: BeautifulSoup, base_url: str) -> list[dict[str, str]]:
    """لینک‌هایی که مستقیم به فایل تصویر اشاره می‌کنند (معمولاً نسخهٔ کامل تصویر)."""
    out = []
    for a in soup.find_all("a", href=True):
        if not IMG_EXT_RE.search(a["href"]):
            continue
        u = abs_url(base_url, a["href"])
        if u:
            img = a.find("img")
            alt = clean(a.get_text(" ")) or clean(img.get("alt") if img else "")
            out.append({"src": u, "alt": alt[:200], "desc": ""})
    return out


def _download(url: str, referer: str, user_agent: str | None, proxy: str | None,
              timeout: int = 30) -> bytes:
    import requests  # از وابستگی‌های crawl4ai است (برای socks5 نیاز به: pip install pysocks)
    headers = {"User-Agent": user_agent or DEFAULT_UA, "Referer": referer,
               "Accept": "image/*,*/*;q=0.8"}
    proxies = {"http": proxy, "https": proxy} if proxy else None
    r = requests.get(url, headers=headers, timeout=timeout, proxies=proxies)
    r.raise_for_status()
    return r.content


def _open_image(data: bytes):
    from PIL import Image
    img = Image.open(io.BytesIO(data))
    img.load()
    if img.mode in ("RGBA", "LA", "P"):  # شفافیت → پس‌زمینهٔ سفید
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "white")
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def _init_ocr(args):
    if args.ocr_engine == "easyocr":
        import easyocr  # pip install easyocr  (بار اول مدل‌ها دانلود می‌شوند)
        langs = [l.strip() for l in args.ocr_langs.split(",") if l.strip()]
        return easyocr.Reader(langs, gpu=args.ocr_gpu, verbose=False)
    import pytesseract  # pip install pytesseract + نصب برنامهٔ Tesseract و داده‌ی fas
    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
    return pytesseract


def _run_ocr(img, args) -> str:
    key = (args.ocr_engine, args.ocr_langs, args.ocr_gpu, args.tesseract_cmd)
    if _OCR_STATE["key"] != key:
        _OCR_STATE.update(reader=_init_ocr(args), key=key)
    reader = _OCR_STATE["reader"]

    if args.ocr_engine == "easyocr":
        import numpy as np
        lines = reader.readtext(np.array(img), detail=0, paragraph=True)
        return "\n".join(l.strip() for l in lines if l and l.strip())

    from PIL import ImageOps
    gray = ImageOps.grayscale(img)
    if gray.width < 1000:  # بزرگ‌کردن تصویرهای کوچک دقت Tesseract را بالا می‌برد
        gray = gray.resize((1000, int(gray.height * 1000 / gray.width)))
    lang = "+".join(TESS_LANGS.get(l.strip(), l.strip()) for l in args.ocr_langs.split(",") if l.strip())
    return reader.image_to_string(gray, lang=lang).strip()


async def ocr_page_images(record: dict[str, Any], args, out_dir: Path) -> list[dict[str, Any]]:
    """تصاویر صفحه را دانلود، ذخیره و OCR می‌کند. متن کل در record['ocr_text'] قرار می‌گیرد."""
    global _OCR_LOCK
    if _OCR_STATE["disabled"]:
        return []
    if _OCR_LOCK is None:
        _OCR_LOCK = asyncio.Lock()  # فقط یک OCR هم‌زمان (Reader ترد-سیف نیست و RAM/VRAM محدود است)

    page_url = record["final_url"] or record["url"]
    slug = slugify_url(page_url)
    img_dir = out_dir / "images" / slug
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    done = attempts = 0

    for im in record["images"]:
        if done >= args.ocr_max_images or attempts >= args.ocr_max_images * 4:
            break
        src = im["src"]
        low = src.lower()
        if re.search(r"\.(svg|gif|ico)(\?.*)?$", low) or any(w in low for w in SKIP_URL_WORDS):
            continue

        candidates = [src]
        full = WP_THUMB_RE.sub("", src)
        if full != src:
            candidates.insert(0, full)  # اول نسخهٔ اصلی، اگر نبود thumbnail

        data, used, err = None, src, ""
        for u in candidates:
            attempts += 1
            try:
                data = await asyncio.to_thread(_download, u, page_url, args.user_agent, args.proxy)
                used = u
                break
            except Exception as e:  # noqa: BLE001
                err = str(e)[:200]
        if data is None:
            results.append({"src": src, "error": f"download failed: {err}"})
            continue

        digest = hashlib.sha1(data).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)

        try:
            img = await asyncio.to_thread(_open_image, data)
        except Exception:  # noqa: BLE001
            results.append({"src": used, "error": "not a decodable image"})
            continue
        if img.width < args.ocr_min_size or img.height < args.ocr_min_size:
            continue  # آیکن/لوگو/تصویر خیلی کوچک

        ext = Path(urlparse(used).path).suffix.lower()
        ext = ext if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff") else ".jpg"
        img_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{done + 1:02d}_{digest[:8]}{ext}"
        (img_dir / fname).write_bytes(data)

        async with _OCR_LOCK:
            try:
                text = await asyncio.to_thread(_run_ocr, img, args)
            except ImportError as e:
                print(f"[OCR  ] dependency missing for '{args.ocr_engine}': {e}", file=sys.stderr)
                _OCR_STATE["disabled"] = True
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)[:200]
                print(f"[OCR  ] {used}: {msg}", file=sys.stderr)
                results.append({"src": used, "file": f"images/{slug}/{fname}", "error": f"ocr failed: {msg}"})
                continue

        done += 1
        results.append({
            "src": used, "file": f"images/{slug}/{fname}",
            "width": img.width, "height": img.height,
            "engine": args.ocr_engine, "chars": len(text), "text": text,
        })

    record["ocr_text"] = "\n\n".join(f"### {r['src']}\n\n{r['text']}" for r in results if r.get("text"))
    return results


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
        "word_count": len((fit_md or raw_md).split()),
    }
    if args.ocr:  # لینک‌های مستقیم به تصویر کامل (مثلاً کلیک روی thumbnail) اولویت دارند
        known = {i["src"] for i in record["images"]}
        extra = [li for li in extract_linked_images(soup, url) if li["src"] not in known]
        record["images"] = extra + record["images"]
    if args.raw_markdown:
        record["markdown_raw"] = raw_md

    if args.llm:
        extracted = getattr(res, "extracted_content", None)
        try:
            record["llm_extraction"] = json.loads(extracted) if extracted else None
        except (json.JSONDecodeError, TypeError):
            record["llm_extraction"] = extracted
    return record


def save_record(record: dict[str, Any], out_dir: Path) -> str:
    slug = slugify_url(record["final_url"] or record["url"])
    (out_dir / "json").mkdir(parents=True, exist_ok=True)
    (out_dir / "markdown").mkdir(parents=True, exist_ok=True)
    (out_dir / "json" / f"{slug}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "markdown" / f"{slug}.md").write_text(record["markdown"] or "", encoding="utf-8")
    if record.get("ocr_text"):
        (out_dir / "ocr").mkdir(parents=True, exist_ok=True)
        (out_dir / "ocr" / f"{slug}.md").write_text(record["ocr_text"], encoding="utf-8")
    with (out_dir / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "url": record["final_url"], "title": record["metadata"].get("title"),
            "status": record["status_code"], "words": record["word_count"], "file": slug,
        }, ensure_ascii=False) + "\n")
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
    if args.llm:
        kwargs["extraction_strategy"] = build_llm_strategy(args.llm, args.llm_token, args.llm_instruction)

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
        ocr_note = ""
        if args.ocr:
            record["ocr"] = await ocr_page_images(record, args, out_dir)
            n_ok = sum(1 for r in record["ocr"] if r.get("text"))
            ocr_note = f", {n_ok} OCR image(s)"
        slug = save_record(record, out_dir)
        saved += 1
        print(f"[ OK  ] {res.url}  ->  {slug}  "
              f"({record['word_count']} words, {len(record['tables'])} tables, "
              f"{len(record['repeated_items'])} item-groups{ocr_note})")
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
    p.add_argument("-o", "--output", default="crawl_output", help="output directory")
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
    # OCR
    p.add_argument("--ocr", action="store_true", help="download page images and OCR them")
    p.add_argument("--ocr-engine", choices=["easyocr", "tesseract"], default="easyocr")
    p.add_argument("--ocr-langs", default="fa,en", help="comma-separated language codes (fa,en,ar)")
    p.add_argument("--ocr-gpu", action="store_true", help="use GPU for EasyOCR (default CPU)")
    p.add_argument("--ocr-max-images", type=int, default=10, help="max images OCR'd per page")
    p.add_argument("--ocr-min-size", type=int, default=200,
                   help="skip images smaller than this (px) in width or height")
    p.add_argument("--tesseract-cmd", help=r"path to tesseract.exe, e.g. C:\Program Files\Tesseract-OCR\tesseract.exe")
    p.add_argument("--llm", help="LLM provider for smart extraction, e.g. ollama/qwen2.5:3b or openai/gpt-4o-mini")
    p.add_argument("--llm-token", help="API token (not needed for Ollama)")
    p.add_argument("--llm-instruction", help="custom extraction instruction for the LLM")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))