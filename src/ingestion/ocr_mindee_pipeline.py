"""Mindee OCR: one subfolder = one document, images in it = document pages.

Install:
    pip install mindee jdatetime

Run (PowerShell):
    $env:MINDEE_API_KEY = "YOUR_API_KEY"
    python ocr_mindee_pipeline.py

Outputs under data/interim/image_processing/:
    documents.jsonl          One compact record per document/folder
    pages.jsonl              One compact record per image/page
    raw_mindee/               Original Mindee responses (separate JSON files)
    processing_errors.jsonl  Failed images

Structured Mindee fields are the canonical values. Raw OCR text is not used to
replace them. No chunking, general text normalization, or expiry inference is
performed here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from mindee import PathInput
from mindee.v2 import Client, ExtractionParameters, ExtractionResponse

try:
    import jdatetime
except ImportError:
    jdatetime = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = PROJECT_ROOT / "data/raw/crawl_data/images"
DEFAULT_OUTPUT = PROJECT_ROOT / "data/raw/crawl_data/interim/image_processing/documents.jsonl"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Keep only the Mindee fields needed to identify and understand a document.
FIELD_PATHS = (
    "union_name",
    "registration_number",
    "issue_date",
    "letter_number",
    "announcement_number",
    "directive_subject",
    "directive_body",
    "referenced_authorities",
    "legal_citations",
    "signatory.signatory_name",
    "signatory.signatory_title",
)
DIGIT_MAP = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"
)


def to_plain(value: Any) -> Any:
    """Convert Mindee SDK objects to JSON-compatible values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    for method_name in ("model_dump", "to_dict", "dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                return to_plain(method())
            except Exception:
                pass
    attrs = getattr(value, "__dict__", None)
    if isinstance(attrs, dict):
        return {k: to_plain(v) for k, v in attrs.items() if not k.startswith("_")}
    return str(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_id(value: str, prefix: str) -> str:
    return f"{prefix}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:24]}"


def natural_key(value: str) -> tuple:
    """Natural sorting: Image_2 comes before Image_10."""
    return tuple((1, int(x)) if x.isdigit() else (0, x.casefold())
                 for x in re.split(r"(\d+)", value))


def get_field_node(fields: dict, path: str) -> Any:
    node: Any = fields
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        nested = node.get("fields")
        node = nested.get(part) if isinstance(nested, dict) and part in nested else node.get(part)
    return node


def compact_field(node: Any) -> Any:
    """Keep only value, confidence and locations; discard Mindee's extra metadata."""
    if not isinstance(node, dict):
        return None if node is None else {"value": node, "confidence": None, "locations": []}

    if isinstance(node.get("items"), list):
        items = []
        for item in node["items"]:
            if isinstance(item, dict) and item.get("value") is not None:
                items.append({
                    "value": item["value"],
                    "confidence": item.get("confidence"),
                    "locations": item.get("locations") or [],
                })
        return items

    if node.get("value") is None:
        return None
    return {
        "value": node["value"],
        "confidence": node.get("confidence"),
        "locations": node.get("locations") or [],
    }


def select_fields(fields: Any) -> dict:
    if not isinstance(fields, dict):
        return {}
    selected = {}
    for path in FIELD_PATHS:
        value = compact_field(get_field_node(fields, path))
        if value is not None and value != []:
            selected[path] = value
    return selected


def get_value(fields: dict, name: str) -> Any:
    field = fields.get(name)
    return field.get("value") if isinstance(field, dict) else None


def get_list_values(pages: list[dict], name: str) -> list[str]:
    values = []
    for page in pages:
        items = page.get("extracted_fields", {}).get(name, [])
        if isinstance(items, list):
            for item in items:
                value = item.get("value") if isinstance(item, dict) else None
                if value is not None and str(value).strip() and str(value) not in values:
                    values.append(str(value).strip())
    return values


def validate_date(raw: Any) -> dict:
    """Validate the structured issue_date; convert Jalali dates to Gregorian ISO."""
    if raw is None or not str(raw).strip():
        return {"raw": None, "iso": None, "calendar": None, "validation_status": "missing"}

    raw = str(raw).strip()
    normalized = raw.translate(DIGIT_MAP)
    match = re.search(r"(?<!\d)(\d{4})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{1,2})(?!\d)", normalized)
    if not match:
        return {"raw": raw, "iso": None, "calendar": None, "validation_status": "invalid"}

    year, month, day = map(int, match.groups())
    calendar = "jalali" if 1300 <= year <= 1499 else "gregorian"
    try:
        if calendar == "jalali":
            if jdatetime is None:
                return {
                    "raw": raw, "iso": None, "calendar": calendar,
                    "validation_status": "conversion_unavailable",
                }
            converted = jdatetime.date(year, month, day).togregorian()
        else:
            converted = date(year, month, day)
        return {"raw": raw, "iso": converted.isoformat(), "calendar": calendar,
                "validation_status": "valid"}
    except (ValueError, OverflowError):
        return {"raw": raw, "iso": None, "calendar": calendar, "validation_status": "invalid"}


def load_cached_pages(path: Path) -> dict:
    """Reuse successful OCR results when image content and model are unchanged."""
    cached = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                    if record.get("page_id"):
                        cached[record["page_id"]] = record
                except json.JSONDecodeError:
                    pass
    return cached


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def discover_folders(root: Path) -> list[tuple[str, Path, list[Path]]]:
    """Each direct subfolder is one document; its images are ordered pages."""
    groups = []
    folders = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.casefold())
    for folder in folders:
        images = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        images.sort(key=lambda p: natural_key(p.relative_to(folder).as_posix()))
        if images:
            groups.append((folder.name, folder, images))

    # If there are images directly in images-root, treat them as one document.
    root_images = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if root_images:
        root_images.sort(key=lambda p: natural_key(p.name))
        groups.append((root.name, root, root_images))
    return groups


def run_mindee(client: Client, image_path: Path, model_id: str) -> tuple[dict, Any]:
    params = ExtractionParameters(
        model_id=model_id, rag=None, raw_text=True, polygon=True, confidence=True
    )
    response = client.enqueue_and_get_result(
        ExtractionResponse, PathInput(str(image_path)), params
    )
    inference = getattr(response, "inference", None)
    if inference is None and isinstance(response, dict):
        inference = response.get("inference")
    if inference is None:
        raise RuntimeError("پاسخ Mindee فاقد inference است.")

    inference_data = to_plain(inference)
    result = inference_data.get("result", inference_data) if isinstance(inference_data, dict) else {}
    fields = result.get("fields", {}) if isinstance(result, dict) else {}
    return select_fields(fields), to_plain(response)


def build_document(folder_name: str, folder_rel: str, document_id: str,
                   pages: list[dict], model_id: str) -> dict:
    successful = [p for p in pages if p["processing_status"] == "success"]
    hashes = "|".join(p.get("image_sha256") or "" for p in successful)
    document_hash = hashlib.sha256(hashes.encode("utf-8")).hexdigest()

    def first_value(field_name: str) -> Any:
        for page in successful:
            value = get_value(page.get("extracted_fields", {}), field_name)
            if value is not None and str(value).strip():
                return value
        return None

    # Structured issue_date is the source of truth; raw_text is not consulted.
    date_candidates = []
    for page in successful:
        value = get_value(page.get("extracted_fields", {}), "issue_date")
        if value is not None and str(value).strip() and str(value) not in date_candidates:
            date_candidates.append(str(value).strip())
    issue_date = validate_date(date_candidates[0] if date_candidates else None)
    if len(date_candidates) > 1:
        issue_date.update({"iso": None, "validation_status": "conflict", "candidates": date_candidates})

    # This is page assembly only, not text normalization.
    body = [str(get_value(p.get("extracted_fields", {}), "directive_body")).strip()
            for p in successful
            if get_value(p.get("extracted_fields", {}), "directive_body")]
    subject = first_value("directive_subject")
    announcement = first_value("announcement_number")
    publisher = first_value("union_name")
    failures = len(pages) - len(successful)

    return {
        "document_id": document_id,
        "source_id": folder_name,
        "source_folder": folder_rel,
        "document_hash": document_hash,
        "page_count": len(pages),
        "successful_page_count": len(successful),
        "failed_page_count": failures,
        "pages": [{
            "page_id": p["page_id"], "page_number": p["page_number"],
            "image_path": p["image_path"], "processing_status": p["processing_status"],
        } for p in pages],
        "metadata": {
            "title": subject or announcement or folder_name,
            "publisher": publisher,
            "announcement_number": announcement,
            "letter_number": first_value("letter_number"),
            "registration_number": first_value("registration_number"),
            "issue_date": issue_date,
        },
        "content": {
            "directive_subject": subject,
            "directive_body": "\n\n".join(body),
        },
        "references": {
            "authorities": get_list_values(successful, "referenced_authorities"),
            "legal_citations": get_list_values(successful, "legal_citations"),
        },
        "signatory": {
            "name": first_value("signatory.signatory_name"),
            "title": first_value("signatory.signatory_title"),
        },
        "assembly": {"method": "same_folder", "page_order": "natural_filename_order"},
        "processing": {
            "provider": "mindee", "model_id": model_id,
            "status": "success" if failures == 0 else "partial_success" if successful else "failed",
            "processed_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def process_images(images_root: Path, output: Path, api_key: str, model_id: str,
                   pages_output: Path | None = None, raw_dir: Path | None = None,
                   errors_output: Path | None = None) -> dict:
    if not images_root.is_dir():
        raise NotADirectoryError(f"پوشه تصاویر پیدا نشد: {images_root}")

    pages_output = pages_output or output.with_name("pages.jsonl")
    raw_dir = raw_dir or output.parent / "raw_mindee"
    errors_output = errors_output or output.with_name("processing_errors.jsonl")
    raw_dir.mkdir(parents=True, exist_ok=True)

    cache = load_cached_pages(pages_output)
    client = Client(api_key)
    page_records, documents, errors = [], [], []
    stats = {"documents_found": 0, "images_found": 0, "ocr_processed": 0,
             "skipped_unchanged": 0, "failed_images": 0}

    groups = discover_folders(images_root)
    stats["documents_found"] = len(groups)

    for folder_name, folder, image_paths in groups:
        folder_rel = "." if folder == images_root else folder.relative_to(images_root).as_posix()
        document_id = make_id(folder_rel, "doc")
        current_pages = []
        stats["images_found"] += len(image_paths)

        for page_number, image_path in enumerate(image_paths, start=1):
            relative_path = image_path.relative_to(images_root).as_posix()
            page_id = make_id(relative_path, "page")
            try:
                image_hash = sha256_file(image_path)
                old = cache.get(page_id)
                if (old and old.get("image_sha256") == image_hash
                        and old.get("ocr_model_id") == model_id
                        and old.get("processing_status") == "success"):
                    page = dict(old)
                    page.update({"document_id": document_id, "page_number": page_number})
                    stats["skipped_unchanged"] += 1
                else:
                    print(f"OCR: {relative_path}")
                    extracted_fields, raw_response = run_mindee(client, image_path, model_id)
                    raw_path = raw_dir / document_id / f"{page_id}_{image_hash[:12]}.json"
                    save_json(raw_path, raw_response)
                    page = {
                        "page_id": page_id,
                        "document_id": document_id,
                        "page_number": page_number,
                        "image_path": relative_path,
                        "image_sha256": image_hash,
                        "ocr_provider": "mindee",
                        "ocr_model_id": model_id,
                        "raw_response_path": str(raw_path),
                        "extracted_fields": extracted_fields,
                        "processing_status": "success",
                        "ocr_processed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    stats["ocr_processed"] += 1
                current_pages.append(page)
                page_records.append(page)
            except Exception as exc:
                stats["failed_images"] += 1
                failed = {
                    "page_id": page_id, "document_id": document_id,
                    "page_number": page_number, "image_path": relative_path,
                    "image_sha256": None, "ocr_model_id": model_id,
                    "processing_status": "failed", "error": str(exc),
                }
                current_pages.append(failed)
                page_records.append(failed)
                errors.append({"page_id": page_id, "image_path": relative_path,
                               "error_type": type(exc).__name__, "error": str(exc)})

        documents.append(build_document(folder_name, folder_rel, document_id, current_pages, model_id))

    # Rewrite current snapshots so removed/updated images do not leave stale records.
    write_jsonl(pages_output, page_records)
    write_jsonl(output, documents)
    write_jsonl(errors_output, errors)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mindee OCR: one folder = one multi-page document")
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="فایل اسناد تجمیع‌شده؛ یک رکورد برای هر فولدر")
    parser.add_argument("--pages-output", type=Path, default=None)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--errors", type=Path, default=None)
    parser.add_argument("--model-id", default="92527af3-72ca-4748-9e2c-94397d5b303f")
    args = parser.parse_args()

    api_key = os.getenv("MINDEE_API_KEY")
    if not api_key:
        raise EnvironmentError("متغیر محیطی MINDEE_API_KEY تنظیم نشده است.")
    if jdatetime is None:
        print("Warning: jdatetime is not installed; Jalali dates cannot be converted to Gregorian.")

    result = process_images(args.images_root, args.output, api_key, args.model_id,
                            args.pages_output, args.raw_dir, args.errors)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
