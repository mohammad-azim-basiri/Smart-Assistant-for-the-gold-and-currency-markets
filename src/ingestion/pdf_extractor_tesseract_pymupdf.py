import io
import unicodedata

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

import re
import unicodedata

import fitz

# فقط اگر در ویندوز Tesseract در PATH نیست، مسیر را بده:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def get_tables(page):
    """جدول‌های یک صفحه (از لایهٔ متنی PDF)."""
    return [t.extract() for t in page.find_tables().tables]




def fix_persian(text):
    # نقطه/ویرگول چسبیده به فاصله را مرتب کن
    text = re.sub(r"\s+([.،؛:!؟])(?=\s|$)", r"\1", text)
    # حذف نیم‌فاصله‌های اضافی کنار فاصله
    text = text.replace("\u200c ", " ").replace(" \u200c", " ")
    # اصلاح چند خطای رایج
    fixes = {"طال": "طلا", "سو الت": "سوالات"}
    for wrong, right in fixes.items():
        text = text.replace(wrong, right)
    return text


def extract_text_layer(path):
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text(sort=True)
            text = unicodedata.normalize("NFKC", text)
            text = fix_persian(text)  # اینجا متن خام را می‌دهی و متن اصلاح‌شده را می‌گیری
            pages.append({
                "page": i,
                "text": text,
                "tables": [t.extract() for t in page.find_tables().tables],
            })
    return pages



# tesseract
def extract_ocr(path, dpi=300):
    """روش ۲: تبدیل صفحه به تصویر و OCR فارسی."""
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img, lang="fas")
            pages.append({
                "page": i,
                "text": text,
                "tables": get_tables(page),
            })
    return pages


def extract_pdf(path, method="ocr"):
    if method == "text":
        return extract_text_layer(path)
    if method == "ocr":
        return extract_ocr(path)
    raise ValueError("method باید 'text' یا 'ocr' باشد")


def save_output(pages, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for p in pages:
            f.write(f"--- صفحه {p['page']} ---\n")
            f.write(p["text"] + "\n")
            for t in p["tables"]:
                f.write("جدول:\n")
                for row in t:
                    f.write(str(row) + "\n")


if __name__ == "__main__":
    root = "../../data/"
    path = root + "Effect of Gold on Male Reproductive Physiology A Literature.pdf"

    save_output(extract_pdf(path, method="text"), "../../data/raw/output_text.txt")
    save_output(extract_pdf(path, method="ocr"), "../../data/raw/output_ocr.txt")

