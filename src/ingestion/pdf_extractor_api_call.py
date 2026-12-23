# pip install requests
import os, json, base64, time
import requests

API_KEY = os.environ["OPENROUTER_API_KEY"]
URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "nvidia/nemotron-3.5-super-vl:free"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

PROMPT = """تمام محتوای این PDF را استخراج کن.
خروجی را فقط به‌صورت JSON معتبر بده، بدون توضیح و بدون ```:
{"pages": [{"page": 1, "text": "...", "tables": [{"headers": [...], "rows": [[...]]}]}]}
قوانین:
- متن را کامل و بدون خلاصه‌سازی بنویس.
- هر جدول را جدا و با همان ترتیب سطر و ستون بیاور.
- عددها و تاریخ‌ها را دقیقاً مثل سند بنویس، چیزی حدس نزن.
- اگر صفحه جدول ندارد، tables را [] بگذار."""


def extract_pdf(path, engine="pdf-text", retries=3):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
        # print(b64)

    payload = {
        "model": MODEL,
        "temperature": 0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "file", "file": {
                    "filename": os.path.basename(path),
                    "file_data": f"data:application/pdf;base64,{b64}",
                }},
            ],
        }],
        "plugins": [{"id": "file-parser", "pdf": {"engine": engine}}],
    }

    for attempt in range(retries):
        resp = requests.post(URL, headers=HEADERS, data=json.dumps(payload), timeout=300)
        if resp.status_code == 429:          # سقف نرخ درخواست مدل رایگان
            time.sleep(10 * (attempt + 1))
            continue
        resp.raise_for_status()
        break
    else:
        return {"error": "rate_limited"}

    raw = resp.json()["choices"][0]["message"]["content"]
    clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"error": "bad_json", "raw": raw}


if __name__ == "__main__":
    result = extract_pdf("1 page.pdf")
    with open("output.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved output.json")