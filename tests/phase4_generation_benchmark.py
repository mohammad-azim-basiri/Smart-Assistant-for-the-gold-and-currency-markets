import json
import re
import time
from types import SimpleNamespace
import src.rag.generator as gen
from src.rag.query_rewriter import ROOT

CASES = ROOT / "data/benchmark/generation_dev_v1.jsonl"
OUT = ROOT / "results/phase4_generation/phase-4-runs.jsonl"
PROMPTS = {
    "system-v1": ROOT / "docs/prompts/system-v1.md",
    "system-v2": ROOT / "docs/prompts/system-v2.md",
}


def load_prompt(path):
    text = path.read_text(encoding="utf-8")
    return re.search(r"```text\s*(.*?)\s*```", text, re.DOTALL).group(1)


def load_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    prompts = {k: load_prompt(p) for k, p in PROMPTS.items()}
    cases = load_jsonl(CASES)
    done = {(r["id"], r["prompt"]) for r in load_jsonl(OUT)}
    generator = gen.Generator()
    import os
    from openai import OpenAI

    generator.client = OpenAI(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=os.environ["GEMINI_API_KEY"].strip(),
        timeout=90.0,
    )
    generator.model = "gemini-3.5-flash-lite"
    OUT.parent.mkdir(parents=True, exist_ok=True)

    try:
        for case in cases:
            points = [SimpleNamespace(payload=p) for p in case["context"]]
            for version, text in prompts.items():
                if (case["id"], version) in done:
                    continue
                # Generator این متغیر سراسری را موقع تولید می‌خواند
                gen.SYSTEM_PROMPT = text
                try:
                    result = generator.generate(case["query"], points)
                except RuntimeError as e:
                    print(case["id"], version, "ERROR:", e)
                    if "429" in str(e):
                        print("سقف درخواست؛ بعداً دوباره اجرا کنید.")
                        return
                    continue

                row = {
                    "id": case["id"], "prompt": version,
                    "query": case["query"], "expected": case["expected"],
                    "model": generator.model, "answer": result.answer,
                    "finish_reason": result.finish_reason,
                    "unknown_citations": result.unknown_citations,
                    "latency_ms": result.latency_ms, "usage": result.usage,
                    "context": case["context"],
                }
                with OUT.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(case["id"], version, result.finish_reason)
                time.sleep(4)
    finally:
        generator.close()


if __name__ == "__main__":
    main()