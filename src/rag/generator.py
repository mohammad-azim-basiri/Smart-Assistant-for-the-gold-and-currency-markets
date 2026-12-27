
import os
import re
from pathlib import Path
from dataclasses import dataclass
import time
from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]


load_dotenv(PROJECT_ROOT / ".env", override=True)


def load_system_prompt():

    prompt_path = PROJECT_ROOT / "docs" / "prompts" / "system-v1.md"

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"System prompt not found: {prompt_path}"
        )

    content = prompt_path.read_text(encoding="utf-8")

    match = re.search(
        r"## متن System Prompt\s*```text\s*(.*?)\s*```",
        content,
        re.DOTALL
    )

    if not match:
        raise ValueError(
            "System prompt section not found in system-v1.md"
        )

    return match.group(1).strip()


SYSTEM_PROMPT = load_system_prompt()


@dataclass
class GenerationResult:
    answer: str
    cited_sources: list
    retrieved_sources: list
    unknown_citations: list
    finish_reason: str | None = None
    usage: dict | None = None
    latency_ms: float = 0.0


class Generator:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")
        self.model = os.getenv("GEMINI_MODEL")

        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is missing")

        if not self.model:
            raise ValueError("GEMINI_MODEL is missing")

        self.client = OpenAI(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=api_key.strip(),
            timeout=90.0,
            max_retries=2
        )

    @staticmethod
    def _build_context(points):

        context_parts = []
        source_map = {}

        for index, point in enumerate(points, start=1):

            payload = point.payload or {}

            citation_id = f"C{index}"

            source = {
                "citation": citation_id,
                "chunk_id": payload.get("chunk_id"),
                "source_id": payload.get("source_id"),
                "source_title": payload.get("source_title"),
                "section_path": payload.get("section_path")
            }

            source_map[citation_id] = source

            content = payload.get("content", "")

            section = payload.get("section_path", [])
            if isinstance(section, list):
                section = " / ".join(section)

            context_parts.append(
                f"""
[{citation_id}]
عنوان سند: {source["source_title"]}
شناسه سند: {source["source_id"]}
شناسه چانک: {source["chunk_id"]}
مسیر بخش: {section}

متن:
{content}
"""
            )

        context = "\n\n".join(context_parts)

        return context, source_map

    def generate(self,query: str,retrieved_points: list) -> GenerationResult:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if not retrieved_points:
            return GenerationResult(
                answer="اطلاعات کافی برای پاسخ‌گویی در اسناد بازیابی‌شده وجود ندارد.",
                cited_sources=[],
                retrieved_sources=[],
                unknown_citations=[]
            )

        context, source_map = self._build_context(
            retrieved_points
        )

        user_prompt = f"""
سؤال کاربر:

{query}

اسناد بازیابی‌شده:

{context}

بر اساس قوانین سیستم و فقط با استفاده از
اسناد بالا به سؤال کاربر پاسخ بده.
"""

        
        try:
            generation_started = time.perf_counter()

            response = self.client.chat.completions.create(model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=0.1,
                max_tokens=2500
            )

            generation_latency = (
                time.perf_counter() - generation_started
            ) * 1000

            usage = (
                response.usage.model_dump()
                if response.usage
                else None
            )

        except Exception as exc:
            raise RuntimeError(
                f"Gemini generation failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc


        if not response.choices:
            raise RuntimeError(
                "OpenRouter returned no choices"
            )

        answer = response.choices[0].message.content

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "OpenRouter returned an empty answer"
            )

        used_citations = set(
            re.findall(r"\[(C\d+)\]", answer)
        )

        valid_citations = [
            source_map[citation]
            for citation in source_map
            if citation in used_citations
        ]

        unknown_citations = sorted(
            used_citations - set(source_map.keys())
        )

        
        return GenerationResult(
            answer=answer.strip(),
            cited_sources=valid_citations,
            retrieved_sources=list(source_map.values()),
            unknown_citations=unknown_citations,
            finish_reason=response.choices[0].finish_reason,
            usage=usage,
            latency_ms=round(generation_latency, 2)
        )


    def close(self):
        self.client.close()
