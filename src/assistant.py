
import json
import time
import uuid

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_PATH = PROJECT_ROOT / "logs" / "assistant-traces.jsonl"


OUT_OF_SCOPE_RESPONSE = (
    "متأسفم، درخواست شما خارج از محدوده خدمات دستیار هوشمند بازار طلا و ارز است. "
    "من فقط می‌توانم در زمینه اطلاعات تخصصی بازار طلا و ارز و قابلیت‌های تعریف‌شده "
    "این سامانه کمک کنم."
)

CLARIFICATION_RESPONSE = (
    "برای اینکه بتوانم درخواست شما را درست بررسی کنم، لطفاً سؤال یا منظورتان را "
    "با جزئیات بیشتری بیان کنید."
)


@dataclass
class AssistantResponse:
    answer: str
    route: str
    latency_ms: float
    retrieved_sources: list
    cited_sources: list
    unknown_citations: list

    trace_id: str | None = None
    total_latency_ms: float = 0.0
    stage_latencies_ms: dict = field(default_factory=dict)
    usage: dict | None = None
    finish_reason: str | None = None


class Assistant:

    def __init__(
        self,
        router,
        retriever,
        generator,
        top_k: int = 5,
        chunker_name: str = "semantic_bge_m3"
    ):
        self.router = router
        self.retriever = retriever
        self.generator = generator
        self.top_k = top_k
        self.chunker_name = chunker_name

    @staticmethod
    def _write_trace(trace: dict):

        TRACE_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with TRACE_PATH.open(
            "a",
            encoding="utf-8"
        ) as file:
            file.write(
                json.dumps(
                    trace,
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

    def process(self, user_message: str) -> AssistantResponse:

        total_started = time.perf_counter()
        trace_id = str(uuid.uuid4())

        user_message = user_message.strip()

        if not user_message:
            raise ValueError("User message cannot be empty.")

        stage_latencies = {}
        retrieved_sources = []
        cited_sources = []
        unknown_citations = []
        usage = None
        finish_reason = None
        route = None
        answer = None
        error = None
        router_model = None
        router_provider = None

        try:
            # 1. Router
            router_started = time.perf_counter()

            prediction = self.router.predict(user_message)

            router_wall_latency = (
                time.perf_counter() - router_started
            ) * 1000

            route = (
                prediction.route.value
                if hasattr(prediction.route, "value")
                else str(prediction.route)
            )

            stage_latencies["router_ms"] = round(
                router_wall_latency, 2
            )

            # Keep the model-reported prediction latency separately.
            stage_latencies["router_reported_ms"] = round(
                prediction.latency_ms, 2
            )

            router_model = getattr(
                prediction, "model", None
            )
            router_provider = getattr(
                prediction, "provider", None
            )

            # 2. Route handling
            if route == "out_of_scope":
                answer = OUT_OF_SCOPE_RESPONSE

            elif route == "clarification":
                answer = CLARIFICATION_RESPONSE

            elif route == "rag":

                # 3. Retrieval + Embedding
                retrieval_metrics = {}

                retrieved_points = self.retriever.search(
                    user_message,
                    top_k=self.top_k,
                    chunker_name=self.chunker_name,
                    metrics=retrieval_metrics
                )

                stage_latencies.update(
                    retrieval_metrics
                )

                # 4. Generation
                generation_result = self.generator.generate(
                    query=user_message,
                    retrieved_points=retrieved_points
                )

                answer = generation_result.answer

                retrieved_sources = (
                    generation_result.retrieved_sources
                )
                cited_sources = (
                    generation_result.cited_sources
                )
                unknown_citations = (
                    generation_result.unknown_citations
                )

                usage = generation_result.usage
                finish_reason = generation_result.finish_reason

                stage_latencies["generation_ms"] = (
                    generation_result.latency_ms
                )

            else:
                unavailable_handlers = {
                    "rate": "سرویس دریافت قیمت لحظه‌ای هنوز به دستیار متصل نشده است.",
                    "calculation": "سرویس محاسبات هنوز به دستیار متصل نشده است.",
                    "divar": "سرویس جست‌وجوی دیوار هنوز به دستیار متصل نشده است."
                }

                if route not in unavailable_handlers:
                    raise ValueError(
                        f"Unknown route returned by router: {route}"
                    )

                answer = unavailable_handlers[route]

            total_latency = (
                time.perf_counter() - total_started
            ) * 1000

            stage_latencies["total_ms"] = round(
                total_latency, 2
            )

            response = AssistantResponse(
                answer=answer,
                route=route,
                latency_ms=stage_latencies["router_reported_ms"],
                retrieved_sources=retrieved_sources,
                cited_sources=cited_sources,
                unknown_citations=unknown_citations,
                trace_id=trace_id,
                total_latency_ms=round(total_latency, 2),
                stage_latencies_ms=stage_latencies,
                usage=usage,
                finish_reason=finish_reason
            )

            # 5. Save successful trace
            trace = {
                "trace_id": trace_id,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "query": user_message,
                "route": route,
                "router": {
                    "model": router_model,
                    "provider": router_provider
                },
                "retrieval": {
                    "method": getattr(self.retriever, "name", type(self.retriever).__name__),
                    "chunker_name": self.chunker_name,
                    "top_k": self.top_k,
                    "retrieved_count": len(retrieved_sources),
                    "sources": retrieved_sources
                },
                "generation": {
                    "finish_reason": finish_reason,
                    "usage": usage,
                    "cited_sources": cited_sources,
                    "unknown_citations": unknown_citations
                },
                "answer": answer,
                "stage_latencies_ms": stage_latencies,
                "status": "success",
                "error": None
            }

            self._write_trace(trace)

            return response

        except Exception as exc:

            total_latency = (
                time.perf_counter() - total_started
            ) * 1000

            error = {
                "type": type(exc).__name__,
                "message": str(exc)
            }

            stage_latencies["total_ms"] = round(
                total_latency, 2
            )

            # Save failed trace too.
            trace = {
                "trace_id": trace_id,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "query": user_message,
                "route": route,
                "router": {
                    "model": router_model,
                    "provider": router_provider
                },
                "stage_latencies_ms": stage_latencies,
                "status": "error",
                "error": error
            }

            self._write_trace(trace)

            raise
