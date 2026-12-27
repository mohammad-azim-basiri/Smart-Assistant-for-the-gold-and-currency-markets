from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from src.tools import rate_service
from src.tool_agent import format_answer

logger = logging.getLogger("zarvan.api")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = PROJECT_ROOT / "web"


# ---------------------------- Schemas ----------------------------

class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatRequest(StrictRequest):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"message": "عیار ۱۸ چیست؟"}]})
    message: str = Field(min_length=1, max_length=4000)
    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("پیام نمی‌تواند خالی باشد.")
        return value


class SourceItem(BaseModel):
    citation: str | None = None
    chunk_id: str | None = None
    source_id: str | None = None
    source_title: str | None = None
    section_path: Any | None = None


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    route: str
    trace_id: str | None = None
    total_latency_ms: float
    stage_latencies_ms: dict[str, float] = Field(default_factory=dict)
    retrieved_sources: list[dict[str, Any]] = Field(default_factory=list)
    cited_sources: list[dict[str, Any]] = Field(default_factory=list)
    unknown_citations: list[str] = Field(default_factory=list)
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None


class QuoteRequest(StrictRequest):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"asset": "gold_18k", "market": "gold", "allow_stale": True}]})
    asset: str = Field(min_length=1, max_length=100)
    market: Literal["gold", "currency"] | None = None
    allow_stale: bool = True


class CalculationRequest(StrictRequest):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"asset": "gold_18k", "quantity": "2.5", "market": "gold", "allow_stale": False}]})
    asset: str = Field(min_length=1, max_length=100)
    quantity: str = Field(min_length=1, max_length=40, pattern=r"^[0-9۰-۹٠-٩]+([.,٫][0-9۰-۹٠-٩]+)?$")
    market: Literal["gold", "currency"] | None = None
    allow_stale: bool = False


class DivarSearchRequest(StrictRequest):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"city": "تهران", "category": "gold", "query": "انگشتر طلا", "district": "ونک", "limit": 5}]})
    city: str = Field(min_length=1, max_length=80)
    category: Literal["gold", "coin", "watch", "antique"] = "gold"
    district: str | None = Field(default=None, max_length=100)
    query: str = Field(default="", max_length=200)
    min_price_toman: int | None = Field(default=None, ge=0)
    max_price_toman: int | None = Field(default=None, ge=0)
    limit: int = Field(default=5, ge=1, le=10)

    @field_validator("city")
    @classmethod
    def clean_city(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("شهر الزامی است.")
        return value

    @field_validator("district", "query")
    @classmethod
    def clean_optional_text(cls, value):
        return value.strip() if value else value

    @model_validator(mode="after")
    def validate_price_range(self):
        if (
            self.min_price_toman is not None
            and self.max_price_toman is not None
            and self.min_price_toman > self.max_price_toman
        ):
            raise ValueError("حداقل قیمت نمی‌تواند از حداکثر قیمت بیشتر باشد.")
        return self


class EmailDraftRequest(StrictRequest):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"message": "برای test@example.com پیش‌نویس ایمیل بساز", "confirmed": False, "approved_preview": None}]})
    message: str = Field(min_length=5, max_length=4000)
    confirmed: bool = False
    approved_preview: str | None = Field(default=None, max_length=4000)
    confirmation_token: str | None = Field(default=None, min_length=32, max_length=64)

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("متن درخواست نمی‌تواند خالی باشد.")
        return value


class ApiError(BaseModel):
    request_id: str
    error: str
    message: str
    details: Any | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    api: str
    assistant_initialized: bool
    rate_service: dict[str, Any]
    request_id: str | None = None


class QuoteAPIResponse(BaseModel):
    data: dict[str, Any]
    cached: bool
    request_id: str


class CalculationAPIResponse(BaseModel):
    data: dict[str, Any]
    request_id: str


class DivarSearchResponse(BaseModel):
    data: dict[str, Any]
    cached: bool
    request_id: str


class EmailDraftResponse(BaseModel):
    answer: str
    confirmed: bool
    created: bool
    preview: str | None = None
    confirmation_token: str | None = None
    email_sent: Literal[False]
    request_id: str


# ---------------------------- Approved email draft ----------------------------

_PREVIEW = re.compile(
    r"\s*گیرنده: (?P<to>[^\n]+)\nموضوع: (?P<subject>[^\n]+)\nمتن:\n(?P<body>.+?)\n?\Z",
    re.DOTALL,
)


def parse_preview(preview: str) -> dict[str, Any] | None:
    """Turn the preview the user approved back into the draft arguments."""
    match = _PREVIEW.match(preview)
    if match is None:
        return None
    return {
        "to": [a.strip() for a in match["to"].split(",")],
        "subject": match["subject"],
        "body": match["body"],
    }


# ---------------------------- Small in-memory TTL cache ----------------------------

class TTLCache:
    """Process-local cache. Suitable for one API worker; not shared across replicas."""

    def __init__(self):
        self._data: dict[str, tuple[float, Any]] = {}
        self._lock = RLock()

    def get(self, key: str):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= time.monotonic():
                self._data.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any, ttl_seconds: int):
        with self._lock:
            self._data[key] = (time.monotonic() + ttl_seconds, value)

    def pop(self, key: str):
        with self._lock:
            item = self._data.pop(key, None)
            if item is None:
                return None
            expires_at, value = item
            return value if expires_at > time.monotonic() else None

    def clear(self):
        with self._lock:
            self._data.clear()


def _cache_key(namespace: str, payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return namespace + ":" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_app(application_factory=None, application=None) -> FastAPI:
    owned_application = application is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.application is None:
            if application_factory is None:
                from src.bootstrap import build_application
                factory = build_application
            else:
                factory = application_factory
            app.state.application = factory()
        app.state.cache = TTLCache()
        try:
            yield
        finally:
            if owned_application and app.state.application is not None:
                app.state.application.close()

    app = FastAPI(
        title="Zarvan AI API",
        summary="Persian gold and currency market assistant",
        description=(
            "API for RAG chat, market quotes, market-value calculations, "
            "Divar search and Gmail draft creation."
        ),
        version="1.0.0",
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.application = application
    app.state.cache = TTLCache()

    origins = [
        item.strip()
        for item in os.getenv("CORS_ORIGINS", "http://localhost:8000").split(",")
        if item.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content=jsonable_encoder(ApiError(
                request_id=getattr(request.state, "request_id", str(uuid.uuid4())),
                error="validation_error",
                message="ورودی درخواست معتبر نیست.",
                details=exc.errors(),
            ).model_dump()),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("Unhandled API error | request_id=%s", getattr(request.state, "request_id", ""))
        return JSONResponse(
            status_code=500,
            content=ApiError(
                request_id=getattr(request.state, "request_id", str(uuid.uuid4())),
                error="internal_server_error",
                message="خطای داخلی در پردازش درخواست رخ داد.",
            ).model_dump(),
        )

    def get_application(request: Request):
        application_obj = request.app.state.application
        if application_obj is None:
            raise HTTPException(status_code=503, detail="Application is not initialized.")
        return application_obj

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request):
        app_obj = request.app.state.application
        try:
            rates = rate_service.get_rate_service_health()
        except Exception as exc:
            logger.warning("Rate service health check failed: %s", exc)
            rates = {"status": "unavailable", "markets": {}}
        status = "ok" if app_obj is not None and rates.get("status") == "ok" else "degraded"
        return {
            "status": status,
            "service": "zarvan-ai",
            "api": "ok",
            "assistant_initialized": app_obj is not None,
            "rate_service": rates,
            "request_id": getattr(request.state, "request_id", None),
        }

    @app.post("/api/v1/chat", response_model=ChatResponse, tags=["assistant"])
    async def chat(payload: ChatRequest, request: Request):
        app_obj = get_application(request)
        started = time.perf_counter()
        # Chat itself never auto-approves side effects. Gmail uses its two-step endpoint.
        result = await run_in_threadpool(
            app_obj.assistant.process,
            payload.message,
            tool_confirm=lambda _preview: False,
        )
        return ChatResponse(
            request_id=request.state.request_id,
            answer=result.answer,
            route=result.route,
            trace_id=result.trace_id,
            total_latency_ms=result.total_latency_ms or (time.perf_counter() - started) * 1000,
            stage_latencies_ms=result.stage_latencies_ms,
            retrieved_sources=result.retrieved_sources,
            cited_sources=result.cited_sources,
            unknown_citations=result.unknown_citations,
            usage=result.usage,
            finish_reason=result.finish_reason,
        )

    @app.post("/api/v1/quote", response_model=QuoteAPIResponse, tags=["market"])
    async def quote(payload: QuoteRequest, request: Request):
        app_obj = get_application(request)
        data = payload.model_dump()
        key = _cache_key("quote", data)
        cached = request.app.state.cache.get(key)
        if cached is not None:
            return {**cached, "cached": True, "request_id": request.state.request_id}

        result = await run_in_threadpool(
            app_obj.assistant.tool_agent.executor,
            "get_latest_quote",
            {"asset": payload.asset, "market": payload.market},
        )
        if result.get("quote", {}).get("is_stale") and not payload.allow_stale:
            raise HTTPException(status_code=409, detail="قیمت موجود قدیمی است و allow_stale=false است.")
        response = {"data": result, "cached": False, "request_id": request.state.request_id}
        if result.get("status") in ("ok", "stale"):
            request.app.state.cache.set(key, {"data": result}, 15)
        return response

    @app.post("/api/v1/calculate", response_model=CalculationAPIResponse, tags=["market"])
    async def calculate(payload: CalculationRequest, request: Request):
        app_obj = get_application(request)
        result = await run_in_threadpool(
            app_obj.assistant.tool_agent.executor,
            "calculate_market_value",
            {
                "asset": payload.asset,
                "quantity": payload.quantity,
                "market": payload.market,
                "allow_stale": payload.allow_stale,
            },
        )
        status = result.get("status")
        if status == "stale_quote":
            raise HTTPException(status_code=409, detail=result.get("message", "داده قیمت قدیمی است."))
        return {"data": result, "request_id": request.state.request_id}

    @app.post("/api/v1/divar/search", response_model=DivarSearchResponse, tags=["integrations"])
    async def divar_search(payload: DivarSearchRequest, request: Request):
        data = payload.model_dump(exclude_none=True)
        key = _cache_key("divar", data)
        cached = request.app.state.cache.get(key)
        if cached is not None:
            return {**cached, "cached": True, "request_id": request.state.request_id}
        from src.mcp.external import search_divar
        result = await search_divar(data)
        response = {"data": result, "cached": False, "request_id": request.state.request_id}
        if result.get("status") in ("ok", "empty"):
            request.app.state.cache.set(key, {"data": result}, 60)
        return response

    @app.post("/api/v1/email-draft", response_model=EmailDraftResponse, tags=["integrations"])
    async def email_draft(payload: EmailDraftRequest, request: Request):
        email_terms = ("ایمیل", "جیمیل", "gmail", "email", "پیش نویس", "پیشنویس", "draft")
        if not any(term in payload.message.casefold() for term in email_terms):
            raise HTTPException(status_code=422, detail="این Endpoint فقط برای درخواست صریح ساخت پیش‌نویس ایمیل است.")
        if payload.confirmed and (not payload.approved_preview or not payload.confirmation_token):
            raise HTTPException(
                status_code=422,
                detail="برای تأیید نهایی، approved_preview و confirmation_token مرحله پیش‌نمایش الزامی است.",
            )

        pending_confirmation = None
        if payload.confirmed:
            pending_confirmation = request.app.state.cache.pop(
                "email-confirm:" + payload.confirmation_token
            )
            if (
                pending_confirmation is None
                or pending_confirmation.get("message") != payload.message
                or pending_confirmation.get("preview") != payload.approved_preview
            ):
                raise HTTPException(
                    status_code=409,
                    detail="تأیید منقضی، استفاده‌شده یا نامعتبر است؛ پیش‌نمایش جدید دریافت کنید.",
                )

        app_obj = get_application(request)
        agent = app_obj.assistant.tool_agent
        # On confirmation, create exactly the approved text. Running the agent
        # again would rebuild it (new LLM wording and a new price timestamp).
        if payload.confirmed:
            args = parse_preview(pending_confirmation["preview"])
            if args is not None:
                try:
                    result = await run_in_threadpool(
                        agent.executor, "create_gmail_draft", args
                    )
                except Exception as exc:
                    logging.getLogger(__name__).exception("Gmail draft failed")
                    result = {"status": "error", "message": type(exc).__name__}
                created = result.get("status") == "ok"
                return {
                    "answer": format_answer("create_gmail_draft", result),
                    "confirmed": created,
                    "created": created,
                    "preview": None,
                    "confirmation_token": None,
                    "email_sent": False,
                    "request_id": request.state.request_id,
                }

        captured_preview: dict[str, str | None] = {"value": None}

        def confirmation_callback(preview: str) -> bool:
            captured_preview["value"] = preview
            return bool(
                payload.confirmed
                and pending_confirmation is not None
                and preview == pending_confirmation["preview"]
            )

        answer = await run_in_threadpool(
            agent.run,
            payload.message,
            None,
            confirmation_callback,
        )
        created = answer.startswith("[منبع: Gmail] پیش‌نویس ساخته شد")
        next_token = None
        if captured_preview["value"] is not None and not created:
            next_token = str(uuid.uuid4())
            request.app.state.cache.set(
                "email-confirm:" + next_token,
                {"message": payload.message, "preview": captured_preview["value"]},
                300,
            )
        if payload.confirmed and not created and captured_preview["value"] != payload.approved_preview:
            answer = "پیش‌نویس تغییر کرده است؛ هیچ Draftی ساخته نشد. پیش‌نمایش جدید را بررسی کنید."
        return {
            "answer": answer,
            "confirmed": payload.confirmed and created,
            "created": created,
            "preview": captured_preview["value"],
            "confirmation_token": next_token,
            "email_sent": False,
            "request_id": request.state.request_id,
        }

    # The browser UI is served from the same origin; API docs remain at /docs.
    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    return app


app = create_app()