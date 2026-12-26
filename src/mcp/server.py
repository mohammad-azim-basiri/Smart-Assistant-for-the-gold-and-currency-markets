from __future__ import annotations
import logging
import sys
import time
import uuid
from decimal import Decimal, InvalidOperation
from functools import wraps
from typing import Any, Literal, Callable
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field
from src.tools import rate_service


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    ),
    stream=sys.stderr,
)

logger = logging.getLogger(__name__)


# ============================================================
# MCP SERVER
# ============================================================

mcp = MCPServer("Zarvan Market MCP")


# ============================================================
# OUTPUT SCHEMAS
# ============================================================

class QuoteOutput(BaseModel):
    status: str
    quote: dict[str, Any] | None = None
    error_code: str | None = None
    message: str | None = None
    trace_id: str = ""
    execution_time_ms: float = 0.0


class CalculationOutput(BaseModel):
    status: str
    calculation: dict[str, Any] | None = None
    quote_metadata: dict[str, Any] | None = None
    disclaimer: str | None = None
    message: str | None = None
    error_code: str | None = None
    quote: dict[str, Any] | None = None
    trace_id: str = ""
    execution_time_ms: float = 0.0


class MarketHealth(BaseModel):
    available: bool
    records: int
    retrieved_at: str | None
    is_stale: bool
    status: str


class HealthOutput(BaseModel):
    status: str
    checked_at: str | None = None
    markets: dict[str, MarketHealth] = Field(default_factory=dict)
    error_code: str | None = None
    message: str | None = None
    trace_id: str = ""
    execution_time_ms: float = 0.0


# ============================================================
# ERROR RESPONSE
# ============================================================

def error_response(error_code: str,message: str,**details: Any,) -> dict[str, Any]:

    return {
        "status": "error",
        "error_code": error_code,
        "message": message,
        **details,
    }


# ============================================================
# TOOL EXECUTION TRACE
# ============================================================

def trace_tool(func: Callable) -> Callable:
    """
    ثبت شناسه اجرا، زمان اجرا و وضعیت هر ابزار.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):

        trace_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        logger.info(
            "TOOL_START | trace_id=%s | tool=%s",
            trace_id,
            func.__name__,
        )

        try:

            result = func(*args, **kwargs)

            execution_time = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            if isinstance(result, BaseModel):
                result = result.model_dump()

            result["trace_id"] = trace_id
            result["execution_time_ms"] = execution_time

            logger.info(
                "TOOL_END | trace_id=%s | tool=%s | status=%s | execution_time_ms=%.2f",
                trace_id,
                func.__name__,
                result.get("status", "unknown"),
                execution_time,
            )

            return result

        except Exception:

            logger.exception(
                "TOOL_FAILED | trace_id=%s | tool=%s",
                trace_id,
                func.__name__,
            )

            raise

    return wrapper


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_asset(asset: str) -> str:

    if not isinstance(asset, str) or not asset.strip():
        raise ValueError("نام دارایی نباید خالی باشد.")

    return asset.strip()


def validate_market(
    market: Literal["gold", "currency"] | None,
) -> None:

    if market not in (None, "gold", "currency"):
        raise ValueError(
            "market باید gold یا currency باشد."
        )


# ============================================================
# DECIMAL PARSER
# ============================================================

def parse_positive_decimal(value: str) -> Decimal:
    """
    تبدیل اعداد فارسی و عربی به Decimal.
    """

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "مقدار باید یک رشته عددی معتبر باشد."
        )

    normalized = value.translate(
        str.maketrans(
            "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
            "01234567890123456789",
        )
    )

    normalized = (
        normalized
        .replace(",", "")
        .replace("٬", "")
        .replace("٫", ".")
        .strip()
    )

    try:
        number = Decimal(normalized)

    except InvalidOperation as exc:
        raise ValueError(
            "فرمت عدد واردشده معتبر نیست."
        ) from exc

    if not number.is_finite() or number <= 0:
        raise ValueError(
            "مقدار باید عددی بزرگ‌تر از صفر باشد."
        )

    return number


# ============================================================
# TOOL 1: GET LATEST QUOTE
# ============================================================

@mcp.tool(structured_output=True)
@trace_tool
def get_latest_quote(asset: str,market: Literal["gold", "currency"] | None = None,) -> QuoteOutput:
    """
    دریافت آخرین قیمت یک دارایی از داده‌های ذخیره‌شده TGJU.

    Examples:
        gold_18k
        gold_24k
        usd
        eur
        geram18

    این ابزار عملیات Crawl انجام نمی‌دهد.
    """

    try:

        asset = validate_asset(asset)
        validate_market(market)

        quote = rate_service.get_latest_price(
            asset=asset,
            market=market,
            allow_stale=True,
        )

        return QuoteOutput(
            status=quote["status"],
            quote=quote,
        )

    except rate_service.AssetNotFoundError as exc:

        return QuoteOutput(
            **error_response(
                "asset_not_found",
                str(exc),
            )
        )

    except rate_service.SnapshotUnavailableError as exc:

        return QuoteOutput(
            **error_response(
                "snapshot_unavailable",
                str(exc),
            )
        )

    except ValueError as exc:

        return QuoteOutput(
            **error_response(
                "invalid_argument",
                str(exc),
            )
        )

    except Exception:

        logger.exception("get_latest_quote failed")

        return QuoteOutput(
            **error_response(
                "internal_error",
                "خطای داخلی هنگام دریافت قیمت رخ داد.",
            )
        )


# ============================================================
# TOOL 2: CALCULATE MARKET VALUE
# ============================================================

@mcp.tool(structured_output=True)
@trace_tool
def calculate_market_value(asset: str,quantity: str,market: Literal["gold", "currency"] | None = None,allow_stale: bool = False,) -> CalculationOutput:
    """
    محاسبه ارزش مقدار مشخصی از یک دارایی.

    Formula:
        total_value = quantity * unit_price

    By default, stale quotes are rejected.
    """

    try:

        # 1. Validate inputs

        asset = validate_asset(asset)
        validate_market(market)

        if not isinstance(allow_stale, bool):
            raise ValueError(
                "allow_stale باید مقدار boolean باشد."
            )

        amount = parse_positive_decimal(quantity)

        # 2. Retrieve quote

        quote = rate_service.get_latest_price(
            asset=asset,
            market=market,
            allow_stale=True,
        )

        # 3. Check stale data

        if quote["is_stale"] and not allow_stale:

            return CalculationOutput(
                status="stale_quote",
                message=(
                    "داده قیمت قدیمی است و محاسبه انجام نشد."
                ),
                quote=quote,
            )

        # 4. Calculate using Decimal

        unit_price = Decimal(quote["price"])
        total_value = amount * unit_price

        # 5. Return structured result

        return CalculationOutput(
            status=(
                "ok" if not quote["is_stale"] else "stale"
            ),
            calculation={
                "asset": quote["asset"],
                "asset_name": quote["name"],
                "quantity": format(amount, "f"),
                "unit": quote["unit"],
                "unit_price": format(unit_price, "f"),
                "total_value": format(total_value, "f"),
                "currency": quote["currency"],
                "formula": "quantity * unit_price",
            },
            quote_metadata={
                "source": quote["source"],
                "source_url": quote["source_url"],
                "retrieved_at": quote["retrieved_at"],
                "is_stale": quote["is_stale"],
            },
            disclaimer=(
                "این محاسبه صرفاً ارزش حاصل از ضرب مقدار در قیمت "
                "مرجع است و شامل اجرت، مالیات، کارمزد یا سود "
                "فروشنده نیست."
            ),
        )

    except rate_service.AssetNotFoundError as exc:

        return CalculationOutput(
            **error_response(
                "asset_not_found",
                str(exc),
            )
        )

    except rate_service.SnapshotUnavailableError as exc:

        return CalculationOutput(
            **error_response(
                "snapshot_unavailable",
                str(exc),
            )
        )

    except (ValueError, InvalidOperation) as exc:

        return CalculationOutput(
            **error_response(
                "invalid_argument",
                str(exc),
            )
        )

    except Exception:

        logger.exception(
            "calculate_market_value failed"
        )

        return CalculationOutput(
            **error_response(
                "internal_error",
                "خطای داخلی هنگام محاسبه ارزش دارایی رخ داد.",
            )
        )


# ============================================================
# TOOL 3: RATE SERVICE HEALTH
# ============================================================

@mcp.tool(structured_output=True)
@trace_tool
def get_rate_service_health() -> HealthOutput:
    """
    بررسی وضعیت دسترسی و تازگی داده‌های طلا و ارز.
    """

    try:

        health = rate_service.get_rate_service_health()

        return HealthOutput(
        status=health["status"],
        checked_at=health.get("checked_at"),
        markets=health.get("markets", {}),
        )

    except Exception:

        logger.exception(
            "get_rate_service_health failed"
        )

        return HealthOutput(
            status="error",
            error_code="health_check_failed",
            message="بررسی وضعیت سرویس قیمت با خطا مواجه شد.",
        )


# ============================================================
# SERVER ENTRY POINT
# ============================================================

def main():

    logger.info("Starting Zarvan Market MCP Server...")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
