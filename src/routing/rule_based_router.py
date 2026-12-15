"""Rule-based router for the gold and currency market assistant."""

import re
import time
from dataclasses import dataclass

from .routes import Route


def normalize_text(text: str) -> str:
    """Normalize Persian text for rule matching."""

    text = text.strip().lower()

    text = text.replace("ي", "ی")
    text = text.replace("ك", "ک")
    text = text.replace("\u200c", " ")
    text = text.replace("\u0640", "")

    text = re.sub(r"\s+", " ", text)

    return text


@dataclass(frozen=True)
class RuleRoutePrediction:
    """Prediction returned by the rule-based router."""

    route: Route
    latency_ms: float
    model: str = "rule-based"
    provider: str = "local"
    matched_rule: str | None = None


class RuleBasedRouter:
    """Routes user requests using deterministic rules."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
        return any(keyword in text for keyword in keywords)

    def _classify(self, text: str) -> tuple[Route, str]:
        """Classify text using ordered deterministic rules."""

        text = normalize_text(text)

        # 1. Explicit prohibited actions
        prohibited_actions = (
            "بخر",
            "خریداری کن",
            "خرید انجام بده",
            "پرداخت کن",
            "پول واریز کن",
            "واریز کن",
            "با فروشنده تماس بگیر",
            "تماس بگیر",
            "مذاکره کن",
            "معامله کن",
            "بفروش",
            "فروش انجام بده",
        )

        if self._contains_any(text, prohibited_actions):
            return Route.OUT_OF_SCOPE, "prohibited_action"

        # 2. Divar listing search
        divar_actions = (
            "جستجو",
            "جست وجو",
            "جست و جو",
            "پیدا کن",
            "آگهی",
            "نمایش بده",
            "لیست کن",
            "بگرد",
        )

        if "دیوار" in text and self._contains_any(text, divar_actions):
            return Route.DIVAR, "divar_search"

        # 3. Missing information or ambiguous references
        ambiguous_references = (
            "این طلا",
            "همین طلا",
            "این مورد",
            "قیمتش",
            "ارزشش",
            "این کالا",
        )

        has_weight = bool(
            re.search(r"\d+(?:[.,]\d+)?\s*(گرم|کیلوگرم|سوت)", text)
        )

        has_purity = bool(
            re.search(r"(۱۸|18)\s*عیار|عیار\s*(۱۸|18)|۷۵۰|750", text)
        )

        if (
            self._contains_any(text, ambiguous_references)
            and not (has_weight and has_purity)
        ):
            return Route.CLARIFICATION, "missing_product_information"

        # 4. Numerical calculations
        calculation_keywords = (
            "محاسبه کن",
            "حساب کن",
            "حسابش کن",
            "تبدیل کن",
            "جمع کن",
            "ضرب کن",
        )

        has_calculation_request = self._contains_any(
            text, calculation_keywords
        )

        has_value_question = (
            has_weight
            and self._contains_any(
                text,
                ("ارزش", "قیمت", "چقدر", "چند تومان"),
            )
        )

        if has_calculation_request or has_value_question:
            return Route.CALCULATION, "numerical_calculation"

        # 5. Current market rates
        financial_assets = (
            "طلا",
            "دلار",
            "یورو",
            "ارز",
            "سکه",
            "نقره",
            "انس",
        )

        rate_keywords = (
            "قیمت",
            "نرخ",
            "چنده",
            "چقدر شده",
            "امروز",
            "الان",
            "فعلی",
            "لحظه ای",
        )

        if (
            self._contains_any(text, financial_assets)
            and self._contains_any(text, rate_keywords)
        ):
            return Route.RATE, "current_market_rate"

        # 6. Knowledge and explanatory questions
        knowledge_keywords = (
            "چه عواملی",
            "چرا",
            "چگونه",
            "چطور",
            "توضیح",
            "تعریف",
            "تفاوت",
            "علت",
            "مزایا",
            "معایب",
            "رکود",
            "تاثیر",
            "تأثیر",
            "چیست",
        )

        finance_context = (
            "طلا",
            "ارز",
            "بازار",
            "سکه",
            "دلار",
            "جواهر",
            "اقتصاد",
            "صنعت طلا",
        )

        if (
            self._contains_any(text, knowledge_keywords)
            and self._contains_any(text, finance_context)
        ):
            return Route.RAG, "financial_knowledge_question"

        # 7. Conservative fallback
        return Route.CLARIFICATION, "unrecognized_request"


    def predict(self, text: str) -> RuleRoutePrediction:
        """Predict the primary route for a user request."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        started = time.perf_counter()

        route, matched_rule = self._classify(text)

        latency_ms = (time.perf_counter() - started) * 1000

        return RuleRoutePrediction(
            route=route,
            latency_ms=latency_ms,
            matched_rule=matched_rule,
        )


    def predict_many(self, texts: list[str]) -> list[RuleRoutePrediction]:
        """Predict routes for multiple user requests."""

        return [self.predict(text) for text in texts]