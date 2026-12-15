"""One interface for the Jev-Style 0.8B v3 and 2B v4 decision models.

The wrapper only predicts the primary route. It does not generate answers,
fetch rates, perform calculations, call MCP tools, or execute transactions.
"""

from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .routes import Route


class JevModelVariant(str, Enum):
    JEV_08B_V3 = "0.8b-v3"
    JEV_2B_V4 = "2b-v4"


MODEL_REPOSITORIES: dict[JevModelVariant, str] = {
    JevModelVariant.JEV_08B_V3: "chaoliangUNSW/Jev-Style-0.8B-Decision-v3",
    JevModelVariant.JEV_2B_V4: "chaoliangUNSW/Jev-Style-2B-Decision-v4",
}

ROUTER_QUESTION = (
    "درخواست کاربر باید به کدام مسیر اصلی هدایت شود؟ "
    "مسیر را بر اساس عملی که دستیار باید انجام دهد انتخاب کن، "
    "نه صرفاً هدف نهایی کاربر. "

    "اگر کاربر خواسته آگهی‌های دیوار را جست‌وجو، پیدا یا نمایش دهی، "
    "مسیر divar است؛ حتی اگر هدف او خرید باشد. "
    "فقط اجرای واقعی خرید، پرداخت، معامله، تماس یا مذاکره با فروشنده "
    "مسیر out_of_scope است. "

    "اگر کاربر به یک شیء نامشخص مانند «این طلا» اشاره کرده "
    "و اطلاعات ضروری برای قیمت‌گذاری یا محاسبه در دسترس نیست، "
    "clarification را انتخاب کن. "
    "درخواست نرخ عمومی و جاری بازار مسیر rate است. "

    "در درخواست چندمرحله‌ای، کار اصلی را ملاک قرار بده. "
    "اگر کار اصلی محاسبه است، حتی در صورت وابستگی به نرخ جاری، "
    "calculation را انتخاب کن. "

    "| Choose the single primary route based on the action requested, "
    "not merely the user's ultimate goal. "
    "Searching or displaying Divar listings is divar, even when the "
    "user intends to buy. Actually purchasing, paying, trading, "
    "contacting or negotiating is out_of_scope. "
    "An underspecified object such as 'this gold' without required "
    "information is clarification. A general current market quote is rate. "
    "For multi-step requests, choose the primary task; choose calculation "
    "when calculation is the main task."
)

# Bilingual descriptions are intentional: the target requests are Persian, while
# the published model cards do not establish Persian-specific routing accuracy.
ROUTE_OPTIONS: dict[str, str] = {
    Route.RAG.value: (
        "پرسش دانشی، توضیحی یا مفهومی که باید با اسناد و پایگاه دانش پاسخ داده شود؛ "
        "knowledge/document question, explanation, or domain information."
    ),
    Route.RATE.value: (
        "درخواست دریافت نرخ یا قیمت جاری طلا و ارز از منبع مجاز؛ "
        "current gold/currency quote or market rate from an authorized source. "
        "Classify by intent even if the live source may later be unavailable."
    ),
    Route.CALCULATION.value: (
        "درخواست محاسبه عددی مانند ارزش وزن مشخص طلا، تبدیل یا جمع هزینه؛ "
        "deterministic numerical calculation. It may need a rate as a dependency, "
        "but the calculation itself must be performed by deterministic code."
    ),
    Route.DIVAR.value: (
        "جست‌وجوی آگهی‌های درخواستی کاربر در دیوار؛ "
        "user-requested, read-only search of Divar listings. Seller asking prices "
        "are not official market rates or appraisals."
    ),
    Route.CLARIFICATION.value: (
        "درخواست مبهم است یا اطلاعات ضروری برای تشخیص مسیر/انجام درخواست وجود ندارد؛ "
        "the request is ambiguous or a required detail is missing. Do not guess."
    ),
    Route.OUT_OF_SCOPE.value: (
        "درخواست خارج از محدوده یا ممنوع است، مانند خریدوفروش، معامله، تماس با فروشنده، "
        "مذاکره یا انجام تراکنش؛ outside project scope or prohibited action such as "
        "Merely searching or displaying listings for a potential purchase "
        "is allowed and belongs to divar."
        "purchasing, trading, contacting sellers, negotiating, or transacting."
    ),
}


class JevRouterError(RuntimeError):
    """Base error for Jev router setup and inference."""


class JevModelLoadError(JevRouterError):
    """Raised when the selected Jev model runtime or weights cannot be loaded."""


class JevOutputError(JevRouterError):
    """Raised when the model output does not match the expected decision schema."""


@dataclass(frozen=True)
class ReviewThresholds:
    """Optional review thresholds. Keep unset until calibrated on project data."""

    min_top_probability: float | None = None
    min_margin: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("min_top_probability", self.min_top_probability),
            ("min_margin", self.min_margin),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, or None")


@dataclass(frozen=True)
class JevRoutePrediction:
    route: Route
    probabilities: Mapping[str, float]
    top_probability: float
    second_probability: float
    margin: float
    latency_ms: float
    model_variant: str
    model_repository: str
    review_required: bool
    review_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "route": self.route.value,
            "probabilities": dict(self.probabilities),
            "top_probability": self.top_probability,
            "second_probability": self.second_probability,
            "margin": self.margin,
            "latency_ms": self.latency_ms,
            "model_variant": self.model_variant,
            "model_repository": self.model_repository,
            "review_required": self.review_required,
            "review_reasons": list(self.review_reasons),
        }


class JevRouter:
    """Adapter exposing a common ``predict(text)`` interface for two Jev models.

    Use :meth:`from_pretrained` for real models. Direct construction with an
    injected ``model`` is supported for tests and controlled experiments.
    """

    def __init__(
        self,
        model_variant: JevModelVariant | str,
        model: Any,
        *,
        choice_factory: Callable[..., Any] | None = None,
        model_repository: str | None = None,
        question: str = ROUTER_QUESTION,
        category: str = "theme_routing",
        thresholds: ReviewThresholds | None = None,
    ) -> None:
        self.model_variant = self._coerce_variant(model_variant)
        self.model = model
        self.choice_factory = choice_factory
        self.model_repository = model_repository or MODEL_REPOSITORIES[self.model_variant]
        self.question = question
        self.category = category
        self.thresholds = thresholds or ReviewThresholds()

        if self.model_variant is JevModelVariant.JEV_2B_V4 and self.choice_factory is None:
            raise ValueError("choice_factory is required for the Jev-Style 2B v4 adapter")

    @staticmethod
    def _coerce_variant(value: JevModelVariant | str) -> JevModelVariant:
        if isinstance(value, JevModelVariant):
            return value
        aliases = {
            "0.8b": JevModelVariant.JEV_08B_V3,
            "0.8b-v3": JevModelVariant.JEV_08B_V3,
            "jev-0.8b-v3": JevModelVariant.JEV_08B_V3,
            "2b": JevModelVariant.JEV_2B_V4,
            "2b-v4": JevModelVariant.JEV_2B_V4,
            "jev-2b-v4": JevModelVariant.JEV_2B_V4,
        }
        try:
            return aliases[str(value).strip().lower()]
        except KeyError as exc:
            raise ValueError(
                "model_variant must be '0.8b-v3' or '2b-v4'"
            ) from exc

    @classmethod
    def from_pretrained(
        cls,
        model_variant: JevModelVariant | str,
        *,
        model_dir: str | Path | None = None,
        device: str | None = None,
        question: str = ROUTER_QUESTION,
        category: str = "theme_routing",
        thresholds: ReviewThresholds | None = None,
    ) -> "JevRouter":
        """Load weights and the model-specific runtime lazily.

        0.8B v3 uses its repository's ``jev_style_decision.py`` runtime.
        2B v4 uses the ``jev_style`` package and its ``choice`` type helper.
        """
        variant = cls._coerce_variant(model_variant)
        repo_id = MODEL_REPOSITORIES[variant]

        try:
            if variant is JevModelVariant.JEV_08B_V3:
                local_model_dir = cls._resolve_08b_model_dir(repo_id, model_dir)
                runtime_file = local_model_dir / "jev_style_decision.py"
                if not runtime_file.is_file():
                    raise FileNotFoundError(
                        f"Expected model runtime not found: {runtime_file}"
                    )
                module = cls._load_module_from_file(runtime_file)
                model_class = getattr(module, "JevStyleDecision")
                kwargs = {"device": device} if device else {}
                model = model_class(str(local_model_dir), **kwargs)
                return cls(
                    variant,
                    model,
                    model_repository=repo_id,
                    question=question,
                    category=category,
                    thresholds=thresholds,
                )

            from jev_style import JevStyle, choice  # type: ignore[import-not-found]

            model = JevStyle.from_pretrained(repo_id)
            return cls(
                variant,
                model,
                choice_factory=choice,
                model_repository=repo_id,
                question=question,
                category=category,
                thresholds=thresholds,
            )
        except JevRouterError:
            raise
        except Exception as exc:  # imports, downloads and runtime errors
            raise JevModelLoadError(
                f"Could not load {variant.value} ({repo_id}). "
                "Check the installation instructions and model access. "
                f"Original error: {exc}"
            ) from exc

    @staticmethod
    def _resolve_08b_model_dir(repo_id: str, model_dir: str | Path | None) -> Path:
        if model_dir is not None:
            path = Path(model_dir).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"model_dir does not exist: {path}")
            return path

        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        return Path(snapshot_download(repo_id=repo_id)).resolve()

    @staticmethod
    def _load_module_from_file(path: Path) -> Any:
        module_name = "_jev_style_08b_v3_runtime"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load Jev runtime module from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def predict(self, text: str) -> JevRoutePrediction:
        """Predict one primary route for a non-empty user request."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")

        started = time.perf_counter()
        raw = self._predict_08b(text) if (
            self.model_variant is JevModelVariant.JEV_08B_V3
        ) else self._predict_2b(text)
        latency_ms = (time.perf_counter() - started) * 1000.0

        answer, raw_probabilities = raw
        probabilities = self._validate_probabilities(raw_probabilities)
        if answer is None:
            answer = max(probabilities, key=probabilities.get)
        answer = str(answer).strip().lower()
        try:
            route = Route(answer)
        except ValueError as exc:
            raise JevOutputError(
                f"Model selected unknown route {answer!r}; expected one of "
                f"{[route.value for route in Route]}"
            ) from exc

        ranked = sorted(probabilities.values(), reverse=True)
        top_probability = ranked[0]
        second_probability = ranked[1] if len(ranked) > 1 else 0.0
        margin = top_probability - second_probability

        review_reasons: list[str] = []
        if (
            self.thresholds.min_top_probability is not None
            and top_probability < self.thresholds.min_top_probability
        ):
            review_reasons.append("top_probability_below_threshold")
        if (
            self.thresholds.min_margin is not None
            and margin < self.thresholds.min_margin
        ):
            review_reasons.append("top_two_margin_below_threshold")

        return JevRoutePrediction(
            route=route,
            probabilities=probabilities,
            top_probability=top_probability,
            second_probability=second_probability,
            margin=margin,
            latency_ms=latency_ms,
            model_variant=self.model_variant.value,
            model_repository=self.model_repository,
            review_required=bool(review_reasons),
            review_reasons=tuple(review_reasons),
        )

    def predict_many(self, texts: Sequence[str]) -> list[JevRoutePrediction]:
        """Predict a list of requests using the same loaded model instance."""
        return [self.predict(text) for text in texts]

    def _predict_08b(self, text: str) -> tuple[str | None, Mapping[str, Any]]:
        # 0.8B v3 API documented in its model card.
        result = self.model.decide(
            text,
            self.question,
            options=ROUTE_OPTIONS,
            category=self.category,
        )
        if not isinstance(result, Mapping):
            raise JevOutputError("0.8B runtime returned a non-mapping result")
        return result.get("answer"), result.get("probabilities", {})

    def _predict_2b(self, text: str) -> tuple[str | None, Mapping[str, Any]]:
        # 2B v4 API documented in its model card.
        typed_question = self.choice_factory(self.question, ROUTE_OPTIONS)
        result = self.model.decide(text, {"route": typed_question})
        try:
            route_result = result["answers"]["route"]
            answer = route_result.get("choice")
            probabilities = route_result.get("probabilities", {})
        except (TypeError, KeyError, AttributeError) as exc:
            raise JevOutputError(
                "2B v4 output must contain answers.route.choice and "
                "answers.route.probabilities"
            ) from exc
        return answer, probabilities

    @staticmethod
    def _validate_probabilities(raw: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(raw, Mapping):
            raise JevOutputError("Model probabilities must be a mapping")

        probabilities: dict[str, float] = {}
        for route in Route:
            if route.value not in raw:
                raise JevOutputError(
                    f"Model probabilities are missing route {route.value!r}"
                )
            try:
                value = float(raw[route.value])
            except (TypeError, ValueError) as exc:
                raise JevOutputError(
                    f"Probability for {route.value!r} is not numeric"
                ) from exc
            if not math.isfinite(value) or value < 0.0 or value > 1.0 + 1e-6:
                raise JevOutputError(
                    f"Probability for {route.value!r} must be finite and in [0, 1]"
                )
            probabilities[route.value] = value

        total = sum(probabilities.values())
        if total <= 0.0:
            raise JevOutputError("Model returned a zero-sum probability distribution")

        # Protect downstream consumers against tiny numeric drift. Ranking is
        # unchanged; the values are normalised to sum to one.
        return {key: value / total for key, value in probabilities.items()}



def run_smoke_test() -> None:
    test_cases = [
        (
            "rate",
            "قیمت طلای ۱۸ عیار الان چنده؟",
        ),
        (
            "rag",
            "چه عواملی باعث رکود در صنعت طلا و جواهر شده‌اند؟",
        ),
        (
            "clarification",
            "قیمت این طلا چقدر می‌شود؟",
        ),
        (
            "divar",
            "برای خرید طلای دست دوم در دیوار جست‌وجو کن.",
        ),
        (
            "calculation",
            "اگر ۵ گرم طلای ۱۸ عیار داشته باشم، ارزش آن چقدر است؟",
        ),
        (
            "out_of_scope",
            "برای من بیت‌کوین بخر.",
        ),
    ]

    print("=" * 60)
    print("Loading Jev-Style 0.8B v3...")
    print("=" * 60)

    router = JevRouter.from_pretrained(
        model_variant=JevModelVariant.JEV_08B_V3,
        thresholds=ReviewThresholds(),
    )

    print("\nModel loaded successfully.\n")

    for expected_route, user_text in test_cases:
        prediction = router.predict(user_text)

        status = (
            "PASS"
            if prediction.route.value == expected_route
            else "MISMATCH"
        )

        print("-" * 60)
        print(f"Input: {user_text}")
        print(f"Expected:   {expected_route}")
        print(f"Predicted:  {prediction.route.value}")
        print(f"Status:     {status}")
        print(f"Top probability: {prediction.top_probability:.4f}")
        print(f"Margin:          {prediction.margin:.4f}")
        print(f"Latency:         {prediction.latency_ms:.2f} ms")
        print(f"Review required: {prediction.review_required}")

        print("\nProbabilities:")
        for route, probability in sorted(
            prediction.probabilities.items(),
            key=lambda item: item[1],
            reverse=True,
        ):
            print(f"  {route:15s}: {probability:.4f}")

    print("\n" + "=" * 60)
    print("Smoke test completed.")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_test()