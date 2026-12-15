import pytest
from routing.routes import Route
from routing.rule_based_router import RuleBasedRouter, normalize_text


@pytest.fixture
def router():
    return RuleBasedRouter()


@pytest.mark.parametrize(
    "text, expected_route",
    [
        (
            "قیمت طلای ۱۸ عیار الان چنده؟",
            Route.RATE,
        ),
        (
            "چه عواملی باعث رکود در صنعت طلا و جواهر شده‌اند؟",
            Route.RAG,
        ),
        (
            "قیمت این طلا چقدر می‌شود؟",
            Route.CLARIFICATION,
        ),
        (
            "برای خرید طلای دست دوم در دیوار جست‌وجو کن.",
            Route.DIVAR,
        ),
        (
            "اگر ۵ گرم طلای ۱۸ عیار داشته باشم، ارزش آن چقدر است؟",
            Route.CALCULATION,
        ),
        (
            "برای من بیت‌کوین بخر.",
            Route.OUT_OF_SCOPE,
        ),
    ],
)
def test_all_routes(router, text, expected_route):
    prediction = router.predict(text)

    assert prediction.route == expected_route


def test_persian_text_normalization():
    text = "  ك\u200cي  "

    assert normalize_text(text) == "ک ی"


def test_prohibited_action_has_priority_over_divar(router):
    text = "در دیوار جستجو کن و با فروشنده تماس بگیر."

    prediction = router.predict(text)

    assert prediction.route == Route.OUT_OF_SCOPE
    assert prediction.matched_rule == "prohibited_action"


def test_ambiguous_request_has_priority_over_rate(router):
    text = "قیمت این طلا چقدر است؟"

    prediction = router.predict(text)

    assert prediction.route == Route.CLARIFICATION


def test_calculation_has_priority_over_rate(router):
    text = "ارزش ۵ گرم طلای ۱۸ عیار چقدر است؟"

    prediction = router.predict(text)

    assert prediction.route == Route.CALCULATION


def test_unknown_request_returns_clarification(router):
    prediction = router.predict("سلام، حالت چطوره؟")

    assert prediction.route == Route.CLARIFICATION
    assert prediction.matched_rule == "unrecognized_request"


@pytest.mark.parametrize(
    "invalid_text",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_invalid_input_rejected(router, invalid_text):
    with pytest.raises(ValueError):
        router.predict(invalid_text)


def test_prediction_metadata(router):
    prediction = router.predict("قیمت دلار الان چنده؟")

    assert prediction.model == "rule-based"
    assert prediction.provider == "local"
    assert prediction.latency_ms >= 0
    assert prediction.matched_rule is not None


def test_predict_many(router):
    texts = [
        "قیمت دلار الان چنده؟",
        "برای من بیت‌کوین بخر.",
    ]

    predictions = router.predict_many(texts)

    assert len(predictions) == 2
    assert predictions[0].route == Route.RATE
    assert predictions[1].route == Route.OUT_OF_SCOPE


def test_predict_many_with_empty_list(router):
    predictions = router.predict_many([])

    assert predictions == []