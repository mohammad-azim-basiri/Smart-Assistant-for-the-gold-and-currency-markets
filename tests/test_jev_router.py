import unittest

from routing.jev_router import JevRouter, ReviewThresholds
from routing.routes import Route


PROBS_RATE = {
    "rag": 0.02,
    "rate": 0.90,
    "calculation": 0.03,
    "divar": 0.01,
    "clarification": 0.03,
    "out_of_scope": 0.01,
}


class Fake08B:
    def __init__(self):
        self.call = None

    def decide(self, state, question, *, options, category):
        self.call = (state, question, options, category)
        return {"answer": "rate", "probabilities": PROBS_RATE}


class Fake2B:
    def __init__(self):
        self.call = None

    def decide(self, state, questions):
        self.call = (state, questions)
        return {
            "answers": {
                "route": {
                    "choice": "rate",
                    "probabilities": PROBS_RATE,
                }
            }
        }


def fake_choice(question, options):
    return {"question": question, "options": options}


class JevRouterTests(unittest.TestCase):
    def test_08b_adapter_returns_common_schema(self):
        model = Fake08B()
        router = JevRouter("0.8b-v3", model)

        result = router.predict("قیمت طلای ۱۸ عیار الان چنده؟")

        self.assertEqual(result.route, Route.RATE)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)
        self.assertEqual(model.call[3], "theme_routing")
        self.assertEqual(set(model.call[2]), {r.value for r in Route})
        self.assertGreaterEqual(result.latency_ms, 0.0)

    def test_2b_adapter_returns_same_schema(self):
        model = Fake2B()
        router = JevRouter("2b-v4", model, choice_factory=fake_choice)

        result = router.predict("قیمت طلای ۱۸ عیار الان چنده؟")

        self.assertEqual(result.route, Route.RATE)
        self.assertAlmostEqual(result.top_probability, 0.90)
        self.assertIn("route", model.call[1])

    def test_low_margin_flags_review_without_changing_route(self):
        probs = {
            "rag": 0.10,
            "rate": 0.31,
            "calculation": 0.30,
            "divar": 0.05,
            "clarification": 0.20,
            "out_of_scope": 0.04,
        }

        class Ambiguous08B(Fake08B):
            def decide(self, state, question, *, options, category):
                return {"answer": "rate", "probabilities": probs}

        router = JevRouter(
            "0.8b-v3",
            Ambiguous08B(),
            thresholds=ReviewThresholds(min_margin=0.05),
        )
        result = router.predict("قیمتش چنده؟")

        self.assertEqual(result.route, Route.RATE)
        self.assertTrue(result.review_required)
        self.assertIn("top_two_margin_below_threshold", result.review_reasons)

    def test_empty_input_rejected(self):
        router = JevRouter("0.8b-v3", Fake08B())
        with self.assertRaises(ValueError):
            router.predict("   ")


if __name__ == "__main__":
    unittest.main()
