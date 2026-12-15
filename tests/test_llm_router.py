import pytest

from routing.llm_router import (
     LLMRouter,
     LLMOutputError,
)
from routing.routes import Route


class TestLLMRouter:

    @pytest.mark.parametrize(
        "route_name",
        [
            "rag",
            "rate",
            "calculation",
            "divar",
            "clarification",
            "out_of_scope",
        ],
    )
    def test_valid_routes(self, route_name):
        result = LLMRouter._parse_route(
            f'{{"route": "{route_name}"}}'
        )

        assert result == Route(route_name)

    @pytest.mark.parametrize(
        "invalid_response",
        [
            "not a json",
            '{"route": "unknown"}',
            '{"wrong_key": "rate"}',
            '{"route": "rate", "reason": "extra field"}',
            '{"route": 123}',
            '["rate"]',
            '',
        ],
    )
    def test_invalid_responses(self, invalid_response):
        with pytest.raises(LLMOutputError):
            LLMRouter._parse_route(invalid_response)

    def test_empty_input_rejected(self):
        router = LLMRouter(client=object())

        with pytest.raises(ValueError):
            router.predict("")

    def test_whitespace_input_rejected(self):
        router = LLMRouter(client=object())

        with pytest.raises(ValueError):
            router.predict("   ")