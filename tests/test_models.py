from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from benchlab.config import ModelConfig
from benchlab.errors import ConfigError, ModelError
from benchlab.models import AnthropicModel, MockModel, OpenAICompatibleModel, build_model
from benchlab.models.base import GenerationRequest, Message
from benchlab.models.pricing import Pricing


def request_for(text: str = "Hello") -> GenerationRequest:
    return GenerationRequest(
        messages=(Message(role="system", content="Be brief."), Message(role="user", content=text)),
        temperature=0.2,
        max_tokens=32,
        seed=7,
        stop=("END",),
    )


def test_message_and_request_validation() -> None:
    with pytest.raises(ValueError):
        Message(role="tool", content="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GenerationRequest(messages=())
    with pytest.raises(ValueError):
        GenerationRequest(messages=(Message("user", "x"),), temperature=-1)
    with pytest.raises(ValueError):
        GenerationRequest(messages=(Message("user", "x"),), max_tokens=0)


def test_mock_fixed_is_deterministic_and_has_a_stable_fingerprint() -> None:
    model = MockModel(strategy="fixed", response="B")
    first = asyncio.run(model.generate(request_for()))
    second = asyncio.run(model.generate(request_for()))
    assert first.text == second.text == "B"
    assert model.fingerprint == MockModel(strategy="fixed", response="B").fingerprint


def test_mock_fingerprint_tracks_behaviour() -> None:
    base = MockModel(strategy="fixed", response="B")
    assert base.fingerprint != MockModel(strategy="fixed", response="A").fingerprint
    assert base.fingerprint != MockModel(strategy="fixed", response="B", seed=1).fingerprint


def test_mock_cycle_and_random() -> None:
    cycle = MockModel(strategy="cycle", responses=["A", "B"])
    texts = [asyncio.run(cycle.generate(request_for())).text for _ in range(3)]
    assert texts == ["A", "B", "A"]

    first = MockModel(strategy="random", choices=["A", "B", "C"], seed=3)
    second = MockModel(strategy="random", choices=["A", "B", "C"], seed=3)
    assert [asyncio.run(first.generate(request_for())).text for _ in range(5)] == [
        asyncio.run(second.generate(request_for())).text for _ in range(5)
    ]


def test_mock_latency_is_measured() -> None:
    model = MockModel(strategy="fixed", response="A", latency_ms=10)
    response = asyncio.run(model.generate(request_for()))
    assert response.latency_ms >= 8


def test_mock_rejects_invalid_params() -> None:
    with pytest.raises(ConfigError):
        MockModel(strategy="fixed")
    with pytest.raises(ConfigError):
        MockModel(strategy="cycle")
    with pytest.raises(ConfigError):
        MockModel(strategy="random", choices=())
    with pytest.raises(ConfigError):
        MockModel(strategy="unknown")
    with pytest.raises(ConfigError):
        MockModel.from_config(ModelConfig(type="mock", name="m", params={"mystery": 1}))
    with pytest.raises(ConfigError):
        MockModel.from_config(ModelConfig(type="mock", name="m", params={"latency_ms": -1}))


def test_build_model_rejects_unknown_types() -> None:
    with pytest.raises(ConfigError, match="unknown model type"):
        build_model(ModelConfig(type="telepathy", name="x"))


def _openai_handler(
    captured: list[dict[str, Any]],
    response: httpx.Response,
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content),
            }
        )
        return response

    return httpx.MockTransport(handler)


def test_openai_adapter_parses_the_response_and_sends_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "secret")
    captured: list[dict[str, Any]] = []
    body = {
        "model": "test-model-2026",
        "choices": [
            {
                "message": {"content": [{"type": "text", "text": "Hel"}, {"text": "lo"}]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
    }
    transport = _openai_handler(captured, httpx.Response(200, json=body))

    async def scenario() -> Any:
        async with httpx.AsyncClient(transport=transport) as client:
            model = OpenAICompatibleModel(
                name="test-model",
                base_url="https://example.test/v1",
                api_key_env="TEST_OPENAI_KEY",
                pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0),
                client=client,
            )
            return model, await model.generate(request_for("Question?"))

    model, response = asyncio.run(scenario())
    assert response.text == "Hello"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 4
    assert response.usage.cost_usd == pytest.approx((10 * 1 + 4 * 2) / 1_000_000)
    assert response.finish_reason == "stop"
    assert captured[0]["url"] == "https://example.test/v1/chat/completions"
    assert captured[0]["headers"]["authorization"] == "Bearer secret"
    sent = captured[0]["body"]
    assert sent["model"] == "test-model"
    assert sent["temperature"] == 0.2
    assert sent["max_tokens"] == 32
    assert sent["seed"] == 7
    assert sent["stop"] == ["END"]
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}
    assert len(model.fingerprint) == 64


def test_openai_adapter_classifies_retryable_and_permanent_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "secret")

    async def call(response: httpx.Response) -> ModelError:
        transport = _openai_handler([], response)
        async with httpx.AsyncClient(transport=transport) as client:
            model = OpenAICompatibleModel(
                name="m",
                base_url="https://example.test",
                api_key_env="TEST_OPENAI_KEY",
                client=client,
            )
            with pytest.raises(ModelError) as caught:
                await model.generate(request_for())
            return caught.value

    retryable = asyncio.run(
        call(
            httpx.Response(
                429,
                headers={"Retry-After": "3"},
                json={"error": {"message": "slow down"}},
            )
        )
    )
    assert retryable.retryable is True
    assert retryable.retry_after_s == pytest.approx(3.0)
    assert retryable.status == 429
    assert "slow down" in str(retryable)

    permanent = asyncio.run(call(httpx.Response(400, json={"error": {"message": "bad request"}})))
    assert permanent.retryable is False
    assert permanent.status == 400

    broken = asyncio.run(call(httpx.Response(200, content=b"not json")))
    assert broken.retryable is False

    empty = asyncio.run(call(httpx.Response(200, json={"choices": []})))
    assert "no choices" in str(empty)


def test_openai_adapter_requires_its_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(ConfigError, match="MISSING_KEY"):
        OpenAICompatibleModel(name="m", api_key_env="MISSING_KEY")
    with pytest.raises(ConfigError, match="unknown openai_compatible"):
        OpenAICompatibleModel.from_config(
            ModelConfig(type="openai_compatible", name="m", params={"mystery": 1})
        )


def test_openai_adapter_can_skip_auth_for_local_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    async def scenario() -> None:
        transport = _openai_handler(
            captured,
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {},
                },
            ),
        )
        async with httpx.AsyncClient(transport=transport) as client:
            model = OpenAICompatibleModel(
                name="local", base_url="http://localhost:11434/v1", api_key_env=None, client=client
            )
            await model.generate(request_for())

    asyncio.run(scenario())
    assert "authorization" not in captured[0]["headers"]


def test_anthropic_adapter_parses_blocks_and_moves_system_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "secret")
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "claude-test",
                "content": [{"type": "text", "text": "Bon"}, {"type": "text", "text": "jour"}],
                "usage": {"input_tokens": 8, "output_tokens": 3},
                "stop_reason": "end_turn",
            },
        )

    async def scenario() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = AnthropicModel(
                name="claude-test",
                api_key_env="TEST_ANTHROPIC_KEY",
                client=client,
                pricing=Pricing(input_per_mtok=1.0, output_per_mtok=3.0),
            )
            return await model.generate(request_for())

    response = asyncio.run(scenario())
    assert response.text == "Bonjour"
    assert response.usage.prompt_tokens == 8
    assert response.usage.completion_tokens == 3
    assert response.usage.cost_usd == pytest.approx((8 + 9) / 1_000_000)
    assert captured[0]["headers"]["x-api-key"] == "secret"
    assert captured[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert captured[0]["body"]["system"] == "Be brief."
    assert captured[0]["body"]["messages"] == [{"role": "user", "content": "Hello"}]
    assert captured[0]["body"]["stop_sequences"] == ["END"]


def test_anthropic_adapter_requires_its_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicModel(name="claude")
