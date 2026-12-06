"""OpenAI-compatible chat completions.

The same wire format is served by OpenAI, Mistral, Together, OpenRouter,
Ollama (``/v1``), vLLM and llama.cpp, so one adapter covers local and hosted
models. Only the base URL, the key variable and the model name change.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from typing import Any

import httpx

from benchlab.config import ModelConfig
from benchlab.errors import ConfigError, ModelError
from benchlab.http import post_json
from benchlab.models.base import GenerationRequest, ModelResponse, Usage
from benchlab.models.pricing import Pricing
from benchlab.utils import canonical_json, sha256_text

_KEYS = {"base_url", "api_key_env", "pricing", "extra_headers", "timeout_s"}
DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatibleModel:
    def __init__(
        self,
        *,
        name: str,
        label: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str | None = "OPENAI_API_KEY",
        pricing: Pricing | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ConfigError(f"base_url must be an HTTP(S) URL, got {base_url!r}")
        if timeout_s <= 0:
            raise ConfigError("timeout_s must be positive")
        self._name = name
        self._label = label or name
        self._base_url = base_url.rstrip("/")
        self._pricing = pricing
        self._timeout_s = timeout_s
        self._headers = dict(extra_headers or {})
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise ConfigError(
                    f"environment variable {api_key_env} is not set; "
                    f"add it to .env or export it before running"
                )
            self._headers["Authorization"] = f"Bearer {key}"
        self._client = client or httpx.AsyncClient(transport=transport)
        self._owns_client = client is None

    @classmethod
    def from_config(cls, config: ModelConfig) -> OpenAICompatibleModel:
        params: Mapping[str, Any] = config.params
        unknown = sorted(set(params) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown openai_compatible parameter(s): {', '.join(unknown)}")
        base_url = params.get("base_url", DEFAULT_BASE_URL)
        if not isinstance(base_url, str) or not base_url:
            raise ConfigError("openai_compatible.base_url must be a non-empty string")
        api_key_env = params.get("api_key_env", "OPENAI_API_KEY")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env):
            raise ConfigError("openai_compatible.api_key_env must be a non-empty string or null")
        extra_headers = params.get("extra_headers", {})
        if not isinstance(extra_headers, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in extra_headers.items()
        ):
            raise ConfigError("openai_compatible.extra_headers must map strings to strings")
        timeout_s = params.get("timeout_s", 120.0)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ConfigError("openai_compatible.timeout_s must be a positive number")
        return cls(
            name=config.name,
            label=config.label,
            base_url=base_url,
            api_key_env=api_key_env,
            pricing=Pricing.parse(params.get("pricing")),
            extra_headers=extra_headers,
            timeout_s=float(timeout_s),
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._label

    @property
    def fingerprint(self) -> str:
        payload = {"type": "openai_compatible", "name": self._name, "base_url": self._base_url}
        return sha256_text(canonical_json(payload))

    async def generate(self, request: GenerationRequest) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self._name,
            "messages": [message.as_dict() for message in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.stop:
            payload["stop"] = list(request.stop)

        started = time.perf_counter()
        data = await post_json(
            self._client,
            f"{self._base_url}/chat/completions",
            payload,
            headers=self._headers,
            timeout_s=self._timeout_s,
        )
        latency_ms = (time.perf_counter() - started) * 1000

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelError("response contains no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ModelError("response contains a malformed choice")
        text = _message_text(choice.get("message"))
        usage_block = data.get("usage")
        usage_block = usage_block if isinstance(usage_block, dict) else {}
        prompt_tokens = _token_count(usage_block.get("prompt_tokens"))
        completion_tokens = _token_count(usage_block.get("completion_tokens"))
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=(
                self._pricing.cost(prompt_tokens, completion_tokens) if self._pricing else None
            ),
        )
        finish_reason = choice.get("finish_reason")
        return ModelResponse(
            text=text,
            model=data.get("model") if isinstance(data.get("model"), str) else self._name,
            latency_ms=latency_ms,
            usage=usage,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _message_text(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "".join(parts)
    return ""


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) and value >= 0 else None
