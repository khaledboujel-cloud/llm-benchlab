"""Anthropic's Messages API.

The wire format differs from OpenAI's in three places: the system prompt is a
top-level field, the response is a list of content blocks, and usage is reported
as ``input_tokens``/``output_tokens``. Keeping the adapter explicit is cheaper
than pulling in a vendor SDK for one endpoint.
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
from benchlab.models.base import GenerationRequest, Message, ModelResponse, Usage
from benchlab.models.pricing import Pricing
from benchlab.utils import canonical_json, sha256_text

_KEYS = {"base_url", "api_key_env", "pricing", "extra_headers", "timeout_s", "api_version"}
DEFAULT_BASE_URL = "https://api.anthropic.com"
DEFAULT_VERSION = "2023-06-01"


class AnthropicModel:
    def __init__(
        self,
        *,
        name: str,
        label: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str = "ANTHROPIC_API_KEY",
        pricing: Pricing | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 120.0,
        api_version: str = DEFAULT_VERSION,
        transport: httpx.AsyncBaseTransport | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ConfigError(f"base_url must be an HTTP(S) URL, got {base_url!r}")
        if timeout_s <= 0:
            raise ConfigError("timeout_s must be positive")
        key = os.environ.get(api_key_env)
        if not key:
            raise ConfigError(
                f"environment variable {api_key_env} is not set; "
                f"add it to .env or export it before running"
            )
        self._name = name
        self._label = label or name
        self._base_url = base_url.rstrip("/")
        self._pricing = pricing
        self._timeout_s = timeout_s
        self._headers = {
            "x-api-key": key,
            "anthropic-version": api_version,
            **dict(extra_headers or {}),
        }
        self._client = client or httpx.AsyncClient(transport=transport)
        self._owns_client = client is None

    @classmethod
    def from_config(cls, config: ModelConfig) -> AnthropicModel:
        params: Mapping[str, Any] = config.params
        unknown = sorted(set(params) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown anthropic parameter(s): {', '.join(unknown)}")
        base_url = params.get("base_url", DEFAULT_BASE_URL)
        api_key_env = params.get("api_key_env", "ANTHROPIC_API_KEY")
        api_version = params.get("api_version", DEFAULT_VERSION)
        timeout_s = params.get("timeout_s", 120.0)
        if not isinstance(base_url, str) or not base_url:
            raise ConfigError("anthropic.base_url must be a non-empty string")
        if not isinstance(api_key_env, str) or not api_key_env:
            raise ConfigError("anthropic.api_key_env must be a non-empty string")
        if not isinstance(api_version, str) or not api_version:
            raise ConfigError("anthropic.api_version must be a non-empty string")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ConfigError("anthropic.timeout_s must be a positive number")
        extra_headers = params.get("extra_headers", {})
        if not isinstance(extra_headers, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in extra_headers.items()
        ):
            raise ConfigError("anthropic.extra_headers must map strings to strings")
        return cls(
            name=config.name,
            label=config.label,
            base_url=base_url,
            api_key_env=api_key_env,
            pricing=Pricing.parse(params.get("pricing")),
            extra_headers=extra_headers,
            timeout_s=float(timeout_s),
            api_version=api_version,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._label

    @property
    def fingerprint(self) -> str:
        payload = {
            "type": "anthropic",
            "name": self._name,
            "base_url": self._base_url,
            "api_version": self._headers["anthropic-version"],
        }
        return sha256_text(canonical_json(payload))

    async def generate(self, request: GenerationRequest) -> ModelResponse:
        system = "\n\n".join(
            message.content for message in request.messages if message.role == "system"
        )
        messages = [message.as_dict() for message in request.messages if message.role != "system"]
        if not messages:
            raise ModelError("Anthropic requires at least one user message")
        payload: dict[str, Any] = {
            "model": self._name,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if system:
            payload["system"] = system
        if request.stop:
            payload["stop_sequences"] = list(request.stop)

        started = time.perf_counter()
        data = await post_json(
            self._client,
            f"{self._base_url}/v1/messages",
            payload,
            headers=self._headers,
            timeout_s=self._timeout_s,
        )
        latency_ms = (time.perf_counter() - started) * 1000

        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ModelError("response contains no content blocks")
        text = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        usage_block = data.get("usage")
        usage_block = usage_block if isinstance(usage_block, dict) else {}
        prompt_tokens = _token_count(usage_block.get("input_tokens"))
        completion_tokens = _token_count(usage_block.get("output_tokens"))
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=(
                self._pricing.cost(prompt_tokens, completion_tokens) if self._pricing else None
            ),
        )
        stop_reason = data.get("stop_reason")
        return ModelResponse(
            text=text,
            model=data.get("model") if isinstance(data.get("model"), str) else self._name,
            latency_ms=latency_ms,
            usage=usage,
            finish_reason=stop_reason if isinstance(stop_reason, str) else None,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    return value if isinstance(value, int) and value >= 0 else None


__all__ = ["AnthropicModel", "Message"]
