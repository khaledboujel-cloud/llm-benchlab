"""Deterministic models used by tests and by the offline smoke run.

A mock is not a model: its answers are configuration, not capability. It exists
so the harness can be exercised end to end without spending a token, and so a
failure in a test points at the harness rather than at a remote API.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any

from benchlab.config import ModelConfig
from benchlab.errors import ConfigError
from benchlab.models.base import GenerationRequest, ModelResponse, Usage
from benchlab.utils import canonical_json, sha256_text

_KEYS = {"strategy", "response", "responses", "choices", "seed", "latency_ms"}
_STRATEGIES = {"fixed", "cycle", "random"}


class MockModel:
    def __init__(
        self,
        *,
        name: str = "mock",
        label: str | None = None,
        strategy: str = "fixed",
        response: str = "",
        responses: Sequence[str] = (),
        choices: Sequence[str] = ("A", "B", "C", "D"),
        seed: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        if strategy not in _STRATEGIES:
            raise ConfigError(f"mock strategy must be one of {sorted(_STRATEGIES)}")
        if strategy == "fixed" and not response:
            raise ConfigError("mock strategy 'fixed' requires a non-empty response")
        if strategy == "cycle" and not responses:
            raise ConfigError("mock strategy 'cycle' requires a non-empty responses list")
        if strategy == "random" and not choices:
            raise ConfigError("mock strategy 'random' requires a non-empty choices list")
        if latency_ms < 0:
            raise ConfigError("mock latency_ms must be non-negative")
        self._name = name
        self._label = label or name
        self._strategy = strategy
        self._responses = tuple(responses)
        self._choices = tuple(choices)
        self._response = response
        self._latency_ms = float(latency_ms)
        self._random = random.Random(seed)
        self._calls = 0
        self._fingerprint_payload = {
            "type": "mock",
            "name": name,
            "strategy": strategy,
            "response": response,
            "responses": list(responses),
            "choices": list(choices),
            "seed": seed,
        }

    @classmethod
    def from_config(cls, config: ModelConfig) -> MockModel:
        params: Mapping[str, Any] = config.params
        unknown = sorted(set(params) - _KEYS)
        if unknown:
            raise ConfigError(f"unknown mock parameter(s): {', '.join(unknown)}")
        responses = params.get("responses", ())
        choices = params.get("choices", ("A", "B", "C", "D"))
        if not isinstance(responses, (list, tuple)) or not all(
            isinstance(item, str) for item in responses
        ):
            raise ConfigError("mock.responses must be a list of strings")
        if not isinstance(choices, (list, tuple)) or not all(
            isinstance(item, str) and item for item in choices
        ):
            raise ConfigError("mock.choices must be a list of non-empty strings")
        latency = params.get("latency_ms", 0.0)
        if isinstance(latency, bool) or not isinstance(latency, (int, float)) or latency < 0:
            raise ConfigError("mock.latency_ms must be a non-negative number")
        seed = params.get("seed", 0)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ConfigError("mock.seed must be an integer")
        return cls(
            name=config.name,
            label=config.label,
            strategy=params.get("strategy", "fixed"),
            response=params.get("response", ""),
            responses=responses,
            choices=choices,
            seed=seed,
            latency_ms=latency,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._label

    @property
    def fingerprint(self) -> str:
        return sha256_text(canonical_json(self._fingerprint_payload))

    async def generate(self, request: GenerationRequest) -> ModelResponse:
        started = time.perf_counter()
        if self._latency_ms:
            await asyncio.sleep(self._latency_ms / 1000)
        if self._strategy == "fixed":
            text = self._response
        elif self._strategy == "cycle":
            text = self._responses[self._calls % len(self._responses)]
        else:
            text = self._random.choice(self._choices)
        self._calls += 1
        elapsed_ms = (time.perf_counter() - started) * 1000
        return ModelResponse(
            text=text,
            model=self._name,
            latency_ms=elapsed_ms,
            usage=Usage(),
            finish_reason="stop",
        )

    async def aclose(self) -> None:
        return None
