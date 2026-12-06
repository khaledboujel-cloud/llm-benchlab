"""The single contract every model adapter implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

Role = Literal["system", "user", "assistant"]
_VALID_ROLES = {"system", "user", "assistant"}


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"invalid message role: {self.role!r}")

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """Everything that can change the model's answer.

    The runner builds this once per item; the cache keys on it, and the raw
    JSONL records it, so a run can always be replayed with the exact prompts.
    """

    messages: tuple[Message, ...]
    temperature: float = 0.0
    max_tokens: int = 1024
    seed: int | None = 0
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("a generation request needs at least one message")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")

    def cache_payload(self) -> dict[str, object]:
        return {
            "messages": [message.as_dict() for message in self.messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "stop": list(self.stop),
        }


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    model: str
    latency_ms: float
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None
    cached: bool = False


@runtime_checkable
class Model(Protocol):
    """A model the harness can call.

    ``fingerprint`` must change whenever the same prompt could produce a
    different answer: the model version, the serving endpoint, the decoding
    wrapper. It is the first half of the cache key.
    """

    @property
    def name(self) -> str: ...

    @property
    def display_name(self) -> str: ...

    @property
    def fingerprint(self) -> str: ...

    async def generate(self, request: GenerationRequest) -> ModelResponse: ...

    async def aclose(self) -> None: ...
