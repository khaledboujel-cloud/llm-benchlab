"""The single contract every benchmark implements."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from benchlab.models.base import Message


@dataclass(frozen=True, slots=True)
class Item:
    id: str
    data: Mapping[str, Any]
    category: str | None = None


@dataclass(frozen=True, slots=True)
class Score:
    correct: bool
    score: float
    prediction: str
    detail: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class Benchmark(Protocol):
    """A dataset, a prompt builder and a scorer, versioned together.

    ``version`` must change when the dataset, the prompt or the scoring rules
    change; it is stored with every run so two numbers are only compared when
    they come from the same benchmark definition.
    """

    @property
    def name(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def metric_name(self) -> str: ...

    @property
    def license(self) -> str: ...

    @property
    def source(self) -> str: ...

    def items(self, limit: int | None = None) -> list[Item]: ...

    def build_messages(self, item: Item) -> tuple[Message, ...]: ...

    def score(self, item: Item, response: str) -> Score: ...

    def metadata(self) -> dict[str, str]: ...
