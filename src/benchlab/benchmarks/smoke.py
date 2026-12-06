"""A tiny bundled benchmark that exercises the whole pipeline offline.

It is not a capability benchmark and its score must never be quoted as one:
twelve hand-written questions are useful for checking that prompts, extraction,
scoring, caching and reporting agree, nothing more. Every question is authored
for this repository, so there is no dataset licence to worry about.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchlab.benchmarks.base import Item, Score
from benchlab.errors import ConfigError
from benchlab.metrics import extract_final_number, extract_mcq_choice
from benchlab.models.base import Message

_ITEMS: tuple[dict[str, Any], ...] = (
    {
        "id": "mcq-01",
        "kind": "mcq",
        "question": "What is 7 x 8?",
        "choices": ["54", "56", "64", "48"],
        "answer": "B",
    },
    {
        "id": "mcq-02",
        "kind": "mcq",
        "question": "Which planet is closest to the Sun?",
        "choices": ["Venus", "Earth", "Mercury", "Mars"],
        "answer": "C",
    },
    {
        "id": "mcq-03",
        "kind": "mcq",
        "question": "What is the chemical symbol for gold?",
        "choices": ["Ag", "Au", "Gd", "Go"],
        "answer": "B",
    },
    {
        "id": "mcq-04",
        "kind": "mcq",
        "question": "How many sides does a hexagon have?",
        "choices": ["5", "6", "7", "8"],
        "answer": "B",
    },
    {
        "id": "mcq-05",
        "kind": "mcq",
        "question": "Which data structure is first-in, first-out?",
        "choices": ["Stack", "Queue", "Heap", "Tree"],
        "answer": "B",
    },
    {
        "id": "mcq-06",
        "kind": "mcq",
        "question": "What does CPU stand for?",
        "choices": [
            "Central Processing Unit",
            "Computer Personal Unit",
            "Central Program Utility",
            "Core Processing Unit",
        ],
        "answer": "A",
    },
    {
        "id": "num-01",
        "kind": "numeric",
        "question": "What is 17 + 25?",
        "answer": 42,
    },
    {
        "id": "num-02",
        "kind": "numeric",
        "question": "What is 9 x 9?",
        "answer": 81,
    },
    {
        "id": "num-03",
        "kind": "numeric",
        "question": "What is 144 divided by 12?",
        "answer": 12,
    },
    {
        "id": "num-04",
        "kind": "numeric",
        "question": "What is 2 to the power of 10?",
        "answer": 1024,
    },
    {
        "id": "num-05",
        "kind": "numeric",
        "question": "What is 15% of 200?",
        "answer": 30,
    },
    {
        "id": "num-06",
        "kind": "numeric",
        "question": "What is 3 factorial (3!)?",
        "answer": 6,
    },
)

_SYSTEM = (
    "You are answering a short self-test. Follow the requested answer format "
    "exactly and do not add commentary about the test itself."
)


class SmokeBenchmark:
    name = "smoke"
    version = "1"
    description = "Twelve bundled questions used to test the pipeline, not a model"
    metric_name = "accuracy"
    license = "CC0-1.0"
    source = "bundled"

    def __init__(self) -> None:
        self._items = tuple(dict(entry) for entry in _ITEMS)

    @classmethod
    def from_config(cls, params: Mapping[str, Any]) -> SmokeBenchmark:
        if params:
            raise ConfigError(f"smoke takes no parameters, got: {', '.join(sorted(params))}")
        return cls()

    def items(self, limit: int | None = None) -> list[Item]:
        entries = self._items if limit is None else self._items[:limit]
        return [Item(id=entry["id"], data=entry, category=entry["kind"]) for entry in entries]

    def build_messages(self, item: Item) -> tuple[Message, ...]:
        entry = item.data
        if entry["kind"] == "mcq":
            labels = "ABCD"
            options = "\n".join(
                f"{labels[index]}. {choice}" for index, choice in enumerate(entry["choices"])
            )
            user = (
                f"Question: {entry['question']}\n{options}\n\n"
                "Answer with the letter of the correct choice."
            )
        else:
            user = (
                f"Question: {entry['question']}\n\n"
                "Show the arithmetic, then end with a line of the form: #### <number>"
            )
        return (Message(role="system", content=_SYSTEM), Message(role="user", content=user))

    def score(self, item: Item, response: str) -> Score:
        if item.data["kind"] == "mcq":
            prediction = extract_mcq_choice(response)
            correct = prediction == item.data["answer"]
            return Score(
                correct=correct,
                score=1.0 if correct else 0.0,
                prediction=prediction or "",
                detail={"expected": item.data["answer"]},
            )
        value = extract_final_number(response)
        expected = float(item.data["answer"])
        correct = value is not None and abs(value - expected) < 1e-6
        return Score(
            correct=correct,
            score=1.0 if correct else 0.0,
            prediction="" if value is None else f"{value:g}",
            detail={"expected": expected},
        )

    def metadata(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "metric": self.metric_name,
            "license": self.license,
            "source": self.source,
        }
