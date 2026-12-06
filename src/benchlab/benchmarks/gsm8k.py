"""GSM8K: grade-school word problems with a numeric final answer.

The test split is downloaded from the official OpenAI repository and checked
against a pinned SHA-256, so a different file at the same URL is an error
rather than a silently different benchmark. The dataset is MIT licensed; it is
not redistributed here.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchlab.benchmarks.base import Item, Score
from benchlab.errors import BenchmarkError, ConfigError
from benchlab.metrics import extract_final_number
from benchlab.models.base import Message

SOURCE_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
DATASET_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
DATASET_LICENSE = "MIT"
_SYSTEM = (
    "You are a careful math tutor. Solve the problem step by step. "
    "When you are done, write the final numeric answer on its own line as: "
    "#### <number>"
)


def _default_path() -> Path:
    root = os.environ.get("BENCHLAB_DATA_DIR")
    base = Path(root) if root else Path.home() / ".cache" / "benchlab"
    return base / "datasets" / "gsm8k-test.jsonl"


def _download(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "llm-benchlab/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            temporary.write_bytes(response.read())
    except (OSError, urllib.error.URLError) as exc:
        temporary.unlink(missing_ok=True)
        raise BenchmarkError(
            f"cannot download GSM8K from {SOURCE_URL}: {exc}. "
            f"Set benchmark.params.path to a local copy to run offline."
        ) from exc
    temporary.replace(path)


def _verify(path: Path) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATASET_SHA256:
        path.unlink(missing_ok=True)
        raise BenchmarkError(
            f"GSM8K at {path} has SHA-256 {digest}, expected {DATASET_SHA256}; "
            "the file was deleted, rerun to download it again"
        )


def _parse_reference(answer: str) -> float:
    if "####" not in answer:
        raise BenchmarkError("GSM8K answer has no #### marker")
    tail = answer.rsplit("####", 1)[1].strip().replace(",", "")
    try:
        return float(tail.split()[0])
    except (ValueError, IndexError) as exc:
        raise BenchmarkError(f"GSM8K answer is not numeric: {tail[:60]!r}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise BenchmarkError(f"invalid JSON on line {number} of {path}") from exc
                if not isinstance(row, dict) or not isinstance(row.get("question"), str):
                    raise BenchmarkError(f"line {number} of {path} has no question")
                answer = row.get("answer")
                if not isinstance(answer, str):
                    raise BenchmarkError(f"line {number} of {path} has no answer")
                rows.append(row)
    except OSError as exc:
        raise BenchmarkError(f"cannot read {path}: {exc}") from exc
    if not rows:
        raise BenchmarkError(f"{path} is empty")
    return rows


class GSM8KBenchmark:
    name = "gsm8k"
    version = f"test-{DATASET_SHA256[:8]}"
    description = "Grade-school math word problems, 1,319 test items"
    metric_name = "accuracy"
    license = DATASET_LICENSE
    source = SOURCE_URL

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_path()
        self._using_pinned_file = path is None or Path(path) == _default_path()
        self._items: tuple[Item, ...] | None = None

    @classmethod
    def from_config(cls, params: Mapping[str, Any]) -> GSM8KBenchmark:
        unknown = sorted(set(params) - {"path"})
        if unknown:
            raise ConfigError(f"unknown gsm8k parameter(s): {', '.join(unknown)}")
        path = params.get("path")
        if path is not None and not isinstance(path, str):
            raise ConfigError("gsm8k.path must be a string")
        return cls(path=Path(path) if path else None)

    def _load(self) -> tuple[Item, ...]:
        if self._items is not None:
            return self._items
        if not self.path.is_file():
            _download(self.path)
        if self._using_pinned_file:
            _verify(self.path)
        rows = _read_jsonl(self.path)
        items: list[Item] = []
        for index, row in enumerate(rows, start=1):
            expected = _parse_reference(row["answer"])
            items.append(
                Item(
                    id=f"gsm8k-test-{index:04d}",
                    data={
                        "question": row["question"],
                        "answer": row["answer"],
                        "expected": expected,
                    },
                    category="math",
                )
            )
        self._items = tuple(items)
        return self._items

    def items(self, limit: int | None = None) -> list[Item]:
        items = self._load()
        return list(items if limit is None else items[:limit])

    def build_messages(self, item: Item) -> tuple[Message, ...]:
        return (
            Message(role="system", content=_SYSTEM),
            Message(role="user", content=str(item.data["question"])),
        )

    def score(self, item: Item, response: str) -> Score:
        expected = float(item.data["expected"])
        value = extract_final_number(response)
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
