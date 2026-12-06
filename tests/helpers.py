from __future__ import annotations

from pathlib import Path
from typing import Any

from benchlab.config import RunConfig


def make_config(
    tmp_path: Path,
    *,
    model: dict[str, Any] | None = None,
    benchmark: dict[str, Any] | None = None,
    generation: dict[str, Any] | None = None,
    execution: dict[str, Any] | None = None,
    limit: int | None = None,
    label: str = "test-run",
) -> RunConfig:
    payload: dict[str, Any] = {
        "run": {"label": label, "workdir": str(tmp_path / "runs")},
        "model": model
        or {
            "type": "mock",
            "name": "mock-fixed-b",
            "params": {"strategy": "fixed", "response": "B"},
        },
        "benchmark": benchmark or {"name": "smoke", "limit": limit},
        "generation": generation or {"temperature": 0.0, "max_tokens": 32, "seed": 0},
        "execution": execution
        or {
            "concurrency": 2,
            "timeout_s": 5,
            "max_attempts": 2,
            "backoff_base_s": 0.0,
            "backoff_max_s": 0.0,
        },
        "cache": {"path": str(tmp_path / "cache.sqlite3")},
    }
    return RunConfig.parse(payload)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    import json

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
