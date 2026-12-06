"""Run metadata and per-item results, in SQLite.

SQLite is the queryable index; the raw JSONL next to it is the audit log. This
module owns the index only, so a report can be regenerated without replaying a
single model call.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchlab.utils import utc_now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    label TEXT NOT NULL,
    benchmark TEXT NOT NULL,
    benchmark_version TEXT NOT NULL,
    model TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL,
    config_sha256 TEXT NOT NULL,
    config_json TEXT NOT NULL,
    code_version TEXT NOT NULL,
    git_commit TEXT,
    git_dirty INTEGER,
    item_count INTEGER NOT NULL,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS results (
    run_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    status TEXT NOT NULL,
    response_text TEXT,
    prediction TEXT,
    score REAL,
    correct INTEGER,
    detail_json TEXT,
    error TEXT,
    latency_ms REAL NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost_usd REAL,
    cached INTEGER NOT NULL,
    attempts INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id),
    FOREIGN KEY (run_id) REFERENCES runs (run_id)
);
CREATE INDEX IF NOT EXISTS results_by_run ON results (run_id);
"""


@dataclass(frozen=True, slots=True)
class ResultRecord:
    item_id: str
    status: str
    response_text: str | None
    prediction: str | None
    score: float | None
    correct: bool | None
    detail: dict[str, Any]
    error: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    cached: bool
    attempts: int
    created_at: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"


@dataclass(frozen=True, slots=True)
class RunRecord:
    run_id: str
    created_at: str
    finished_at: str | None
    status: str
    label: str
    benchmark: str
    benchmark_version: str
    model: str
    model_fingerprint: str
    config_sha256: str
    config: dict[str, Any]
    code_version: str
    git_commit: str | None
    git_dirty: bool | None
    item_count: int
    summary: dict[str, Any] | None


def _decode_row(row: tuple[Any, ...]) -> RunRecord:
    return RunRecord(
        run_id=row[0],
        created_at=row[1],
        finished_at=row[2],
        status=row[3],
        label=row[4],
        benchmark=row[5],
        benchmark_version=row[6],
        model=row[7],
        model_fingerprint=row[8],
        config_sha256=row[9],
        config=json.loads(row[10]),
        code_version=row[11],
        git_commit=row[12],
        git_dirty=None if row[13] is None else bool(row[13]),
        item_count=row[14],
        summary=json.loads(row[15]) if row[15] else None,
    )


class RunStore:
    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        workdir.mkdir(parents=True, exist_ok=True)
        self.path = workdir / "runs.sqlite3"
        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    def create_run(
        self,
        run_id: str,
        *,
        label: str,
        benchmark: str,
        benchmark_version: str,
        model: str,
        model_fingerprint: str,
        config_sha256: str,
        config: dict[str, Any],
        item_count: int,
        code_version: str,
        git_commit: str | None,
        git_dirty: bool | None,
    ) -> RunRecord:
        created_at = utc_now_iso()
        self._connection.execute(
            "INSERT INTO runs (run_id, created_at, finished_at, status, label, benchmark,"
            " benchmark_version, model, model_fingerprint, config_sha256, config_json,"
            " code_version, git_commit, git_dirty, item_count, summary_json)"
            " VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            (
                run_id,
                created_at,
                "running",
                label,
                benchmark,
                benchmark_version,
                model,
                model_fingerprint,
                config_sha256,
                json.dumps(config, ensure_ascii=False, indent=2),
                code_version,
                git_commit,
                None if git_dirty is None else int(git_dirty),
                item_count,
            ),
        )
        self._connection.commit()
        run = self.get_run(run_id)
        assert run is not None
        return run

    def finish_run(self, run_id: str, status: str, summary: dict[str, Any]) -> None:
        self._connection.execute(
            "UPDATE runs SET status = ?, finished_at = ?, summary_json = ? WHERE run_id = ?",
            (status, utc_now_iso(), json.dumps(summary, ensure_ascii=False, indent=2), run_id),
        )
        self._connection.commit()

    def add_result(self, run_id: str, result: ResultRecord) -> None:
        self._connection.execute(
            "INSERT OR REPLACE INTO results (run_id, item_id, status, response_text, prediction,"
            " score, correct, detail_json, error, latency_ms, prompt_tokens, completion_tokens,"
            " cost_usd, cached, attempts, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                result.item_id,
                result.status,
                result.response_text,
                result.prediction,
                result.score,
                None if result.correct is None else int(result.correct),
                json.dumps(result.detail, ensure_ascii=False),
                result.error,
                result.latency_ms,
                result.prompt_tokens,
                result.completion_tokens,
                result.cost_usd,
                int(result.cached),
                result.attempts,
                result.created_at,
            ),
        )
        self._connection.commit()

    def completed_item_ids(self, run_id: str) -> set[str]:
        rows = self._connection.execute(
            "SELECT item_id FROM results WHERE run_id = ? AND status = 'ok'", (run_id,)
        ).fetchall()
        return {row[0] for row in rows}

    def results(self, run_id: str) -> list[ResultRecord]:
        rows = self._connection.execute(
            "SELECT item_id, status, response_text, prediction, score, correct, detail_json,"
            " error, latency_ms, prompt_tokens, completion_tokens, cost_usd, cached, attempts,"
            " created_at FROM results WHERE run_id = ? ORDER BY item_id",
            (run_id,),
        ).fetchall()
        return [
            ResultRecord(
                item_id=row[0],
                status=row[1],
                response_text=row[2],
                prediction=row[3],
                score=row[4],
                correct=None if row[5] is None else bool(row[5]),
                detail=json.loads(row[6]) if row[6] else {},
                error=row[7],
                latency_ms=row[8],
                prompt_tokens=row[9],
                completion_tokens=row[10],
                cost_usd=row[11],
                cached=bool(row[12]),
                attempts=row[13],
                created_at=row[14],
            )
            for row in rows
        ]

    def get_run(self, run_id: str) -> RunRecord | None:
        row = self._connection.execute(
            "SELECT run_id, created_at, finished_at, status, label, benchmark, benchmark_version,"
            " model, model_fingerprint, config_sha256, config_json, code_version, git_commit,"
            " git_dirty, item_count, summary_json FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return _decode_row(row) if row else None

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        rows = self._connection.execute(
            "SELECT run_id, created_at, finished_at, status, label, benchmark, benchmark_version,"
            " model, model_fingerprint, config_sha256, config_json, code_version, git_commit,"
            " git_dirty, item_count, summary_json FROM runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [_decode_row(row) for row in rows]

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
