"""A response cache that makes reruns free and interrupted runs resumable.

The key covers the model fingerprint, the exact messages and every decoding
parameter. Cache entries therefore cannot leak between two models, or between a
greedy and a sampled run.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchlab.models.base import GenerationRequest, ModelResponse, Usage
from benchlab.utils import canonical_json, sha256_text, utc_now_iso

_CACHE_VERSION = 1
_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    model_fingerprint TEXT NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def cache_key(model_fingerprint: str, request: GenerationRequest) -> str:
    payload = {
        "version": _CACHE_VERSION,
        "model_fingerprint": model_fingerprint,
        "request": request.cache_payload(),
    }
    return sha256_text(canonical_json(payload))


@dataclass(frozen=True, slots=True)
class CacheStats:
    entries: int
    hits: int
    misses: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class ResponseCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=NORMAL")
        self._connection.executescript(_SCHEMA)
        self._connection.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> ModelResponse | None:
        row = self._connection.execute(
            "SELECT response_json FROM responses WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        try:
            payload = json.loads(row[0])
            usage = payload.get("usage") or {}
            response = ModelResponse(
                text=payload["text"],
                model=payload["model"],
                latency_ms=float(payload.get("latency_ms", 0.0)),
                usage=Usage(
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    cost_usd=usage.get("cost_usd"),
                ),
                finish_reason=payload.get("finish_reason"),
                cached=True,
            )
        except (KeyError, TypeError, ValueError):
            # A corrupt row is a miss, never a crash: delete it and refetch.
            self._connection.execute("DELETE FROM responses WHERE key = ?", (key,))
            self._connection.commit()
            self.misses += 1
            return None
        self.hits += 1
        return response

    def put(
        self,
        key: str,
        model_fingerprint: str,
        request: GenerationRequest,
        response: ModelResponse,
    ) -> None:
        payload: dict[str, Any] = {
            "text": response.text,
            "model": response.model,
            "latency_ms": response.latency_ms,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "cost_usd": response.usage.cost_usd,
            },
            "finish_reason": response.finish_reason,
        }
        self._connection.execute(
            "INSERT OR REPLACE INTO responses"
            " (key, model_fingerprint, request_json, response_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                key,
                model_fingerprint,
                canonical_json(request.cache_payload()),
                json.dumps(payload, ensure_ascii=False),
                utc_now_iso(),
            ),
        )
        self._connection.commit()

    def stats(self) -> CacheStats:
        (entries,) = self._connection.execute("SELECT COUNT(*) FROM responses").fetchone()
        return CacheStats(entries=int(entries), hits=self.hits, misses=self.misses)

    def clear(self) -> int:
        cursor = self._connection.execute("DELETE FROM responses")
        self._connection.commit()
        return int(cursor.rowcount)

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
