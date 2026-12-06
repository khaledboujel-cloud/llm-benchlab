from __future__ import annotations

import sqlite3
from pathlib import Path

from benchlab.cache import ResponseCache, cache_key
from benchlab.models.base import GenerationRequest, Message, ModelResponse, Usage


def make_request(text: str = "question", *, temperature: float = 0.0, seed: int | None = 1):
    return GenerationRequest(
        messages=(Message(role="user", content=text),),
        temperature=temperature,
        max_tokens=16,
        seed=seed,
    )


def make_response(text: str = "answer") -> ModelResponse:
    return ModelResponse(
        text=text,
        model="test-model",
        latency_ms=12.5,
        usage=Usage(prompt_tokens=3, completion_tokens=2, cost_usd=0.001),
        finish_reason="stop",
    )


def test_roundtrip_preserves_the_response(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    request = make_request()
    key = cache_key("model-1", request)
    with ResponseCache(path) as cache:
        assert cache.get(key) is None
        cache.put(key, "model-1", request, make_response())
        cached = cache.get(key)
    assert cached is not None
    assert cached.text == "answer"
    assert cached.cached is True
    assert cached.usage == Usage(prompt_tokens=3, completion_tokens=2, cost_usd=0.001)
    assert cached.latency_ms == 12.5
    assert cached.finish_reason == "stop"


def test_cache_key_covers_everything_that_changes_the_answer() -> None:
    base = cache_key("model-1", make_request())
    assert base != cache_key("model-2", make_request())
    assert base != cache_key("model-1", make_request("other question"))
    assert base != cache_key("model-1", make_request(temperature=0.5))
    assert base != cache_key("model-1", make_request(seed=2))
    assert base == cache_key("model-1", make_request())


def test_cache_persists_across_reopening(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    request = make_request()
    key = cache_key("model-1", request)
    with ResponseCache(path) as cache:
        cache.put(key, "model-1", request, make_response())
    with ResponseCache(path) as cache:
        assert cache.get(key) is not None
        assert cache.stats().entries == 1
        assert cache.stats().hit_rate == 1.0


def test_corrupt_rows_become_misses_and_are_removed(tmp_path: Path) -> None:
    path = tmp_path / "cache.sqlite3"
    request = make_request()
    key = cache_key("model-1", request)
    with ResponseCache(path) as cache:
        cache.put(key, "model-1", request, make_response())
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE responses SET response_json = '{' WHERE key = ?", (key,))
        connection.commit()
    with ResponseCache(path) as cache:
        assert cache.get(key) is None
        assert cache.get(key) is None
        assert cache.stats().entries == 0


def test_stats_and_clear(tmp_path: Path) -> None:
    request = make_request()
    with ResponseCache(tmp_path / "cache.sqlite3") as cache:
        key = cache_key("model-1", request)
        cache.put(key, "model-1", request, make_response())
        cache.get(key)
        cache.get("missing")
        stats = cache.stats()
        assert stats.hits == 1
        assert stats.misses == 1
        assert stats.hit_rate == 0.5
        assert cache.clear() == 1
        assert cache.stats().entries == 0
