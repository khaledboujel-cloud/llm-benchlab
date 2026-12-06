from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

from benchlab import runner
from benchlab.config import RunConfig
from benchlab.errors import ConfigError, ModelError
from benchlab.models.base import GenerationRequest, ModelResponse, Usage
from tests.helpers import make_config, read_jsonl


class ScriptedModel:
    """A model whose behaviour each test defines, with a stable fingerprint."""

    name = "scripted"
    display_name = "Scripted model"
    fingerprint = "scripted-fingerprint-v1"

    def __init__(self, behaviour) -> None:
        self.behaviour = behaviour
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> ModelResponse:
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.requests.append(request)
        try:
            return await self.behaviour(request, self.calls)
        finally:
            self.active -= 1

    async def aclose(self) -> None:
        return None


def answer(text: str = "B", *, latency_ms: float = 1.0) -> ModelResponse:
    return ModelResponse(
        text=text,
        model="scripted",
        latency_ms=latency_ms,
        usage=Usage(prompt_tokens=1, completion_tokens=1, cost_usd=0.000002),
    )


def use_model(monkeypatch: pytest.MonkeyPatch, model: ScriptedModel) -> None:
    monkeypatch.setattr(runner, "build_model", lambda config: model)


def test_end_to_end_smoke_run(tmp_path: Path) -> None:
    config = make_config(tmp_path, limit=6)
    outcome = asyncio.run(runner.run_evaluation(config))

    assert outcome.status == "completed"
    assert outcome.total == 6
    assert outcome.scored == 6
    assert outcome.errors == 0
    assert outcome.summary["mean_score"] == pytest.approx(4 / 6)
    assert outcome.summary["n_items"] == 6
    raw = read_jsonl(outcome.run_dir / "raw.jsonl")
    assert len(raw) == 6
    assert raw[0]["request"]["messages"][0]["role"] == "system"
    assert (outcome.run_dir / "run.json").is_file()
    assert (outcome.run_dir / "raw.jsonl").is_file()


def test_second_run_is_served_from_cache(tmp_path: Path, monkeypatch) -> None:
    model = ScriptedModel(lambda request, call: _just(answer()))
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=6)

    first = asyncio.run(runner.run_evaluation(config))
    second = asyncio.run(runner.run_evaluation(config))

    assert first.cache_hits == 0
    assert second.cache_hits == 6
    assert model.calls == 6
    assert second.summary["n_scored"] == 6
    assert second.summary["cached_savings_usd"] > 0


async def _just(response: ModelResponse) -> ModelResponse:
    return response


def test_resume_only_runs_the_missing_items(tmp_path: Path, monkeypatch) -> None:
    model = ScriptedModel(lambda request, call: _just(answer()))
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=6)
    first = asyncio.run(runner.run_evaluation(config))
    assert model.calls == 6

    with sqlite3.connect(config.run.workdir / "runs.sqlite3") as connection:
        connection.execute(
            "DELETE FROM results WHERE run_id = ? AND item_id = ?",
            (first.run_id, "mcq-02"),
        )
        connection.commit()
    # Remove the response cache too, so the missing item must actually be called.
    config.cache.path.unlink()

    resumed = asyncio.run(runner.run_evaluation(config, resume=first.run_id))
    assert model.calls == 7
    assert resumed.run_id == first.run_id
    assert resumed.scored == 6
    assert resumed.status == "completed"
    assert len(read_jsonl(first.run_dir / "raw.jsonl")) == 7


def test_resume_reuses_the_cache_for_the_missing_item(tmp_path: Path, monkeypatch) -> None:
    model = ScriptedModel(lambda request, call: _just(answer()))
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=6)
    first = asyncio.run(runner.run_evaluation(config))
    with sqlite3.connect(config.run.workdir / "runs.sqlite3") as connection:
        connection.execute(
            "DELETE FROM results WHERE run_id = ? AND item_id = ?",
            (first.run_id, "mcq-02"),
        )
        connection.commit()

    resumed = asyncio.run(runner.run_evaluation(config, resume=first.run_id))

    assert model.calls == 6
    assert resumed.cache_hits == 1
    assert resumed.scored == 6


def test_resume_refuses_a_changed_configuration(tmp_path: Path, monkeypatch) -> None:
    model = ScriptedModel(lambda request, call: _just(answer()))
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=3)
    first = asyncio.run(runner.run_evaluation(config))

    changed = make_config(tmp_path, limit=3, generation={"temperature": 0.9, "seed": 0})
    with pytest.raises(ConfigError, match="refusing to resume"):
        asyncio.run(runner.run_evaluation(changed, resume=first.run_id))


def test_retryable_errors_are_retried(tmp_path: Path, monkeypatch) -> None:
    async def flaky(request: GenerationRequest, call: int) -> ModelResponse:
        if call < 3:
            raise ModelError("transient", retryable=True)
        return answer()

    model = ScriptedModel(flaky)
    use_model(monkeypatch, model)
    config = make_config(
        tmp_path,
        limit=1,
        execution={"max_attempts": 3, "backoff_base_s": 0.0, "backoff_max_s": 0.0},
    )
    outcome = asyncio.run(runner.run_evaluation(config))

    assert outcome.errors == 0
    assert model.calls == 3
    results = _results(config, outcome.run_id)
    assert results[0].attempts == 3


def test_permanent_errors_are_not_retried_and_recorded(tmp_path: Path, monkeypatch) -> None:
    async def broken(request: GenerationRequest, call: int) -> ModelResponse:
        raise ModelError("bad request", retryable=False)

    model = ScriptedModel(broken)
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=2, execution={"max_attempts": 4})
    outcome = asyncio.run(runner.run_evaluation(config))

    assert outcome.status == "completed_with_errors"
    assert outcome.errors == 2
    assert outcome.scored == 0
    assert model.calls == 2
    results = _results(config, outcome.run_id)
    assert results[0].attempts == 1
    assert "bad request" in (results[0].error or "")


def test_timeouts_are_retried_and_reported(tmp_path: Path, monkeypatch) -> None:
    async def slow(request: GenerationRequest, call: int) -> ModelResponse:
        await asyncio.sleep(0.2)
        return answer()

    model = ScriptedModel(slow)
    use_model(monkeypatch, model)
    config = make_config(
        tmp_path,
        limit=1,
        execution={"timeout_s": 0.01, "max_attempts": 2, "backoff_base_s": 0.0},
    )
    outcome = asyncio.run(runner.run_evaluation(config))

    assert outcome.errors == 1
    assert model.calls == 2
    results = _results(config, outcome.run_id)
    assert "timed out" in (results[0].error or "")
    assert results[0].attempts == 2


def test_concurrency_limit_is_respected(tmp_path: Path, monkeypatch) -> None:
    async def slowish(request: GenerationRequest, call: int) -> ModelResponse:
        await asyncio.sleep(0.02)
        return answer()

    model = ScriptedModel(slowish)
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=6, execution={"concurrency": 2})
    asyncio.run(runner.run_evaluation(config))

    assert model.max_active == 2


def test_progress_callback_receives_every_item(tmp_path: Path, monkeypatch) -> None:
    model = ScriptedModel(lambda request, call: _just(answer()))
    use_model(monkeypatch, model)
    config = make_config(tmp_path, limit=3)
    seen: list[tuple[int, int]] = []
    asyncio.run(
        runner.run_evaluation(config, progress=lambda done, total: seen.append((done, total)))
    )
    assert seen == [(1, 3), (2, 3), (3, 3)]


def _results(config: RunConfig, run_id: str):
    from benchlab.storage import RunStore

    with RunStore(config.run.workdir) as store:
        return store.results(run_id)
