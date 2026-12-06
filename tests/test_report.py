from __future__ import annotations

from pathlib import Path

import pytest

from benchlab.errors import ConfigError
from benchlab.report import render_comparison, render_run_report
from benchlab.storage import ResultRecord, RunStore


def make_result(item_id: str, score: float | None, *, status: str = "ok", cached: bool = False):
    return ResultRecord(
        item_id=item_id,
        status=status,
        response_text="B" if status == "ok" else None,
        prediction="B" if status == "ok" else None,
        score=score,
        correct=None if score is None else score >= 0.5,
        detail={},
        error=None if status == "ok" else "HTTP 500",
        latency_ms=10.0,
        prompt_tokens=2,
        completion_tokens=1,
        cost_usd=0.0001,
        cached=cached,
        attempts=1,
        created_at="2026-01-01T00:00:00+00:00",
    )


def create_run(store: RunStore, run_id: str, *, model: str = "Model A", version: str = "1"):
    store.create_run(
        run_id,
        label="label",
        benchmark="smoke",
        benchmark_version=version,
        model=model,
        model_fingerprint=f"fp-{model}",
        config_sha256="abc",
        config={"model": {"name": model}},
        item_count=3,
        code_version="0.1.0",
        git_commit="deadbeef",
        git_dirty=False,
    )
    store.finish_run(
        run_id,
        "completed",
        {
            "benchmark": {
                "metric": "accuracy",
                "description": "A test benchmark",
                "license": "MIT",
                "source": "tests",
            }
        },
    )


def test_single_run_report_contains_interval_and_provenance(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "run-1")
        store.add_result("run-1", make_result("a", 1.0))
        store.add_result("run-1", make_result("b", 0.0, cached=True))
        store.add_result("run-1", make_result("c", None, status="error"))
        run = store.get_run("run-1")
        results = store.results("run-1")
    assert run is not None
    text = render_run_report(run, results, resamples=300, raw_path=tmp_path / "raw.jsonl")

    assert "# Evaluation report" in text
    assert "95% CI" in text
    assert "n=2" in text
    assert "Errors: 1" in text
    assert "deadbeef" in text
    assert "MIT" in text
    assert "$0.000100" in text
    assert text.isascii()


def test_report_without_scored_items(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "run-2")
        store.add_result("run-2", make_result("a", None, status="error"))
        run = store.get_run("run-2")
        results = store.results("run-2")
    assert run is not None
    text = render_run_report(run, results)
    assert "No item was scored" in text


def test_comparison_is_paired_and_refuses_different_benchmarks(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "a", model="Model A")
        create_run(store, "b", model="Model B")
        for item_id, score in [("1", 1.0), ("2", 0.0), ("3", 1.0)]:
            store.add_result("a", make_result(item_id, score))
        for item_id, score in [("1", 1.0), ("2", 1.0), ("3", 1.0)]:
            store.add_result("b", make_result(item_id, score))
        run_a = store.get_run("a")
        run_b = store.get_run("b")
        results_a = store.results("a")
        results_b = store.results("b")
    assert run_a is not None and run_b is not None
    text = render_comparison(run_a, results_a, run_b, results_b, resamples=300)
    assert "Comparison: Model A vs Model B" in text
    assert "-0.3333" in text
    assert "p=" in text
    assert "0 wins, 2 ties, 1 losses" in text

    with RunStore(tmp_path / "runs") as store:
        create_run(store, "c", model="Model C", version="2")
        run_c = store.get_run("c")
        assert run_c is not None
        with pytest.raises(ConfigError, match="different benchmarks"):
            render_comparison(run_a, results_a, run_c, results_b)


def test_comparison_requires_shared_items(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "a")
        create_run(store, "b", model="Model B")
        store.add_result("a", make_result("a", 1.0))
        store.add_result("b", make_result("b", 1.0))
        run_a = store.get_run("a")
        run_b = store.get_run("b")
        results_a = store.results("a")
        results_b = store.results("b")
    assert run_a is not None and run_b is not None
    with pytest.raises(ConfigError, match="no scored items in common"):
        render_comparison(run_a, results_a, run_b, results_b)
