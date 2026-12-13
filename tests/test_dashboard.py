from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from benchlab.cli import _build_parser
from benchlab.dashboard import DashboardServer, build_response, render_page, view_run
from benchlab.runner import run_evaluation
from benchlab.storage import ResultRecord, RunStore
from tests.helpers import make_config


def make_result(
    item_id: str,
    score: float | None,
    *,
    status: str = "ok",
    cached: bool = False,
    response: str = "B",
    expected: str = "B",
    cost_usd: float | None = None,
) -> ResultRecord:
    return ResultRecord(
        item_id=item_id,
        status=status,
        response_text=response if status == "ok" else None,
        prediction=response if status == "ok" else None,
        score=score,
        correct=None if score is None else score >= 0.5,
        detail={"expected": expected},
        error=None if status == "ok" else "HTTP 500",
        latency_ms=12.0,
        prompt_tokens=2,
        completion_tokens=1,
        cost_usd=cost_usd,
        cached=cached,
        attempts=1,
        created_at="2026-01-01T00:00:00+00:00",
    )


def seed_run(
    store: RunStore,
    run_id: str,
    *,
    model: str = "Mock (always B)",
    label: str = "smoke-mock",
    model_type: str = "mock",
    scores: tuple[float, ...] = (1.0, 0.0, 1.0),
    errors: int = 0,
    cost_usd: float | None = None,
    benchmark: str = "smoke",
) -> None:
    store.create_run(
        run_id,
        label=label,
        benchmark=benchmark,
        benchmark_version="1",
        model=model,
        model_fingerprint=f"fp-{run_id}",
        config_sha256="a" * 64,
        config={"model": {"name": model, "type": model_type}},
        item_count=len(scores) + errors,
        code_version="0.1.0",
        git_commit="deadbeef",
        git_dirty=False,
    )
    for index, score in enumerate(scores):
        store.add_result(run_id, make_result(f"item-{index}", score, cost_usd=cost_usd))
    for index in range(errors):
        store.add_result(run_id, make_result(f"err-{index}", None, status="error"))
    total_cost = sum(cost_usd or 0.0 for _ in scores)
    store.finish_run(
        run_id,
        "completed" if errors == 0 else "completed_with_errors",
        {
            "n_items": len(scores) + errors,
            "n_scored": len(scores),
            "n_errors": errors,
            "metric": "accuracy",
            "mean_score": sum(scores) / len(scores),
            "ci_low": min(scores),
            "ci_high": max(scores),
            "ci_level": 0.95,
            "cache_hits": 0,
            "total_cost_usd": total_cost,
            "latency_p50_ms": 12.0,
            "latency_p95_ms": 12.0,
            "benchmark": {"metric": "accuracy", "description": "test", "license": "MIT"},
        },
    )


def html_body(response) -> str:
    return response.body.decode("utf-8")


def test_page_shows_scores_intervals_and_provenance(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        seed_run(store, "run-a", model="Model A", scores=(1.0, 1.0, 0.0))
        seed_run(store, "run-b", model="Model B", scores=(0.0, 0.0, 1.0))
        response = build_response(tmp_path / "runs", "/")

    body = html_body(response)
    assert response.status == 200
    assert "Model A" in body and "Model B" in body
    assert "0.6667" in body
    assert "95% CI" in body
    assert "run-a" in body and "run-b" in body
    assert "deadbeef" in body
    assert "whisker = 95% bootstrap interval over items" in body


def test_failure_filter_isolates_failing_items(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        store.create_run(
            "run-f",
            label="filter",
            benchmark="smoke",
            benchmark_version="1",
            model="Model",
            model_fingerprint="fp",
            config_sha256="b" * 64,
            config={"model": {"type": "mock"}},
            item_count=2,
            code_version="0.1.0",
            git_commit=None,
            git_dirty=None,
        )
        store.add_result("run-f", make_result("passing-item", 1.0))
        store.add_result("run-f", make_result("failing-item", 0.0, expected="C"))
        store.finish_run("run-f", "completed", {"metric": "accuracy", "mean_score": 0.5})
        everything = html_body(build_response(tmp_path / "runs", "/run/run-f"))
        only_failures = html_body(build_response(tmp_path / "runs", "/run/run-f?show=failures"))

    assert "passing-item" in everything
    assert "failing-item" in everything
    assert "failing-item" in only_failures
    assert "passing-item" not in only_failures
    assert "All 2" in everything and "Failures 1" in everything


def test_model_output_is_escaped_and_pages_carry_no_script(tmp_path: Path) -> None:
    payload = "<script>alert('x')</script>"
    with RunStore(tmp_path / "runs") as store:
        seed_run(store, "run-x", model=payload, label=payload, scores=(1.0,))
        store.add_result("run-x", make_result("item-x", 0.0, response=payload, expected=payload))
        body = html_body(build_response(tmp_path / "runs", "/run/run-x"))

    assert "<script>" not in body
    assert "&lt;script&gt;" in body


def test_mock_scores_are_flagged_as_not_capability(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        seed_run(store, "run-m")
        view = view_run(store.get_run("run-m"))
    assert view.mock is True

    page = render_page(views=[view], selected=view, results=[])
    assert "Mock model." in page
    assert "not capability" in page


def test_cost_chart_needs_priced_runs(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        seed_run(store, "run-free")
        results = store.results("run-free")
        view = view_run(store.get_run("run-free"))
    page = render_page(views=[view], selected=view, results=results)
    assert "No cost-performance curve" in page

    with RunStore(tmp_path / "priced") as store:
        seed_run(store, "run-1", cost_usd=0.01)
        seed_run(store, "run-2", cost_usd=0.04)
        views = [view_run(run) for run in store.list_runs()]
        results = store.results("run-1")
    page = render_page(views=views, selected=views[0], results=results)
    assert "Scatter of accuracy against cost in USD" in page
    # Three items at $0.04 each: the axis top is $0.1200.
    assert "$0.1200" in page


def test_empty_workspace_does_not_create_a_database(tmp_path: Path) -> None:
    workdir = tmp_path / "runs"
    response = build_response(workdir, "/")

    assert response.status == 200
    assert "No runs database" in html_body(response)
    assert not (workdir / "runs.sqlite3").exists()

    api = build_response(workdir, "/api/runs")
    assert api.status == 200
    assert json.loads(api.body)["runs"] == []
    assert not (workdir / "runs.sqlite3").exists()


def test_unknown_api_run_answers_with_json(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        seed_run(store, "run-known")
    response = build_response(tmp_path / "runs", "/api/runs/run-missing")

    assert response.status == 404
    assert response.content_type.startswith("application/json")
    assert json.loads(response.body)["error"] == "unknown run run-missing"


def test_cli_registers_the_dashboard_command() -> None:
    args = _build_parser().parse_args(["dashboard", "--port", "0"])
    assert args.command == "dashboard"
    assert args.port == 0
    assert args.no_browser is False


def test_http_surface_serves_a_real_run_end_to_end(tmp_path: Path) -> None:
    """Drive the dashboard over HTTP against a run the harness produced."""
    config = make_config(tmp_path, label="dashboard-e2e")
    outcome = asyncio.run(run_evaluation(config))
    workdir = config.run.workdir

    server = DashboardServer(workdir, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def get(path: str) -> tuple[int, str, bytes]:
        with urllib.request.urlopen(server.url.rstrip("/") + path, timeout=10) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read()

    try:
        status, content_type, body = get("/")
        assert status == 200
        assert content_type.startswith("text/html")
        html = body.decode("utf-8")
        assert outcome.run_id in html
        assert "Mock model." in html
        assert "<script" not in html.lower()

        with urllib.request.urlopen(server.url.rstrip("/") + "/") as response:
            assert "default-src 'none'" in response.headers.get("Content-Security-Policy", "")

        _, _, payload = get("/api/runs")
        runs: dict[str, Any] = json.loads(payload)
        assert [run["run_id"] for run in runs["runs"]] == [outcome.run_id]
        assert runs["runs"][0]["n_scored"] == 12

        _, _, payload = get(f"/api/runs/{outcome.run_id}")
        detail = json.loads(payload)
        assert detail["run"]["run_id"] == outcome.run_id
        assert len(detail["items"]) == 12
        assert all("expected" in item for item in detail["items"])

        _, markdown_type, markdown = get(f"/run/{outcome.run_id}/report.md")
        assert markdown_type.startswith("text/markdown")
        assert markdown.startswith(b"# Evaluation report")

        _, _, standalone = get(f"/run/{outcome.run_id}/report.html")
        assert b"<!doctype html>" in standalone
        assert b"/api/" not in standalone

        with pytest.raises(urllib.error.HTTPError) as missing:
            get("/run/does-not-exist")
        assert missing.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert not thread.is_alive()
