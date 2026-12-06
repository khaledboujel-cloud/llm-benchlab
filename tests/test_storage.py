from __future__ import annotations

from pathlib import Path

from benchlab.storage import ResultRecord, RunStore


def result(item_id: str = "item-1", *, score: float = 1.0, status: str = "ok") -> ResultRecord:
    return ResultRecord(
        item_id=item_id,
        status=status,
        response_text="B",
        prediction="B",
        score=score if status == "ok" else None,
        correct=True if status == "ok" else None,
        detail={"expected": "B"},
        error=None if status == "ok" else "boom",
        latency_ms=5.0,
        prompt_tokens=2 if status == "ok" else None,
        completion_tokens=1 if status == "ok" else None,
        cost_usd=0.0001 if status == "ok" else None,
        cached=False,
        attempts=1,
        created_at="2026-01-01T00:00:00+00:00",
    )


def create_run(store: RunStore, run_id: str = "run-1") -> None:
    store.create_run(
        run_id,
        label="label",
        benchmark="smoke",
        benchmark_version="1",
        model="Mock",
        model_fingerprint="fingerprint",
        config_sha256="sha",
        config={"model": {"name": "m"}},
        item_count=2,
        code_version="0.1.0",
        git_commit="abc",
        git_dirty=False,
    )


def test_run_roundtrip(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store)
        run = store.get_run("run-1")
        assert run is not None
        assert run.status == "running"
        assert run.config == {"model": {"name": "m"}}
        assert run.git_dirty is False
        assert run.finished_at is None
        assert store.get_run("missing") is None


def test_results_are_ordered_and_resumable(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "run-2")
        store.add_result("run-2", result("b"))
        store.add_result("run-2", result("a", score=0.0))
        store.add_result("run-2", result("error", status="error"))
        assert store.completed_item_ids("run-2") == {"a", "b"}
        records = store.results("run-2")
        assert [record.item_id for record in records] == ["a", "b", "error"]
        assert records[2].score is None
        assert records[2].error == "boom"


def test_adding_the_same_item_replaces_it(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "run-3")
        store.add_result("run-3", result("a", score=0.0))
        store.add_result("run-3", result("a", score=1.0))
        records = store.results("run-3")
        assert len(records) == 1
        assert records[0].score == 1.0


def test_finish_and_list_runs(tmp_path: Path) -> None:
    with RunStore(tmp_path / "runs") as store:
        create_run(store, "run-4")
        store.finish_run("run-4", "completed", {"mean_score": 0.5})
        run = store.get_run("run-4")
        assert run is not None
        assert run.status == "completed"
        assert run.summary == {"mean_score": 0.5}
        assert run.finished_at is not None
        assert [record.run_id for record in store.list_runs()] == ["run-4"]


def test_store_creates_its_directory(tmp_path: Path) -> None:
    workdir = tmp_path / "deep" / "runs"
    with RunStore(workdir):
        pass
    assert workdir.is_dir()
    assert (workdir / "runs.sqlite3").is_file()
