from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from benchlab.cli import main


def write_config(tmp_path: Path) -> Path:
    payload = {
        "run": {"label": "cli-smoke", "workdir": "runs"},
        "model": {
            "type": "mock",
            "name": "mock-fixed-b",
            "params": {"strategy": "fixed", "response": "B"},
        },
        "benchmark": {"name": "smoke", "limit": 6},
        "generation": {"temperature": 0.0, "max_tokens": 32, "seed": 0},
        "execution": {"concurrency": 2, "timeout_s": 5, "max_attempts": 1},
        "cache": {"path": ".benchlab/cache.sqlite3"},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def run_id_from(stdout: str) -> str:
    match = re.search(r"run (\S+) completed", stdout)
    assert match, stdout
    return match.group(1)


def test_run_report_list_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    config = write_config(tmp_path)

    assert main(["run", str(config), "--quiet"]) == 0
    first_out = capsys.readouterr().out
    first_id = run_id_from(first_out)
    assert "accuracy 0.6667" in first_out

    assert main(["run", str(config), "--quiet"]) == 0
    second_id = run_id_from(capsys.readouterr().out)

    assert main(["report", first_id]) == 0
    report = capsys.readouterr().out
    assert "# Evaluation report" in report
    assert "95% CI" in report

    assert main(["list"]) == 0
    listed = capsys.readouterr().out
    assert first_id in listed
    assert second_id in listed

    assert main(["compare", first_id, second_id]) == 0
    comparison = capsys.readouterr().out
    assert "Paired difference" in comparison
    assert "p=1.0000" in comparison


def test_report_writes_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    config = write_config(tmp_path)
    assert main(["run", str(config), "--quiet"]) == 0
    run_id = run_id_from(capsys.readouterr().out)
    out = tmp_path / "report.md"
    assert main(["report", run_id, "--out", str(out)]) == 0
    assert out.is_file()
    assert "Evaluation report" in out.read_text(encoding="utf-8")


def test_unknown_run_exits_with_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["report", "does-not-exist"]) == 2
    assert "unknown run" in capsys.readouterr().err


def test_invalid_configuration_exits_with_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    bad = tmp_path / "bad.yaml"
    bad.write_text("run: {label: x}\n", encoding="utf-8")
    assert main(["run", str(bad), "--quiet"]) == 2
    assert "missing required section" in capsys.readouterr().err


def test_version_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert "benchlab" in capsys.readouterr().out
