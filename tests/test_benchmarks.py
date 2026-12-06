from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchlab.benchmarks import BENCHMARK_NAMES, GSM8KBenchmark, SmokeBenchmark, build_benchmark
from benchlab.benchmarks.gsm8k import _default_path, _verify
from benchlab.config import BenchmarkConfig
from benchlab.errors import BenchmarkError, ConfigError

FIXTURE = Path(__file__).parent / "fixtures" / "tiny-gsm8k.jsonl"


def test_smoke_has_twelve_unique_items_and_metadata() -> None:
    benchmark = SmokeBenchmark()
    items = benchmark.items()
    assert len(items) == 12
    assert len({item.id for item in items}) == 12
    assert {item.category for item in items} == {"mcq", "numeric"}
    assert benchmark.metadata()["license"] == "CC0-1.0"
    assert benchmark.items(limit=3) == items[:3]


def test_smoke_prompts_and_scoring() -> None:
    benchmark = SmokeBenchmark()
    mcq = benchmark.items()[0]
    messages = benchmark.build_messages(mcq)
    assert messages[0].role == "system"
    assert "A. 54" in messages[1].content
    assert benchmark.score(mcq, "Answer: B").correct is True
    assert benchmark.score(mcq, "Answer: C").correct is False

    numeric = benchmark.items()[6]
    assert "####" in benchmark.build_messages(numeric)[1].content
    assert benchmark.score(numeric, "17 + 25 = 42\n#### 42").correct is True
    assert benchmark.score(numeric, "#### 41").correct is False
    assert benchmark.score(numeric, "B").correct is False


def test_smoke_rejects_parameters() -> None:
    with pytest.raises(ConfigError):
        SmokeBenchmark.from_config({"limit": 3})


def test_gsm8k_fixture_is_parsed_and_scored() -> None:
    benchmark = GSM8KBenchmark(path=FIXTURE)
    items = benchmark.items()
    assert len(items) == 4
    assert items[0].id == "gsm8k-test-0001"
    assert items[0].data["expected"] == 12.0
    assert benchmark.items(limit=2) == items[:2]

    messages = benchmark.build_messages(items[0])
    assert messages[0].role == "system"
    assert "Tom has 5 apples" in messages[1].content
    assert benchmark.score(items[0], "5 + 7 = 12\n#### 12").correct is True
    assert benchmark.score(items[0], "\\boxed{12}").correct is True
    assert benchmark.score(items[0], "#### 13").correct is False
    assert benchmark.score(items[0], "I cannot solve it").correct is False


def test_gsm8k_metadata_documents_the_source() -> None:
    benchmark = GSM8KBenchmark(path=FIXTURE)
    metadata = benchmark.metadata()
    assert metadata["name"] == "gsm8k"
    assert metadata["license"] == "MIT"
    assert metadata["source"].startswith("https://")
    assert metadata["metric"] == "accuracy"


def test_gsm8k_rejects_malformed_files(tmp_path: Path) -> None:
    missing_marker = tmp_path / "bad.jsonl"
    missing_marker.write_text(json.dumps({"question": "q", "answer": "no marker"}) + "\n")
    with pytest.raises(BenchmarkError, match="####"):
        GSM8KBenchmark(path=missing_marker).items()

    invalid_json = tmp_path / "invalid.jsonl"
    invalid_json.write_text("{not json}\n")
    with pytest.raises(BenchmarkError, match="invalid JSON"):
        GSM8KBenchmark(path=invalid_json).items()

    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(BenchmarkError, match="empty"):
        GSM8KBenchmark(path=empty).items()


def test_gsm8k_rejects_unknown_parameters() -> None:
    with pytest.raises(ConfigError):
        GSM8KBenchmark.from_config({"mystery": 1})
    with pytest.raises(ConfigError):
        GSM8KBenchmark.from_config({"path": 3})


def test_pinned_file_hash_is_enforced(tmp_path: Path) -> None:
    path = tmp_path / "gsm8k.jsonl"
    path.write_text("not the dataset")
    with pytest.raises(BenchmarkError, match="SHA-256"):
        _verify(path)
    assert not path.exists()


def test_data_dir_can_be_overridden(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BENCHLAB_DATA_DIR", str(tmp_path))
    assert _default_path() == tmp_path / "datasets" / "gsm8k-test.jsonl"


def test_registry_lists_and_builds_known_benchmarks() -> None:
    assert BENCHMARK_NAMES == ("gsm8k", "smoke")
    assert isinstance(build_benchmark(BenchmarkConfig(name="smoke")), SmokeBenchmark)
    assert isinstance(
        build_benchmark(BenchmarkConfig(name="gsm8k", params={"path": str(FIXTURE)})),
        GSM8KBenchmark,
    )
    with pytest.raises(ConfigError, match="unknown benchmark"):
        build_benchmark(BenchmarkConfig(name="mmlu"))
