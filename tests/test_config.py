from __future__ import annotations

from pathlib import Path

import pytest

from benchlab.config import RunConfig, load_config
from benchlab.errors import ConfigError


def minimal_payload() -> dict:
    return {
        "run": {"label": "demo", "workdir": "out"},
        "model": {"type": "mock", "name": "m", "params": {"strategy": "fixed", "response": "A"}},
        "benchmark": {"name": "smoke", "limit": 3},
        "generation": {"temperature": 0.0},
        "execution": {"concurrency": 4},
    }


def test_defaults_are_explicit_and_sane() -> None:
    config = RunConfig.parse(minimal_payload())
    assert config.generation.temperature == 0.0
    assert config.generation.seed == 0
    assert config.execution.concurrency == 4
    assert config.execution.max_attempts == 3
    assert config.cache.path == Path(".benchlab/cache.sqlite3")
    assert config.benchmark.limit == 3


def test_unknown_keys_are_rejected_at_every_level() -> None:
    payload = minimal_payload()
    payload["mystery"] = True
    with pytest.raises(ConfigError, match="unknown key"):
        RunConfig.parse(payload)

    payload = minimal_payload()
    payload["model"]["temperature"] = 0.2
    with pytest.raises(ConfigError, match="unknown key"):
        RunConfig.parse(payload)

    payload = minimal_payload()
    payload["execution"] = {"concurency": 4}
    with pytest.raises(ConfigError, match="unknown key"):
        RunConfig.parse(payload)


def test_missing_sections_are_rejected() -> None:
    payload = minimal_payload()
    del payload["benchmark"]
    with pytest.raises(ConfigError, match="missing required section"):
        RunConfig.parse(payload)


@pytest.mark.parametrize(
    ("section", "values"),
    [
        ("run", {"label": ""}),
        ("run", {"label": "x", "workdir": ""}),
        ("model", {"type": "", "name": "m"}),
        ("benchmark", {"name": "smoke", "limit": 0}),
        ("generation", {"temperature": -0.1}),
        ("generation", {"temperature": 2.1}),
        ("generation", {"max_tokens": 0}),
        ("generation", {"seed": -1}),
        ("execution", {"concurrency": 0}),
        ("execution", {"requests_per_second": 0}),
        ("execution", {"timeout_s": 0}),
        ("execution", {"max_attempts": 0}),
        ("execution", {"backoff_base_s": 2, "backoff_max_s": 1}),
        ("cache", {"path": ""}),
    ],
)
def test_invalid_values_are_rejected(section: str, values: dict) -> None:
    payload = minimal_payload()
    payload[section] = values
    with pytest.raises(ConfigError):
        RunConfig.parse(payload)


def test_stop_string_is_normalised_to_a_tuple() -> None:
    payload = minimal_payload()
    payload["generation"] = {"stop": "###"}
    config = RunConfig.parse(payload)
    assert config.generation.stop == ("###",)


def test_fingerprint_is_stable_and_ignores_operational_settings() -> None:
    first = RunConfig.parse(minimal_payload())
    second_payload = minimal_payload()
    second_payload["run"]["label"] = "another label"
    second_payload["run"]["workdir"] = "elsewhere"
    second_payload["execution"]["concurrency"] = 16
    second_payload["cache"] = {"path": "cache.sqlite3"}
    second = RunConfig.parse(second_payload)
    assert first.fingerprint == second.fingerprint


def test_fingerprint_changes_with_anything_that_changes_answers() -> None:
    base = RunConfig.parse(minimal_payload())
    payload = minimal_payload()
    payload["generation"]["temperature"] = 0.7
    assert RunConfig.parse(payload).fingerprint != base.fingerprint

    payload = minimal_payload()
    payload["model"]["name"] = "other-model"
    assert RunConfig.parse(payload).fingerprint != base.fingerprint

    payload = minimal_payload()
    payload["benchmark"]["params"] = {"path": "x.jsonl"}
    assert RunConfig.parse(payload).fingerprint != base.fingerprint


def test_display_name_prefers_the_label() -> None:
    payload = minimal_payload()
    payload["model"]["label"] = "Readable name"
    config = RunConfig.parse(payload)
    assert config.model.display_name == "Readable name"

    payload = minimal_payload()
    assert RunConfig.parse(payload).model.display_name == "m"


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        """
run:
  label: yaml-run
model:
  type: mock
  name: m
benchmark:
  name: smoke
""",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.run.label == "yaml-run"


def test_every_shipped_configuration_parses() -> None:
    config_dir = Path(__file__).parents[1] / "configs"
    paths = sorted(config_dir.glob("*.yaml"))
    assert paths, "no example configurations found"
    for path in paths:
        config = load_config(path)
        assert config.run.label
        assert config.model.type


def test_load_config_rejects_empty_and_invalid_yaml(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        load_config(empty)

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("run: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(invalid)

    missing = tmp_path / "missing.yaml"
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(missing)
