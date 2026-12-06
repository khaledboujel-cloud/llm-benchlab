from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from benchlab.utils import (
    canonical_json,
    get_git_state,
    load_dotenv,
    new_run_id,
    sha256_file,
    sha256_text,
    utc_now_iso,
)


def test_canonical_json_is_order_independent() -> None:
    assert canonical_json({"b": 2, "a": 1}) == canonical_json({"a": 1, "b": 2})
    assert canonical_json({"a": [1, 2]}) == '{"a":[1,2]}'


def test_hashes_are_stable() -> None:
    assert sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    path = Path("test-hash.txt")
    path.write_text("abc", encoding="utf-8")
    try:
        assert sha256_file(path) == sha256_text("abc")
    finally:
        path.unlink()


def test_run_id_is_sortable_and_unique() -> None:
    moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    first = new_run_id(moment)
    second = new_run_id(moment)
    assert first.startswith("20260102T030405Z-")
    assert first != second


def test_utc_now_iso_is_parseable() -> None:
    value = utc_now_iso()
    assert datetime.fromisoformat(value).tzinfo is not None


def test_git_state_never_raises_outside_a_repository(tmp_path: Path) -> None:
    commit, dirty = get_git_state(tmp_path)
    assert commit is None
    assert dirty is None


def test_load_dotenv_parses_quotes_comments_and_export(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        """
# a comment
export TOKEN=abc
QUOTED="hello world"
SINGLE='single'
EMPTY=
NOT_A_PAIR
""",
        encoding="utf-8",
    )
    loaded = load_dotenv(path, environ={})
    assert loaded == {
        "TOKEN": "abc",
        "QUOTED": "hello world",
        "SINGLE": "single",
        "EMPTY": "",
    }


def test_load_dotenv_does_not_override_real_environment(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / ".env"
    path.write_text("EXISTING=from-file\nFRESH=yes\n", encoding="utf-8")
    monkeypatch.setenv("EXISTING", "from-env")
    monkeypatch.delenv("FRESH", raising=False)

    loaded = load_dotenv(path)

    assert loaded == {"FRESH": "yes"}
    assert os.environ["EXISTING"] == "from-env"
    assert os.environ["FRESH"] == "yes"


def test_load_dotenv_missing_file_is_not_an_error(tmp_path: Path) -> None:
    assert load_dotenv(tmp_path / "absent", environ={}) == {}
