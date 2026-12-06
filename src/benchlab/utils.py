"""Small helpers shared by the harness.

Nothing here knows about models or benchmarks; keeping the utilities generic
makes them easy to test and keeps the dependency graph acyclic.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def canonical_json(payload: Any) -> str:
    """Serialise a payload the same way every time.

    Cache keys and configuration fingerprints are built from this string, so
    key order and insignificant whitespace must never depend on how a dict was
    constructed.
    """
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def new_run_id(now: datetime | None = None) -> str:
    """A sortable, collision-resistant identifier: timestamp plus randomness."""
    moment = now or datetime.now(UTC)
    return f"{moment.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def get_git_state(repo: Path | None = None) -> tuple[str | None, bool | None]:
    """Return ``(commit, dirty)`` for the checkout containing ``repo``.

    A source archive or a machine without git is normal, not an error: the
    result is ``(None, None)`` and the report says the information is unknown.
    """
    cwd = repo or Path.cwd()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if commit.returncode != 0:
            return None, None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return commit.stdout.strip(), dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


_DOTENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def load_dotenv(path: Path, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Load ``KEY=VALUE`` lines from ``path`` without overriding real env vars.

    The parser is deliberately small: it supports comments, blank lines,
    optional ``export``, and single or double quoted values. It is not a shell,
    and it never executes anything. Values already present in the environment
    win, which is what makes CI and one-off ``KEY=... benchlab run`` overrides
    work as expected.
    """
    env = os.environ if environ is None else environ
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _DOTENV_LINE.match(raw_line)
        if not match:
            continue
        key, value = match.groups()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key in env:
            continue
        loaded[key] = value
        if environ is None:
            os.environ[key] = value
    return loaded
