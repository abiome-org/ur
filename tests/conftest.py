"""Shared pytest fixtures for ur v2 tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import ur


@pytest.fixture
def isolated_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point UR_STORE to an isolated temp directory for every test."""
    store = tmp_path / "store"
    monkeypatch.setenv("UR_STORE", str(store))
    # Clear ambient harness env vars unless a test explicitly sets them.
    for key in list(os.environ):
        if key.startswith(("UR_HARNESS", "UR_SESSION_ID", "UR_TRANSCRIPT", "UR_MODEL")):
            monkeypatch.delenv(key, raising=False)
    return store


@pytest.fixture
def sample_project(tmp_path: Path, isolated_store: Path) -> Path:
    """Create a small sample project directory (uninitialized)."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".gitignore").write_text("*.tmp\nbuild/\n", encoding="utf-8")
    (proj / "app.py").write_text(
        "def alpha():\n    return 1\n\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
    )
    (proj / "README.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    return proj


def run_cli(
    args: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        [sys.executable, "-m", "ur", *args],
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"ur {' '.join(args)} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def write_custom_config(project: Path, body: str) -> None:
    cfg = project / ".ur" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(body, encoding="utf-8")
