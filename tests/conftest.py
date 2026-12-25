"""Shared pytest fixtures for ur v2 tests."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from ur import cli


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
    """Run a `ur` command in this process: an interpreter start per call was half the suite's wall time."""
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.dict(os.environ, env or {}),
        contextlib.chdir(cwd),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        try:
            rc = cli.main(args)
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
    proc = subprocess.CompletedProcess(args, rc, out.getvalue(), err.getvalue())
    if check and rc != 0:
        raise AssertionError(f"ur {' '.join(args)} failed (rc={rc}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


def write_custom_config(project: Path, body: str) -> None:
    cfg = project / ".ur" / "config.toml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(body, encoding="utf-8")
