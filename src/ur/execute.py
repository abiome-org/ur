"""Process identity, liveness checking, process-group termination, and log tailing."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path
from typing import Any

_HAVE_PROC = Path("/proc/self/stat").exists()


def _proc_stat(pid: int) -> tuple[str, str] | None:
    """Return (state, starttime) from /proc/<pid>/stat, or None if /proc is unavailable."""
    if not _HAVE_PROC:
        return None
    try:
        data = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return ("X", "")
    except OSError:
        return None
    try:
        fields = data[data.rindex(")") + 2 :].split()
        return fields[0], fields[19]
    except (ValueError, IndexError):
        return None


def identity(pid: int) -> dict[str, Any]:
    stat = _proc_stat(pid)
    return {"pid": pid, "start": stat[1] if stat else None}


def alive(proc: dict[str, Any] | None) -> bool:
    """Whether the process recorded in proc (pid + start time) is still running."""
    if not proc or not proc.get("pid"):
        return False
    pid = int(proc["pid"])
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    stat = _proc_stat(pid)
    if stat is None:
        return True
    state, start = stat
    if state in ("Z", "X"):
        return False
    return not proc.get("start") or proc["start"] == start


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def kill_group(pgid: int, grace: float = 5.0) -> None:
    """SIGTERM a process group, then SIGKILL if still alive after grace seconds."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        return
    end = time.time() + grace
    while time.time() < end:
        if not _group_alive(pgid):
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def stop(proc: dict[str, Any] | None, grace: float = 5.0) -> None:
    """Stop a recorded process (and its process group if it leads one)."""
    if not alive(proc):
        return
    assert proc is not None
    pid = int(proc["pid"])
    try:
        if os.getpgid(pid) == pid:
            kill_group(pid, grace)
            return
    except ProcessLookupError:
        return
    except PermissionError:
        pass
    try:
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    end = time.time() + grace
    while time.time() < end and alive(proc):
        time.sleep(0.05)
    if alive(proc):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def tail(path: Path | str | None, lines: int = 30) -> str:
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 256 * 1024))
            data = f.read().decode(errors="replace")
    except FileNotFoundError:
        return ""
    if lines <= 0:
        return data
    return "\n".join(data.splitlines()[-lines:])
