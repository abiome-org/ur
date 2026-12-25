"""Process identity, liveness, cgroup-escaped detachment, process-group kill, RSS, and log tailing."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

_HAVE_PROC = Path("/proc/self/stat").exists()
_UNIT_CLEAN_RE = re.compile(r"[^A-Za-z0-9_.-]+")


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
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    leader = _proc_stat(pgid)
    if leader is None or leader[0] not in ("Z", "X"):
        return True
    # A dead leader keeps its group signalable until its parent reaps it, and the runner reaps only
    # after kill_group returns. Count live members, or every kill waits out its full grace period.
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        with contextlib.suppress(OSError):
            if os.getpgid(int(name)) != pgid:
                continue
            stat = _proc_stat(int(name))
            if stat is None or stat[0] not in ("Z", "X"):
                return True
    return False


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


def proc_rss_mb(pid: int) -> float | None:
    """Return resident set size in MiB for `pid` (Linux /proc), or None if unavailable."""
    if not _HAVE_PROC or pid <= 0:
        return None
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024.0, 1)
    return None


def group_rss_mb(pgid: int) -> float | None:
    """Sum resident set size in MiB across all processes in process group `pgid`."""
    if not _HAVE_PROC or pgid <= 0:
        return None
    total_kb = 0
    found = False
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            if os.getpgid(pid) != pgid:
                continue
            text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total_kb += int(parts[1])
                    found = True
                break
    return round(total_kb / 1024.0, 1) if found else None


def _systemd_user_available() -> bool:
    mode = os.environ.get("UR_DETACH", "auto").strip().lower()
    if mode == "posix":
        return False
    if not shutil.which("systemd-run"):
        return False
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    bus = Path(runtime_dir) / "bus"
    if not bus.exists():
        return False
    return True


def make_unit_name(store_root: Path, rid: str) -> str:
    slug = _UNIT_CLEAN_RE.sub("-", store_root.name).strip("-")[:24] or "ur"
    h = hashlib.sha1(f"{store_root}:{rid}:{time.time_ns()}:{os.getpid()}".encode()).hexdigest()[:8]
    return f"ur-{slug}-{rid}-{h}.service"


def spawn_detached(
    argv: list[str],
    *,
    cwd: Path,
    log_path: Path,
    unit_name: str,
    env_file: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Spawn a detached runner process, escaping the caller's systemd cgroup when available.

    Returns `(runner_identity_or_None, systemd_unit_or_None)`.
    Escaping the caller's cgroup via `systemd-run --user --no-block --collect` ensures
    runs survive agent-session cgroup teardown (e.g. T3/ACP scope restarts).
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if _systemd_user_available():
        cmd = [
            "systemd-run",
            "--user",
            "--no-block",
            "--collect",
            "--quiet",
            f"--unit={unit_name}",
            f"--working-directory={cwd}",
            "--property=KillMode=control-group",
            "--property=StandardInput=null",
            "--property=StandardOutput=null",
            f"--property=StandardError=append:{log_path}",
        ]
        if env_file is not None:
            cmd.append(f"--setenv=UR_RUNNER_ENV={env_file}")
        if os.environ.get("PYTHONPATH"):
            cmd.append(f"--setenv=PYTHONPATH={os.environ['PYTHONPATH']}")
        cmd.append("--")
        cmd.extend(argv)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0)
            if proc.returncode == 0:
                return None, unit_name
        except (OSError, subprocess.TimeoutExpired):
            pass

    # Fallback: POSIX session detachment.
    child_env = dict(os.environ)
    if env_file is not None:
        child_env["UR_RUNNER_ENV"] = str(env_file)
    with open(log_path, "ab") as log_f:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_f,
            start_new_session=True,
            close_fds=True,
        )
    ident = identity(proc.pid)
    # Prevent Python ResourceWarning for intentionally detached child.
    proc.returncode = 0
    return ident, None


def stop_unit(unit: str | None) -> None:
    """Stop a transient systemd user unit (cleans up its entire cgroup cleanly)."""
    if not unit or not shutil.which("systemctl"):
        return
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(
            ["systemctl", "--user", "stop", "--no-block", unit],
            capture_output=True,
            timeout=3.0,
        )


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
