"""Daemonless flock-backed resource pool: submit, queue probe, reconcile, wait, kill."""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from . import execute
from .config import Config
from .store import Store
from .util import UrError, force_rmtree, id_sort_key, now

ACTIVE_STATUSES = frozenset({"queued", "running"})
TERMINAL_STATUSES = frozenset({"ok", "failed", "timeout", "killed"})

# Grace period for a freshly spawned _runner process to record its PID in run.json.
SPAWN_BOOT_GRACE_S = 15.0


def probe_free_slots(store: Store, resource: str, n_slots: int) -> list[int]:
    """Return slot indices on `resource` that are not currently locked exclusively."""
    free: list[int] = []
    for idx in range(n_slots):
        path = store.slot_lock_path(resource, idx)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            free.append(idx)
        except BlockingIOError:
            pass
        finally:
            os.close(fd)
    return free


def try_acquire_slot(store: Store, resource: str, idx: int) -> int | None:
    """Attempt a non-blocking exclusive flock on `(resource, idx)`.

    Returns the open file descriptor (non-inheritable) if acquired, else None.
    """
    path = store.slot_lock_path(resource, idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    os.set_inheritable(fd, False)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise


def release_slot(fd: int | None) -> None:
    if fd is None:
        return
    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    with contextlib.suppress(OSError):
        os.close(fd)


def queue_sort_key(run: dict[str, Any]) -> tuple[int, float, tuple[str, int, str]]:
    return (
        -int(run.get("priority", 0)),
        float(run.get("created_at", 0.0)),
        id_sort_key(str(run.get("id", ""))),
    )


def _is_runner_dead(run: dict[str, Any]) -> bool:
    runner = run.get("runner")
    if runner:
        return not execute.alive(runner)
    created = float(run.get("created_at") or 0.0)
    return (now() - created) > SPAWN_BOOT_GRACE_S


def reconcile_run(store: Store, run: dict[str, Any]) -> dict[str, Any]:
    """If an active run's _runner process died unexpectedly, mark it failed and clean up."""
    status = run.get("status")
    if status not in ACTIVE_STATUSES:
        return run
    if not _is_runner_dead(run):
        return run
    rid = run["id"]
    child_to_kill: dict[str, Any] | None = None
    with store.run_lock(rid):
        fresh = store.load_run(rid)
        if fresh.get("status") not in ACTIVE_STATUSES or not _is_runner_dead(fresh):
            return fresh
        child_to_kill = fresh.get("child")
        t = now()
        fresh["status"] = "failed"
        fresh["finished_at"] = t
        if fresh.get("started_at") is not None and fresh.get("wall_s") is None:
            fresh["wall_s"] = round(max(0.0, t - float(fresh["started_at"])), 4)
        fresh["child"] = None
        store.save_run(fresh)
        run = fresh
    if child_to_kill and execute.alive(child_to_kill):
        execute.kill_group(int(child_to_kill["pid"]), grace=2.0)
    tmp_dir = store.run_tmp_dir(rid)
    if tmp_dir.exists():
        force_rmtree(tmp_dir)
    return run


def reconcile_runs(store: Store, *, resource: str | None = None) -> list[dict[str, Any]]:
    runs = store.all_runs()
    out: list[dict[str, Any]] = []
    for run in runs:
        if resource is not None and run.get("resource") != resource:
            continue
        if run.get("status") in ACTIVE_STATUSES:
            run = reconcile_run(store, run)
        out.append(run)
    return out


def resource_occupancy(store: Store, cfg: Config) -> dict[str, dict[str, int]]:
    """Per-resource slot occupancy and queue depth."""
    runs = reconcile_runs(store)
    out: dict[str, dict[str, int]] = {}
    for name, rcfg in cfg.resources.items():
        free = len(probe_free_slots(store, name, rcfg.count))
        busy = rcfg.count - free
        queued = sum(1 for r in runs if r.get("resource") == name and r.get("status") == "queued")
        out[name] = {
            "total": rcfg.count,
            "busy": busy,
            "free": free,
            "queued": queued,
        }
    return out


def submit(
    store: Store,
    cfg: Config,
    *,
    node: str,
    workspace: str | None,
    cmd: str,
    resource: str,
    priority: int = 0,
    timeout: float | None = None,
    coords: dict[str, Any] | None = None,
    mounts: dict[str, str] | None = None,
    agent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a queued run record and spawn a detached `python -m ur._runner` process."""
    if resource not in cfg.resources:
        avail = ", ".join(cfg.resources)
        raise UrError(f"Unknown resource {resource!r}. Configured resources: {avail}.")
    if not cmd.strip():
        raise UrError("Command cannot be empty.")
    if timeout is not None and timeout <= 0:
        raise UrError("Timeout must be a positive number of seconds.")

    rid = store.new_id("r")
    run_dir = store.run_dir(rid)
    run_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "id": rid,
        "node": node,
        "workspace": workspace,
        "cmd": cmd,
        "resource": resource,
        "slot": None,
        "priority": int(priority),
        "status": "queued",
        "exit": None,
        "wall_s": None,
        "coords": dict(coords or {}),
        "metrics": {},
        "mounts": dict(mounts or {}),
        "timeout": float(timeout) if timeout is not None else None,
        "runner": None,
        "child": None,
        "agent": dict(agent or {}),
        "created_at": now(),
        "started_at": None,
        "finished_at": None,
    }
    store.save_run(record)

    # Spawn detached runner; returns in a few milliseconds.
    runner_err = run_dir / "run.log"
    with open(runner_err, "ab") as log_f:
        proc = subprocess.Popen(
            [sys.executable, "-m", "ur._runner", str(store.root), rid],
            cwd=str(store.root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_f,
            start_new_session=True,
            close_fds=True,
        )
    # Prevent Python ResourceWarning for intentionally detached child.
    proc.returncode = 0
    return record


def wait_runs(
    store: Store,
    rids: Iterable[str],
    *,
    any_one: bool = False,
    timeout: float | None = None,
) -> list[dict[str, Any]]:
    """Wait until all (or any one) of `rids` reach a terminal status.

    Raises TimeoutError if `timeout` expires before the condition is satisfied.
    """
    watched = list(dict.fromkeys(rids))
    if not watched:
        return []
    # Validate all exist upfront.
    for rid in watched:
        store.load_run(rid)

    deadline = (now() + timeout) if timeout is not None else None
    sleep_s = 0.05
    while True:
        states = [reconcile_run(store, store.load_run(rid)) for rid in watched]
        done = [r for r in states if r.get("status") in TERMINAL_STATUSES]
        if any_one and done:
            return done
        if not any_one and len(done) == len(watched):
            return states
        if deadline is not None:
            rem = deadline - now()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for runs: {', '.join(watched)}")
            time.sleep(min(sleep_s, rem))
        else:
            time.sleep(sleep_s)
        sleep_s = min(0.15, sleep_s * 1.15)


def kill_run(store: Store, rid: str) -> dict[str, Any]:
    """Stop a queued or running job cleanly and mark it killed."""
    with store.run_lock(rid):
        run = store.load_run(rid)
        if run.get("status") in TERMINAL_STATUSES:
            return run
        runner_proc = run.get("runner")
        child_proc = run.get("child")
        t = now()
        run["status"] = "killed"
        run["finished_at"] = t
        if run.get("started_at") is not None and run.get("wall_s") is None:
            run["wall_s"] = round(max(0.0, t - float(run["started_at"])), 4)
        store.save_run(run)

    if child_proc and execute.alive(child_proc):
        execute.kill_group(int(child_proc["pid"]), grace=2.0)
    if runner_proc and execute.alive(runner_proc):
        execute.stop(runner_proc, grace=3.0)

    tmp_dir = store.run_tmp_dir(rid)
    if tmp_dir.exists():
        force_rmtree(tmp_dir)

    with store.run_lock(rid):
        run = store.load_run(rid)
        run["status"] = "killed"
        run["child"] = None
        if run.get("finished_at") is None:
            run["finished_at"] = now()
        store.save_run(run)
        return run
