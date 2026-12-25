"""Daemonless flock-backed resource pool: admission control, fair-share queue, cgroup-escaped execution, wait, kill."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from . import execute
from .config import Config
from .store import Store
from .util import UrError, force_rmtree, id_sort_key, now

ACTIVE_STATUSES = frozenset({"queued", "running"})
TERMINAL_STATUSES = frozenset({"ok", "failed", "timeout", "killed"})
RUN_KINDS = ("candidate", "baseline", "control", "ablation", "diagnostic")

# Grace period for a freshly spawned _runner process to record its PID in run.json.
SPAWN_BOOT_GRACE_S = 15.0


def validate_run_kind(kind: str) -> str:
    if kind not in RUN_KINDS:
        raise UrError(f"Invalid run kind {kind!r}. Choose one of: {', '.join(RUN_KINDS)}.")
    return kind


def detect_snapshot_escape(cmd: str, project_root: Path) -> bool:
    """Detect commands that explicitly escape the immutable run snapshot back to the mutable project root."""
    root_s = str(project_root.resolve())
    if not root_s or root_s == "/":
        return False
    escaped_root = re.escape(root_s)
    # Match `cd <project_root>`, `PYTHONPATH=<project_root>...`, or `pushd <project_root>` (including inside quotes).
    patterns = (
        rf"(?:^|[;&|(\s'\"])(?:cd|pushd)\s+['\"]?{escaped_root}(?:['\"\s;/&|]|$)",
        rf"PYTHONPATH\s*=\s*['\"]?[^'\"\s]*{escaped_root}",
    )
    return any(re.search(pat, cmd) for pat in patterns)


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


def release_slot(fd: int | None, *, store: Store | None = None, resource: str | None = None) -> None:
    if fd is None:
        return
    with contextlib.suppress(OSError):
        fcntl.flock(fd, fcntl.LOCK_UN)
    with contextlib.suppress(OSError):
        os.close(fd)
    if store is not None and resource is not None:
        store.touch_slot_notify(resource)


def queue_sort_key(run: dict[str, Any]) -> tuple[int, float, tuple[str, int, str]]:
    return (
        -int(run.get("priority", 0)),
        float(run.get("created_at", 0.0)),
        id_sort_key(str(run.get("id", ""))),
    )


def _session_key(run: dict[str, Any]) -> str:
    sid = run.get("session_id")
    if not sid:
        agent = run.get("agent")
        if isinstance(agent, dict):
            sid = agent.get("session_id")
    return str(sid or run.get("workspace") or "_default")


def rank_queued_runs(
    queued: list[dict[str, Any]],
    running: list[dict[str, Any]],
    *,
    fair_share: bool = True,
) -> list[dict[str, Any]]:
    """Order queued runs deterministically by priority + session fair-share round-robin.

    Higher priority always runs before lower priority. Within the same priority tier,
    when `fair_share=True`, sessions are interleaved by `(active_slots + per_session_ordinal)`
    so one agent flooding the queue cannot starve sibling sessions.
    """
    if not fair_share or len(queued) <= 1:
        return sorted(queued, key=queue_sort_key)

    active_by_sess: dict[str, int] = {}
    for r in running:
        sk = _session_key(r)
        active_by_sess[sk] = active_by_sess.get(sk, 0) + 1

    # First sort in FIFO order per (priority, session) so each session's own jobs keep FIFO order.
    base_sorted = sorted(queued, key=queue_sort_key)
    ordinal: dict[tuple[int, str], int] = {}
    scored: list[tuple[tuple[int, int, float, tuple[str, int, str]], dict[str, Any]]] = []
    for r in base_sorted:
        prio = int(r.get("priority", 0))
        sk = _session_key(r)
        idx = ordinal.get((prio, sk), 0)
        ordinal[(prio, sk)] = idx + 1
        fair_rank = active_by_sess.get(sk, 0) + idx
        key = (-prio, fair_rank, float(r.get("created_at", 0.0)), id_sort_key(str(r.get("id", ""))))
        scored.append((key, r))

    scored.sort(key=lambda pair: pair[0])
    return [r for _, r in scored]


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
        store.clear_active(run["id"])
        return run
    if not _is_runner_dead(run):
        return run
    rid = run["id"]
    child_to_kill: dict[str, Any] | None = None
    unit_to_stop: str | None = None
    with store.run_lock(rid):
        fresh = store.load_run(rid)
        if fresh.get("status") not in ACTIVE_STATUSES:
            store.clear_active(rid)
            return fresh
        if not _is_runner_dead(fresh):
            return fresh
        child_to_kill = fresh.get("child")
        unit_to_stop = fresh.get("unit")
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
    if unit_to_stop:
        execute.stop_unit(unit_to_stop)
    tmp_dir = store.run_tmp_dir(rid)
    if tmp_dir.exists():
        force_rmtree(tmp_dir)
    env_file = store.run_env_file(rid)
    with contextlib.suppress(FileNotFoundError, OSError):
        env_file.unlink()
    return run


def reconcile_active(store: Store, *, resource: str | None = None) -> list[dict[str, Any]]:
    """Reconcile and return ONLY active (queued/running) runs in O(active) time."""
    active_entries = store.active_runs(resource=resource)
    live: list[dict[str, Any]] = []
    for entry in active_entries:
        rid = entry["id"]
        if entry.get("status") not in ACTIVE_STATUSES:
            store.clear_active(rid)
            continue
        if _is_runner_dead(entry):
            fresh = reconcile_run(store, store.load_run(rid))
            if fresh.get("status") in ACTIVE_STATUSES:
                live.append(fresh)
        else:
            live.append(entry)
    return live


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
    """Per-resource slot occupancy and queue depth in O(active) time."""
    active = reconcile_active(store)
    out: dict[str, dict[str, int]] = {}
    for name, rcfg in cfg.resources.items():
        free = len(probe_free_slots(store, name, rcfg.count))
        busy = rcfg.count - free
        queued = sum(1 for r in active if r.get("resource") == name and r.get("status") == "queued")
        out[name] = {
            "total": rcfg.count,
            "busy": busy,
            "free": free,
            "queued": queued,
        }
    return out


def _write_env_handoff(env_file: Path) -> None:
    """Write caller environment to a mode-0600 temp file so cgroup-escaped runners inherit it safely."""
    env_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(os.environ)).encode("utf-8")
    fd = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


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
    stall_timeout: float | None = None,
    coords: dict[str, Any] | None = None,
    mounts: dict[str, str] | None = None,
    agent: dict[str, Any] | None = None,
    kind: str = "candidate",
    group: str | None = None,
    replace: bool = False,
    allow_duplicate: bool = False,
    ancestor_nodes: set[str] | None = None,
) -> dict[str, Any]:
    """Validate admission limits, create a queued run record, and spawn a cgroup-escaped runner."""
    if resource not in cfg.resources:
        avail = ", ".join(cfg.resources)
        raise UrError(f"Unknown resource {resource!r}. Configured resources: {avail}.")
    if not cmd.strip():
        raise UrError("Command cannot be empty.")
    validate_run_kind(kind)
    res_cfg = cfg.resources[resource]
    eff_timeout = timeout if timeout is not None else res_cfg.default_timeout
    if eff_timeout is not None and eff_timeout <= 0:
        raise UrError("Timeout must be a positive number of seconds.")
    eff_stall = stall_timeout if stall_timeout is not None else res_cfg.stall_timeout
    if eff_stall is not None and eff_stall <= 0:
        raise UrError("Stall timeout must be a positive number of seconds.")

    norm_mounts = dict(mounts or {})
    agent_dict = dict(agent or {})
    sess_id = str(agent_dict.get("session_id") or workspace or "_default")

    # Optional --replace: atomically mark & cancel obsolete queued runs in the same group (or ancestor lineage).
    replaced_ids: list[str] = []
    active_on_res = reconcile_active(store, resource=resource)
    if replace:
        to_replace: list[str] = []
        for other in active_on_res:
            if other.get("status") != "queued":
                continue
            should_replace = False
            if group and other.get("group") == group:
                should_replace = True
            elif not group and workspace and other.get("workspace") == workspace:
                if ancestor_nodes is None or other.get("node") in ancestor_nodes or other.get("node") == node:
                    should_replace = True
            if should_replace:
                to_replace.append(other["id"])
        if to_replace:
            killed_recs = _kill_many(store, to_replace, queued_only=True)
            replaced_ids = [r["id"] for r in killed_recs]
            active_on_res = reconcile_active(store, resource=resource)

    # Active duplicate check (prevents accidental double-submission of identical work).
    if not allow_duplicate:
        for other in active_on_res:
            if (
                other.get("node") == node
                and other.get("cmd") == cmd
                and dict(other.get("mounts") or {}) == norm_mounts
            ):
                raise UrError(
                    f"Identical run already {other['status']} as {other['id']} on {resource}. "
                    f"Wait on it with `ur wait {other['id']}` or pass `--allow-duplicate`."
                )

    # Hard admission control: prevent runaway speculative queue spirals.
    queued_all = [r for r in active_on_res if r.get("status") == "queued"]
    max_q = res_cfg.effective_max_queued
    if max_q > 0 and len(queued_all) >= max_q:
        raise UrError(
            f"Queue limit reached for resource {resource!r} ({len(queued_all)}/{max_q} queued). "
            f"Wait for existing runs (`ur wait`), clear stale jobs (`ur kill --queued -r {resource}`), "
            f"or pass `--replace` / raise `resources.{resource}.max_queued` in .ur/config.toml."
        )

    max_q_sess = res_cfg.effective_max_queued_per_session
    if max_q_sess > 0:
        queued_sess = [r for r in queued_all if _session_key(r) == sess_id]
        if len(queued_sess) >= max_q_sess:
            raise UrError(
                f"Per-session queue limit reached for {resource!r} ({len(queued_sess)}/{max_q_sess} queued by this session). "
                f"Inspect backlog (`ur jobs --active -r {resource}`) or supersede queued jobs with `--replace` / `ur kill --queued`."
            )

    escaped = detect_snapshot_escape(cmd, cfg.project)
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
        "kind": kind,
        "group": group,
        "status": "queued",
        "exit": None,
        "wall_s": None,
        "peak_rss_mb": None,
        "coords": dict(coords or {}),
        "metrics": {},
        "invariants": None,
        "mounts": norm_mounts,
        "timeout": float(eff_timeout) if eff_timeout is not None else None,
        "stall_timeout": float(eff_stall) if eff_stall is not None else None,
        "timeout_reason": None,
        "escaped_snapshot": escaped,
        "replaced": replaced_ids,
        "runner": None,
        "unit": None,
        "child": None,
        "agent": agent_dict,
        "created_at": now(),
        "started_at": None,
        "finished_at": None,
    }
    store.save_run(record)

    env_file = store.run_env_file(rid)
    _write_env_handoff(env_file)
    unit_name = execute.make_unit_name(store.root, rid)
    runner_ident, unit = execute.spawn_detached(
        [sys.executable, "-m", "ur._runner", str(store.root), rid],
        cwd=store.root,
        log_path=store.run_log(rid),
        unit_name=unit_name,
        env_file=env_file,
    )
    if runner_ident is not None or unit is not None:
        with store.run_lock(rid):
            fresh = store.load_run(rid)
            if runner_ident is not None and not fresh.get("runner"):
                fresh["runner"] = runner_ident
            if unit is not None and not fresh.get("unit"):
                fresh["unit"] = unit
            if fresh.get("status") in ACTIVE_STATUSES:
                store.save_run(fresh)
            record = fresh
    return record


def wait_runs(
    store: Store,
    rids: Iterable[str],
    *,
    any_one: bool = False,
    fail_fast: bool = False,
    timeout: float | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    progress_interval: float = 15.0,
) -> list[dict[str, Any]]:
    """Wait until all (or any one) of `rids` reach a terminal status.

    If `fail_fast=True`, returns immediately when any watched run reaches a non-`ok`
    terminal status (`failed`, `timeout`, `killed`).
    Fires `on_event(event_kind, run_dict)` on state transitions and periodic heartbeats.
    """
    watched = list(dict.fromkeys(rids))
    if not watched:
        return []
    for rid in watched:
        store.load_run(rid)

    # Finished records stay as first read until returned: they can hold megabytes of metrics.
    latest: dict[str, dict[str, Any]] = {}
    prev_status: dict[str, str] = {}
    last_progress = now()
    deadline = (now() + timeout) if timeout is not None else None
    sleep_s = 0.05

    while True:
        for rid in watched:
            if rid not in latest or latest[rid].get("status") not in TERMINAL_STATUSES:
                latest[rid] = reconcile_run(store, store.load_run(rid))
        states = [latest[rid] for rid in watched]

        if on_event is not None:
            for r in states:
                rid = r["id"]
                st = str(r.get("status") or "")
                old = prev_status.get(rid)
                if old is not None and old != st:
                    on_event("transition", r)
                prev_status[rid] = st

        done = [r for r in states if r.get("status") in TERMINAL_STATUSES]
        bad = [r for r in done if r.get("status") != "ok"]
        if fail_fast and bad:
            return [store.load_run(r["id"]) for r in bad]
        if (any_one and done) or len(done) == len(watched):
            return [store.load_run(r["id"]) for r in done]

        t_now = now()
        if on_event is not None and progress_interval > 0 and (t_now - last_progress) >= progress_interval:
            last_progress = t_now
            for r in states:
                if r.get("status") == "running":
                    on_event("heartbeat", r)

        if deadline is not None:
            rem = deadline - t_now
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for runs: {', '.join(watched)}")
            time.sleep(min(sleep_s, rem))
        else:
            time.sleep(sleep_s)
        sleep_s = min(0.15, sleep_s * 1.15)


def kill_run(store: Store, rid: str) -> dict[str, Any]:
    """Stop a queued or running job cleanly (process group + runner + cgroup unit) and mark it killed."""
    with store.run_lock(rid):
        run = store.load_run(rid)
        if run.get("status") in TERMINAL_STATUSES:
            store.clear_active(rid)
            return run
        runner_proc = run.get("runner")
        child_proc = run.get("child")
        unit = run.get("unit")
        res = run.get("resource")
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
    if unit:
        execute.stop_unit(unit)

    tmp_dir = store.run_tmp_dir(rid)
    if tmp_dir.exists():
        force_rmtree(tmp_dir)
    env_file = store.run_env_file(rid)
    with contextlib.suppress(FileNotFoundError, OSError):
        env_file.unlink()
    if res:
        store.touch_slot_notify(str(res))

    with store.run_lock(rid):
        run = store.load_run(rid)
        run["status"] = "killed"
        run["child"] = None
        if run.get("finished_at") is None:
            run["finished_at"] = now()
        store.save_run(run)
        return run


def _kill_many(store: Store, rids: list[str], *, queued_only: bool = False) -> list[dict[str, Any]]:
    """Two-phase bulk kill: atomically mark ALL matching runs killed before terminating runners.

    Prevents a later queued job from grabbing a freed slot while earlier runners are stopping.
    """
    marked: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None, str | None, str | None]] = []
    for rid in rids:
        with store.run_lock(rid):
            run = store.load_run(rid)
            st = run.get("status")
            if st in TERMINAL_STATUSES:
                store.clear_active(rid)
                continue
            if queued_only and st != "queued":
                continue
            runner_proc = run.get("runner")
            child_proc = run.get("child")
            unit = run.get("unit")
            res = run.get("resource")
            t = now()
            run["status"] = "killed"
            run["finished_at"] = t
            if run.get("started_at") is not None and run.get("wall_s") is None:
                run["wall_s"] = round(max(0.0, t - float(run["started_at"])), 4)
            store.save_run(run)
            marked.append((rid, child_proc, runner_proc, unit, res))

    touched_res: set[str] = set()
    for rid, child_proc, runner_proc, unit, res in marked:
        if child_proc and execute.alive(child_proc):
            execute.kill_group(int(child_proc["pid"]), grace=2.0)
        if runner_proc and execute.alive(runner_proc):
            execute.stop(runner_proc, grace=3.0)
        if unit:
            execute.stop_unit(unit)
        tmp_dir = store.run_tmp_dir(rid)
        if tmp_dir.exists():
            force_rmtree(tmp_dir)
        env_file = store.run_env_file(rid)
        with contextlib.suppress(FileNotFoundError, OSError):
            env_file.unlink()
        if res:
            touched_res.add(str(res))

    for res in touched_res:
        store.touch_slot_notify(res)

    results: list[dict[str, Any]] = []
    for rid, *_ in marked:
        with store.run_lock(rid):
            run = store.load_run(rid)
            run["status"] = "killed"
            run["child"] = None
            if run.get("finished_at") is None:
                run["finished_at"] = now()
            store.save_run(run)
            results.append(run)
    return results


def kill_matching(
    store: Store,
    *,
    queued_only: bool = True,
    resource: str | None = None,
    group: str | None = None,
    node: str | None = None,
    workspace: str | None = None,
    session_id: str | None = None,
    nodes_in: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Kill active runs matching the given filter criteria using two-phase atomic marking."""
    active = reconcile_active(store, resource=resource)
    matching_ids: list[str] = []
    for entry in active:
        if queued_only and entry.get("status") != "queued":
            continue
        if group is not None and entry.get("group") != group:
            continue
        if node is not None and entry.get("node") != node:
            continue
        if workspace is not None and entry.get("workspace") != workspace:
            continue
        if session_id is not None and _session_key(entry) != session_id:
            continue
        if nodes_in is not None and entry.get("node") not in nodes_in:
            continue
        matching_ids.append(entry["id"])
    return _kill_many(store, matching_ids, queued_only=queued_only)
