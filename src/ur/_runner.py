"""Detached per-run worker spawned by `ur submit`: `python -m ur._runner <store_root> <rid>`.

Acquires a slot on the target resource via non-blocking kernel `fcntl.flock` using the
O(active) queue index with priority + session fair-share ordering, materializes the
immutable node commit into a throwaway directory, links shared paths (protecting shared
`.venv` from mutation) and read-only artifact mounts, executes the command in its own
process group with live heartbeat/RSS/stall monitoring, extracts metrics, evaluates
invariant bounds, cleans up, and releases the kernel lock.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import execute, invariants, metrics as metrics_mod, pool
from .config import Config, ResourceConfig, load_config
from .store import Store
from .util import force_rmtree, make_read_only, now, remove_path, wrap_command

HEARTBEAT_INTERVAL_S = 5.0


def _symlink_entry(dest: Path, target: Path) -> None:
    if dest.is_symlink() or dest.exists():
        remove_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(target)


def _load_handoff_env() -> dict[str, str]:
    """Load and immediately delete the ephemeral mode-0600 caller env file, if provided."""
    base = dict(os.environ)
    env_path_raw = base.pop("UR_RUNNER_ENV", None)
    if not env_path_raw:
        return base
    env_path = Path(env_path_raw)
    try:
        data = json.loads(env_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            merged = {str(k): str(v) for k, v in data.items()}
            merged.pop("UR_RUNNER_ENV", None)
            base = merged
    except Exception:
        pass
    finally:
        with contextlib.suppress(FileNotFoundError, OSError):
            env_path.unlink()
    return base


def _notify_mtime(store: Store, resource: str) -> float:
    try:
        return store.slot_notify_path(resource).stat().st_mtime
    except OSError:
        return 0.0


def _acquire_queued_slot(
    store: Store,
    rid: str,
    resource: str,
    res_cfg: ResourceConfig,
    stop_flag: list[bool],
) -> tuple[int | None, int | None]:
    """Wait until this run ranks within the free slots (O(active) index), then acquire via flock."""
    n_slots = res_cfg.count
    while not stop_flag[0]:
        run = store.load_run(rid)
        if run.get("status") != "queued":
            return None, None
        if not store.active_path(rid).is_file():
            store.set_active(run)

        # Read the notify stamp before probing, so a release after the probe still cuts the wait short.
        last_ntf = _notify_mtime(store, resource)
        free_slots = pool.probe_free_slots(store, resource, n_slots)
        if not free_slots:
            # Rank can't matter while every slot is held. Skipping the queue scan keeps N waiting
            # runners at O(N) work instead of O(N^2).
            wait_s = 0.45 + random.uniform(0.0, 0.25)
        else:
            active = pool.reconcile_active(store, resource=resource)
            queued = [r for r in active if r.get("status") == "queued"]
            running = [r for r in active if r.get("status") == "running"]
            ordered = pool.rank_queued_runs(queued, running, fair_share=res_cfg.fair_share)
            rank = next((i for i, r in enumerate(ordered) if r["id"] == rid), len(ordered))
            if rank < len(free_slots):
                # Rotate attempt order by rank so top-K concurrent waiters don't collide on slot 0.
                candidates = free_slots[rank:] + free_slots[:rank]
                for idx in candidates:
                    fd = pool.try_acquire_slot(store, resource, idx)
                    if fd is None:
                        continue
                    with store.run_lock(rid):
                        fresh = store.load_run(rid)
                        if fresh.get("status") != "queued" or stop_flag[0]:
                            pool.release_slot(fd, store=store, resource=resource)
                            return None, None
                        fresh["status"] = "running"
                        fresh["slot"] = idx
                        fresh["started_at"] = now()
                        store.save_run(fresh)
                    return idx, fd

            if rank < n_slots:
                wait_s = 0.05 + random.uniform(0.0, 0.05)
            elif rank < max(4, n_slots * 2):
                wait_s = 0.15 + random.uniform(0.0, 0.10)
            else:
                wait_s = 0.45 + random.uniform(0.0, 0.25)

        step = 0.05
        slept = 0.0
        while slept < wait_s and not stop_flag[0]:
            chunk = min(step, wait_s - slept)
            time.sleep(chunk)
            slept += chunk
            if _notify_mtime(store, resource) != last_ntf:
                break

    return None, None


def _finalize_artifacts(artifacts_dir: Path) -> None:
    if not artifacts_dir.is_dir():
        return
    try:
        has_entries = any(artifacts_dir.iterdir())
    except OSError:
        has_entries = False
    if has_entries:
        make_read_only(artifacts_dir)
    else:
        with contextlib.suppress(OSError):
            artifacts_dir.rmdir()


def _last_nonempty_line(log_path: Path) -> str:
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4096))
            chunk = f.read().decode("utf-8", errors="replace")
        for ln in reversed(chunk.splitlines()):
            s = ln.strip()
            if s and not s.startswith("$ "):
                return s[:200]
    except OSError:
        pass
    return ""


def _write_heartbeat(store: Store, rid: str, log_path: Path, pgid: int) -> tuple[float | None, float]:
    """Update live heartbeat JSON; return `(rss_mb, log_mtime)`."""
    t = now()
    log_bytes = 0
    log_mtime = t
    with contextlib.suppress(OSError):
        st = log_path.stat()
        log_bytes = st.st_size
        log_mtime = st.st_mtime
    rss_mb = execute.group_rss_mb(pgid)
    last_line = _last_nonempty_line(log_path)
    with contextlib.suppress(OSError):
        store.write_heartbeat(rid, {
            "ts": t,
            "log_bytes": log_bytes,
            "log_mtime": log_mtime,
            "rss_mb": rss_mb,
            "last_line": last_line,
        })
    return rss_mb, log_mtime


def _has_shared_venv(shared: list[str]) -> bool:
    for rel in shared:
        name = Path(rel).name
        if name in (".venv", "venv"):
            return True
    return False


def _execute_in_slot(
    store: Store,
    cfg: Config,
    rid: str,
    slot_idx: int,
    base_env: dict[str, str],
    stop_flag: list[bool],
) -> None:
    run = store.load_run(rid)
    res_cfg = cfg.resources[run["resource"]]
    node = store.load_node(run["node"])
    tmp_dir = store.run_tmp_dir(rid)
    log_path = store.run_log(rid)
    artifacts_dir = store.artifacts_dir(rid)
    metrics_path = tmp_dir / ".ur_metrics.json"
    started_at = float(run.get("started_at") or now())
    timeout = run.get("timeout")
    stall_timeout = run.get("stall_timeout")

    status = "failed"
    exit_code: int | None = None
    timeout_reason: str | None = None
    extracted_metrics: dict[str, Any] = {}
    inv_verdict: dict[str, Any] | None = None
    peak_rss_mb: float | None = None

    try:
        if tmp_dir.exists():
            force_rmtree(tmp_dir)
        store.materialize(node["commit"], tmp_dir)

        # Link workspace.shared entries from project.
        for rel in cfg.workspace.shared:
            src = cfg.project / rel
            if src.exists():
                _symlink_entry(tmp_dir / rel, src)

        # Link node mounts + run-specific mounts (run overrides node on collision).
        effective_mounts = {**node.get("mounts", {}), **run.get("mounts", {})}
        for rel, mount_rid in effective_mounts.items():
            art = store.artifacts_dir(mount_rid)
            if not art.is_dir():
                raise RuntimeError(f"Mounted run {mount_rid} has no artifacts directory.")
            _symlink_entry(tmp_dir / rel, art)

        artifacts_dir.mkdir(parents=True, exist_ok=True)

        env = dict(base_env)
        env.update(res_cfg.slots[slot_idx].get("env", {}))
        # Protect shared .venv symlinks from `uv run` mutating/reinstalling editable packages into tmp/<rid>.
        if cfg.workspace.protect_venv and _has_shared_venv(cfg.workspace.shared):
            env.setdefault("UV_NO_SYNC", "1")
            env.setdefault("UV_FROZEN", "1")
        env["UR_METRICS"] = str(metrics_path)
        env["UR_ARTIFACTS"] = str(artifacts_dir)
        env["UR_NODE"] = run["node"]
        env["UR_RUN"] = rid
        env["UR_RESOURCE"] = run["resource"]
        env["UR_SLOT"] = str(slot_idx)
        env["UR_PROJECT"] = str(cfg.project)

        full_cmd = wrap_command(res_cfg.wrap, run["cmd"])
        log_path.parent.mkdir(parents=True, exist_ok=True)

        with open(log_path, "ab") as log_f:
            log_f.write(f"$ {full_cmd}\n".encode())
            log_f.flush()
            proc = subprocess.Popen(
                full_cmd,
                shell=True,
                cwd=str(tmp_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            with store.run_lock(rid):
                fresh = store.load_run(rid)
                fresh["child"] = execute.identity(proc.pid)
                store.save_run(fresh)

            deadline = (started_at + float(timeout)) if timeout is not None else None
            last_hb = 0.0
            last_output_ts = started_at
            last_log_size = 0
            with contextlib.suppress(OSError):
                last_log_size = log_path.stat().st_size

            while True:
                if stop_flag[0]:
                    execute.kill_group(proc.pid, grace=2.0)
                    proc.wait()
                    exit_code = proc.returncode
                    status = "killed"
                    break
                t_now = now()
                if deadline is not None and t_now >= deadline:
                    execute.kill_group(proc.pid, grace=2.0)
                    proc.wait()
                    exit_code = proc.returncode
                    status = "timeout"
                    timeout_reason = "wall_timeout"
                    break
                if stall_timeout is not None:
                    cur_size = last_log_size
                    with contextlib.suppress(OSError):
                        cur_size = log_path.stat().st_size
                    if cur_size != last_log_size:
                        last_log_size = cur_size
                        last_output_ts = t_now
                    elif (t_now - last_output_ts) >= float(stall_timeout):
                        with open(log_path, "ab") as lf:
                            lf.write(
                                f"\n[ur] Terminated: no output for {stall_timeout:g}s (stall_timeout).\n".encode()
                            )
                        execute.kill_group(proc.pid, grace=2.0)
                        proc.wait()
                        exit_code = proc.returncode
                        status = "timeout"
                        timeout_reason = "stalled"
                        break
                if (t_now - last_hb) >= HEARTBEAT_INTERVAL_S:
                    last_hb = t_now
                    rss_mb, _ = _write_heartbeat(store, rid, log_path, proc.pid)
                    if rss_mb is not None:
                        peak_rss_mb = rss_mb if peak_rss_mb is None else max(peak_rss_mb, rss_mb)
                try:
                    exit_code = proc.wait(timeout=0.05)
                    status = "ok" if exit_code == 0 else "failed"
                    break
                except subprocess.TimeoutExpired:
                    continue

        extracted_metrics = metrics_mod.extract_metrics(metrics_path, log_path)
        if cfg.invariants.bounds and status == "ok":
            enforce_req = run.get("kind", "candidate") == "candidate"
            inv_verdict = invariants.evaluate_bounds(
                extracted_metrics,
                cfg.invariants.bounds,
                enforce_required=enforce_req,
            )
    except Exception as e:
        with open(log_path, "ab") as log_f:
            log_f.write(f"\n[ur] Runner error: {e}\n".encode())
        status = "killed" if stop_flag[0] else "failed"
    finally:
        _finalize_artifacts(artifacts_dir)
        finished_at = now()
        wall_s = round(max(0.0, finished_at - started_at), 4)
        with store.run_lock(rid):
            fresh = store.load_run(rid)
            if fresh.get("status") == "killed" or stop_flag[0]:
                fresh["status"] = "killed"
            else:
                fresh["status"] = status
            fresh["exit"] = exit_code
            fresh["wall_s"] = wall_s
            fresh["peak_rss_mb"] = peak_rss_mb
            fresh["metrics"] = extracted_metrics
            fresh["invariants"] = inv_verdict
            fresh["timeout_reason"] = timeout_reason
            fresh["finished_at"] = finished_at
            fresh["child"] = None
            store.save_run(fresh)
        with contextlib.suppress(FileNotFoundError, OSError):
            store.heartbeat_path(rid).unlink()


def run_worker(store_root: Path, rid: str) -> int:
    base_env = _load_handoff_env()
    store = Store(store_root)
    project_path = store.project_path()
    cfg = load_config(project_path, store_root_override=store.root)

    stop_flag = [False]

    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_flag[0] = True

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # Register our runner identity immediately.
    with store.run_lock(rid):
        run = store.load_run(rid)
        if run.get("status") != "queued":
            store.clear_active(rid)
            return 0
        run["runner"] = execute.identity(os.getpid())
        store.save_run(run)

    resource = run["resource"]
    if resource not in cfg.resources:
        with store.run_lock(rid):
            fresh = store.load_run(rid)
            fresh["status"] = "failed"
            fresh["finished_at"] = now()
            store.save_run(fresh)
        return 1

    slot_idx, slot_fd = _acquire_queued_slot(store, rid, resource, cfg.resources[resource], stop_flag)
    if slot_fd is None or slot_idx is None:
        if stop_flag[0]:
            with store.run_lock(rid):
                fresh = store.load_run(rid)
                if fresh.get("status") in pool.ACTIVE_STATUSES:
                    fresh["status"] = "killed"
                    fresh["finished_at"] = now()
                    store.save_run(fresh)
        return 0

    try:
        _execute_in_slot(store, cfg, rid, slot_idx, base_env, stop_flag)
    finally:
        pool.release_slot(slot_fd, store=store, resource=resource)
        # Deleting a large checkout is slow, so let the next run have the slot first.
        tmp_dir = store.run_tmp_dir(rid)
        if tmp_dir.exists():
            force_rmtree(tmp_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m ur._runner <store_root> <run_id>", file=sys.stderr)
        return 2
    return run_worker(Path(args[0]), args[1])


if __name__ == "__main__":
    raise SystemExit(main())
