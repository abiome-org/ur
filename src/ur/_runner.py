"""Detached per-run worker spawned by `ur submit`: `python -m ur._runner <store_root> <rid>`.

Acquires a slot on the target resource via non-blocking kernel `fcntl.flock` with
strict priority + FIFO fairness, materializes the immutable node commit into a
throwaway directory, links shared paths and read-only artifact mounts, executes
the command in its own process group, captures `$UR_METRICS` and `$UR_ARTIFACTS`,
cleans up, and releases the kernel lock.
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

from . import execute, pool
from .config import Config, ResourceConfig, load_config
from .store import Store
from .util import force_rmtree, make_read_only, now, remove_path, wrap_command


def _symlink_entry(dest: Path, target: Path) -> None:
    if dest.is_symlink() or dest.exists():
        remove_path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(target)


def _acquire_queued_slot(
    store: Store,
    rid: str,
    resource: str,
    res_cfg: ResourceConfig,
    stop_flag: list[bool],
) -> tuple[int | None, int | None]:
    """Wait until this run ranks within the free slots, then acquire one with flock."""
    n_slots = res_cfg.count
    while not stop_flag[0]:
        run = store.load_run(rid)
        if run.get("status") != "queued":
            return None, None

        # Collect eligible queued runs for this resource, pruning dead queued runners.
        queued: list[dict[str, Any]] = []
        for other in store.all_runs():
            if other.get("resource") != resource or other.get("status") != "queued":
                continue
            if other["id"] != rid:
                other = pool.reconcile_run(store, other)
                if other.get("status") != "queued":
                    continue
            queued.append(other)

        queued.sort(key=pool.queue_sort_key)
        rank = next((i for i, r in enumerate(queued) if r["id"] == rid), None)
        if rank is None:
            return None, None

        free_slots = pool.probe_free_slots(store, resource, n_slots)
        if rank < len(free_slots):
            # Rotate attempt order by rank so top-K concurrent waiters don't collide on slot 0.
            candidates = free_slots[rank:] + free_slots[:rank]
            for idx in candidates:
                fd = pool.try_acquire_slot(store, resource, idx)
                if fd is None:
                    continue
                # Verify we weren't killed while acquiring the lock.
                with store.run_lock(rid):
                    fresh = store.load_run(rid)
                    if fresh.get("status") != "queued" or stop_flag[0]:
                        pool.release_slot(fd)
                        return None, None
                    fresh["status"] = "running"
                    fresh["slot"] = idx
                    fresh["started_at"] = now()
                    store.save_run(fresh)
                return idx, fd

        # Light jittered poll: ~50-100ms for head of queue, ~120-230ms deeper in queue.
        base_sleep = 0.05 if rank < n_slots else 0.12
        time.sleep(base_sleep + random.uniform(0.0, 0.08 if rank < n_slots else 0.12))

    return None, None


def _parse_trailing_stdout_json(log_path: Path) -> dict[str, Any]:
    """If stdout ends with a JSON object of scalar metrics, capture it automatically."""
    if not log_path.is_file():
        return {}
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 16384))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return {}

    lines = [ln for ln in tail.splitlines() if ln.strip() and not ln.startswith("$ ")]
    if not lines:
        return {}

    def _valid_metrics_dict(obj: Any) -> bool:
        return (
            isinstance(obj, dict)
            and bool(obj)
            and all(isinstance(k, str) and isinstance(v, (int, float, str, bool, type(None))) for k, v in obj.items())
        )

    # 1. Single-line JSON on the final non-empty line.
    last = lines[-1].strip()
    if last.startswith("{") and last.endswith("}"):
        with contextlib.suppress(Exception):
            parsed = json.loads(last)
            if _valid_metrics_dict(parsed):
                return parsed

    # 2. Pretty-printed multi-line JSON object ending on the final non-empty line.
    if last == "}":
        joined = "\n".join(lines)
        idx = joined.rfind("\n{")
        candidate = joined[idx + 1 :] if idx != -1 else (joined if joined.lstrip().startswith("{") else "")
        if candidate:
            with contextlib.suppress(Exception):
                parsed = json.loads(candidate)
                if _valid_metrics_dict(parsed):
                    return parsed

    return {}


def _read_metrics(metrics_path: Path, log_path: Path) -> dict[str, Any]:
    if metrics_path.is_file():
        try:
            raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as e:
            with open(log_path, "ab") as f:
                f.write(f"\n[ur] Warning: could not parse $UR_METRICS JSON: {e}\n".encode())
            return {}
        if not isinstance(raw, dict):
            with open(log_path, "ab") as f:
                f.write(b"\n[ur] Warning: $UR_METRICS must contain a JSON object; ignoring.\n")
            return {}
        return raw
    return _parse_trailing_stdout_json(log_path)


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


def _execute_in_slot(
    store: Store,
    cfg: Config,
    rid: str,
    slot_idx: int,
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

    status = "failed"
    exit_code: int | None = None
    metrics: dict[str, Any] = {}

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

        env = dict(os.environ)
        env.update(res_cfg.slots[slot_idx].get("env", {}))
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
            while True:
                if stop_flag[0]:
                    execute.kill_group(proc.pid, grace=2.0)
                    proc.wait()
                    exit_code = proc.returncode
                    status = "killed"
                    break
                if deadline is not None and now() >= deadline:
                    execute.kill_group(proc.pid, grace=2.0)
                    proc.wait()
                    exit_code = proc.returncode
                    status = "timeout"
                    break
                try:
                    exit_code = proc.wait(timeout=0.05)
                    status = "ok" if exit_code == 0 else "failed"
                    break
                except subprocess.TimeoutExpired:
                    continue

        metrics = _read_metrics(metrics_path, log_path)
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
            fresh["metrics"] = metrics
            fresh["finished_at"] = finished_at
            fresh["child"] = None
            store.save_run(fresh)
        if tmp_dir.exists():
            force_rmtree(tmp_dir)


def run_worker(store_root: Path, rid: str) -> int:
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
        _execute_in_slot(store, cfg, rid, slot_idx, stop_flag)
    finally:
        pool.release_slot(slot_fd)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print("usage: python -m ur._runner <store_root> <run_id>", file=sys.stderr)
        return 2
    return run_worker(Path(args[0]), args[1])


if __name__ == "__main__":
    raise SystemExit(main())
