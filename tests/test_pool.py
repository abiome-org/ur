"""Tests for Primitive 2: Daemonless flock resource pool, concurrency, priority, mounts, SIGKILL."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import pytest

import ur
from ur import pool

from conftest import run_cli, write_custom_config


def _init_pool_project(proj_dir: Path, config_toml: str) -> ur.Project:
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "main.py").write_text("print('hello')\n", encoding="utf-8")
    write_custom_config(proj_dir, config_toml)
    return ur.init(proj_dir)


def test_24_concurrent_jobs_2_slot_pool_strict_exclusivity_and_metrics(
    tmp_path: Path, isolated_store: Path
) -> None:
    proj = _init_pool_project(
        tmp_path / "pool2",
        """
[workspace]
exclude = ["__pycache__/"]
shared = []
max_file_mb = 50
max_total_mb = 500

[resources.gpu]
slots = [
  { env = { SLOT_ID = "0" } },
  { env = { SLOT_ID = "1" } },
]
""".strip()
        + "\n",
    )

    ws = proj.fork()
    records_dir = tmp_path / "slot_records"
    records_dir.mkdir()
    active_dir = tmp_path / "slot_active"
    active_dir.mkdir()

    # Script checks for simultaneous holders on its SLOT_ID, records timing, and emits $UR_METRICS.
    worker_script = ws.path / "work.py"
    worker_script.write_text(
        f"""
import json, os, sys, time
from pathlib import Path

slot_id = os.environ["SLOT_ID"]
run_id = os.environ["UR_RUN"]
idx = int(sys.argv[1])
active_marker = Path({str(active_dir)!r}) / f"slot_{{slot_id}}.active"

# Atomic exclusive create: fails if another live process currently holds the same SLOT_ID!
try:
    fd = os.open(active_marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, run_id.encode())
    os.close(fd)
except FileExistsError:
    raise RuntimeError(f"CONCURRENT COLLISION ON SLOT {{slot_id}}!")

t0 = time.time()
time.sleep(0.12)
t1 = time.time()
active_marker.unlink()

Path({str(records_dir)!r}, f"{{run_id}}.json").write_text(json.dumps({{
    "run": run_id,
    "idx": idx,
    "slot_id": slot_id,
    "start": t0,
    "end": t1,
}}))

Path(os.environ["UR_METRICS"]).write_text(json.dumps({{
    "idx": idx,
    "slot": int(slot_id),
    "score": round(idx * 0.5, 2),
}}))
""".lstrip(),
        encoding="utf-8",
    )
    ws.save("concurrency worker")

    # Submit 24 concurrent jobs against 2 slots.
    n_jobs = 24
    submitted: list[ur.Run] = []
    t_sub_start = time.time()
    for i in range(n_jobs):
        r = ws.submit(
            f"python3 work.py {i}",
            resource="gpu",
            coords={"job": i, "fast": True},
        )
        submitted.append(r)
    sub_elapsed = time.time() - t_sub_start
    # Submissions should be non-blocking (well under total execution time).
    assert sub_elapsed < 5.0

    finished = proj.wait([r.id for r in submitted], timeout=45.0)
    assert len(finished) == n_jobs
    for r in finished:
        assert r.status == "ok", f"{r.id} failed: {r.log_path.read_text() if r.log_path else ''}"
        assert r.slot in (0, 1)
        assert r.coords["fast"] is True
        assert r.metrics["slot"] == r.slot
        assert r.metrics["idx"] == r.coords["job"]

    # Sweep-line max concurrency check over actual execution intervals.
    events: list[tuple[float, int]] = []
    seen_slots: set[str] = set()
    for rec_file in records_dir.glob("*.json"):
        rec = json.loads(rec_file.read_text(encoding="utf-8"))
        seen_slots.add(rec["slot_id"])
        events.append((rec["start"], +1))
        events.append((rec["end"], -1))
    assert len(events) == 2 * n_jobs
    assert seen_slots == {"0", "1"}  # both slots were used

    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    max_conc = 0
    for _, delta in events:
        cur += delta
        max_conc = max(max_conc, cur)
    assert max_conc <= 2
    assert max_conc == 2  # true parallelism across both slots


def test_priority_ordering_jumps_queue(tmp_path: Path, isolated_store: Path) -> None:
    proj = _init_pool_project(
        tmp_path / "prio",
        """
[workspace]
exclude = []
shared = []

[resources.single]
slots = 1
""".strip()
        + "\n",
    )
    ws = proj.fork()
    order_log = tmp_path / "order.txt"

    # Submit a blocker occupying the single slot for ~0.6s.
    blocker = ws.submit(
        f"python3 -c \"import time; time.sleep(0.6); open({str(order_log)!r}, 'a').write('blocker\\n')\"",
        resource="single",
        priority=0,
    )
    # Wait until blocker actually holds slot 0.
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if proj.run_info(blocker.id).status == "running":
            break
        time.sleep(0.03)
    assert proj.run_info(blocker.id).status == "running"

    # Queue low-priority jobs first, then high-priority job.
    low1 = ws.submit(
        f"python3 -c \"open({str(order_log)!r}, 'a').write('low1\\n')\"",
        resource="single",
        priority=0,
    )
    low2 = ws.submit(
        f"python3 -c \"open({str(order_log)!r}, 'a').write('low2\\n')\"",
        resource="single",
        priority=1,
    )
    high = ws.submit(
        f"python3 -c \"open({str(order_log)!r}, 'a').write('high\\n')\"",
        resource="single",
        priority=10,
    )

    done = proj.wait([blocker.id, low1.id, low2.id, high.id], timeout=20.0)
    assert all(r.status == "ok" for r in done)
    order = order_log.read_text(encoding="utf-8").splitlines()
    assert order == ["blocker", "high", "low2", "low1"]


def test_sigkill_crash_recovery_releases_flock_automatically(
    tmp_path: Path, isolated_store: Path
) -> None:
    proj = _init_pool_project(
        tmp_path / "crash",
        """
[workspace]
exclude = []
shared = []

[resources.solo]
slots = 1
""".strip()
        + "\n",
    )
    ws = proj.fork()

    # Start slow job holding slot 0.
    r1 = ws.submit("python3 -c 'import time; time.sleep(60)'", resource="solo")
    deadline = time.time() + 10.0
    r1_live = proj.run_info(r1.id)
    while time.time() < deadline:
        r1_live = proj.run_info(r1.id)
        if r1_live.status == "running" and r1_live.runner and r1_live.runner.get("pid"):
            break
        time.sleep(0.03)
    assert r1_live.status == "running"
    assert r1_live.slot == 0
    assert r1_live.runner is not None
    runner_pid = int(r1_live.runner["pid"])

    # Queue second job behind r1.
    r2 = ws.submit(
        "python3 -c \"import json, os; open(os.environ['UR_METRICS'], 'w').write(json.dumps({'ok': 1}))\"",
        resource="solo",
    )
    time.sleep(0.15)
    assert proj.run_info(r2.id).status == "queued"

    # SIGKILL the first job's runner directly — kernel must drop slot_fd's flock automatically!
    os.kill(runner_pid, signal.SIGKILL)

    # Second job automatically acquires slot 0 and succeeds with zero manual lock cleanup.
    (r2_done,) = proj.wait([r2.id], timeout=10.0)
    assert r2_done.status == "ok"
    assert r2_done.slot == 0
    assert r2_done.metrics == {"ok": 1}

    # Reconciling r1 marks it failed (and kills any orphaned child).
    r1_after = proj.run_info(r1.id)
    assert r1_after.status == "failed"


def test_artifacts_readonly_zero_copy_mount_and_downstream_export(
    tmp_path: Path, isolated_store: Path
) -> None:
    proj = _init_pool_project(
        tmp_path / "art",
        """
[workspace]
exclude = ["__pycache__/"]
shared = []

[resources.cpu]
slots = 2
""".strip()
        + "\n",
    )
    ws1 = proj.fork()

    # Producer writes artifacts and metrics.
    r_prod = ws1.run(
        "python3 -c \""
        "import json, os; from pathlib import Path; "
        "p = Path(os.environ['UR_ARTIFACTS']); "
        "(p / 'dataset.txt').write_text('42,99\\n'); "
        "Path(os.environ['UR_METRICS']).write_text(json.dumps({'rows': 2}))"
        "\"",
        resource="cpu",
    )
    assert r_prod.status == "ok"
    assert r_prod.metrics == {"rows": 2}
    assert r_prod.artifacts_dir is not None and r_prod.artifacts_dir.is_dir()

    # Artifacts directory and its files are read-only!
    with pytest.raises(PermissionError):
        (r_prod.artifacts_dir / "dataset.txt").write_text("tamper", encoding="utf-8")
    with pytest.raises(PermissionError):
        (r_prod.artifacts_dir / "extra.txt").write_text("tamper", encoding="utf-8")

    # Empty-artifact run removes its empty artifacts directory.
    r_empty = ws1.run("python3 -c 'print(123)'", resource="cpu")
    assert r_empty.status == "ok"
    assert r_empty.artifacts_dir is None
    assert not proj.store.artifacts_dir(r_empty.id).exists()

    # Mount producer artifacts into ws1 via CLI.
    run_cli(["mount", r_prod.id, "data/clean"], cwd=ws1.path, check=True)
    assert (ws1.path / "data" / "clean").is_symlink()
    assert (ws1.path / "data" / "clean" / "dataset.txt").read_text(encoding="utf-8") == "42,99\n"

    # Save workspace: mount is recorded on node, NOT copied into code.git!
    n_mounted = ws1.save("mounted dataset", status="supported")
    assert n_mounted.mounts == {"data/clean": r_prod.id}
    git_files = proj.store.files(n_mounted.commit)
    assert not any(f.startswith("data/clean") for f in git_files)

    # Fork from n_mounted inherits the mount automatically.
    ws2 = proj.fork(n_mounted.id)
    assert (ws2.path / "data" / "clean" / "dataset.txt").read_text(encoding="utf-8") == "42,99\n"

    # Downstream run reads from inherited mount AND an explicit `--mount` override!
    res_cli = run_cli(
        [
            "run",
            "-r",
            "cpu",
            "--mount",
            f"extra/copy={r_prod.id}",
            "--",
            "python3",
            "-c",
            "import json, os; "
            "a = open('data/clean/dataset.txt').read().strip(); "
            "b = open('extra/copy/dataset.txt').read().strip(); "
            "assert a == b == '42,99'; "
            "open(os.environ['UR_METRICS'], 'w').write(json.dumps({'matched': 1}))",
        ],
        cwd=ws2.path,
        check=True,
    )
    assert "matched=1" in res_cli.stdout

    # Apply carries over mounts from n_mounted into a clean workspace forked from n0!
    ws3 = proj.fork("n0")
    apply_res = ws3.apply(n_mounted.id)
    assert apply_res.mounts_added == {"data/clean": r_prod.id}
    assert (ws3.path / "data" / "clean" / "dataset.txt").read_text(encoding="utf-8") == "42,99\n"

    # Export copies mounted artifacts as normal writable files!
    out_dir = tmp_path / "exported_mounted"
    proj.export(n_mounted.id, out_dir)
    exp_file = out_dir / "data" / "clean" / "dataset.txt"
    assert exp_file.read_text(encoding="utf-8") == "42,99\n"
    exp_file.write_text("editable\n", encoding="utf-8")


def test_auto_snapshot_isolation_wrap_timeout_kill_wait_any_and_output(
    tmp_path: Path, isolated_store: Path
) -> None:
    proj = _init_pool_project(
        tmp_path / "misc",
        """
[workspace]
exclude = []
shared = []

[resources.cpu]
slots = 2
wrap = "UR_WRAPPED=yes sh -c {qcmd}"
""".strip()
        + "\n",
    )
    ws = proj.fork()
    (ws.path / "val.txt").write_text("v1", encoding="utf-8")

    # Submit with dirty workspace: auto-snapshots into n1, then we immediately mutate ws!
    r1 = ws.submit(
        "python3 -c \"import json, os, time; time.sleep(0.25); "
        "v = open('val.txt').read(); w = os.environ.get('UR_WRAPPED'); "
        "open(os.environ['UR_METRICS'], 'w').write(json.dumps({'val': v, 'wrap': w}))\"",
        resource="cpu",
    )
    assert ws.head == r1.node
    assert r1.node == "n1"
    # Immediately edit workspace while r1 runs.
    (ws.path / "val.txt").write_text("v2_mutated", encoding="utf-8")

    (r1_done,) = proj.wait([r1.id], timeout=10.0)
    assert r1_done.status == "ok"
    assert r1_done.metrics == {"val": "v1", "wrap": "yes"}

    # Timeout enforcement.
    r_to = ws.run("python3 -c 'import time; time.sleep(30)'", resource="cpu", timeout=0.35)
    assert r_to.status == "timeout"

    # `ur run` propagates non-zero exit code and tails stderr.
    fail_proc = run_cli(
        ["run", "-r", "cpu", "--", "python3", "-c", "import sys; print('boom_marker'); sys.exit(7)"],
        cwd=ws.path,
    )
    assert fail_proc.returncode == 7
    assert "boom_marker" in fail_proc.stderr

    # `ur wait --any` returns as soon as fast job finishes, then `ur kill` stops slow job.
    r_slow = ws.submit("python3 -c 'import time; time.sleep(60)'", resource="cpu")
    r_fast = ws.submit("python3 -c 'print(\"fast_done\")'", resource="cpu")
    any_out = run_cli(["wait", r_slow.id, r_fast.id, "--any", "--json"], cwd=ws.path, check=True)
    any_list = json.loads(any_out.stdout)
    assert any(item["id"] == r_fast.id and item["status"] == "ok" for item in any_list)

    # Output inspection.
    out_log = run_cli(["output", r_fast.id, "--tail", "5"], cwd=ws.path, check=True).stdout
    assert "fast_done" in out_log

    # Kill slow job via CLI.
    run_cli(["kill", r_slow.id], cwd=ws.path, check=True)
    assert proj.run_info(r_slow.id).status == "killed"

    # `ur jobs --json` lists runs cleanly.
    jobs_data = json.loads(run_cli(["jobs", "--json"], cwd=ws.path, check=True).stdout)
    assert len(jobs_data) >= 5


def test_dead_queued_runner_marked_failed_and_project_node_submit(
    tmp_path: Path, isolated_store: Path
) -> None:
    proj = _init_pool_project(
        tmp_path / "deadq",
        """
[workspace]
exclude = []
shared = []

[resources.cpu]
slots = 1
env = { OMP_NUM_THREADS = "1" }
""".strip()
        + "\n",
    )

    # Submit directly from project root using `--node n0`.
    res = run_cli(
        [
            "run",
            "--node",
            "n0",
            "--",
            "python3",
            "-c",
            "import json, os; open(os.environ['UR_METRICS'], 'w').write(json.dumps({'omp': os.environ['OMP_NUM_THREADS']}))",
        ],
        cwd=proj.root,
        check=True,
    )
    assert "omp=1" in res.stdout

    # Now hold slot 0 with a blocker, queue a high-priority job r_dead, SIGKILL r_dead WHILE QUEUED,
    # and queue a lower-priority job r_next — r_dead must be reaped as failed so r_next runs cleanly!
    blocker = proj.submit("n0", "python3 -c 'import time; time.sleep(0.7)'", resource="cpu")
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if proj.run_info(blocker.id).status == "running":
            break
        time.sleep(0.03)
    assert proj.run_info(blocker.id).status == "running"

    r_dead = proj.submit("n0", "python3 -c 'print(\"should_not_run\")'", resource="cpu", priority=10)
    # Wait until r_dead's runner records its PID while still queued.
    deadline = time.time() + 10.0
    r_dead_info = proj.run_info(r_dead.id)
    while time.time() < deadline:
        r_dead_info = proj.run_info(r_dead.id)
        if r_dead_info.runner and r_dead_info.runner.get("pid"):
            break
        time.sleep(0.03)
    assert r_dead_info.status == "queued"
    assert r_dead_info.runner is not None

    os.kill(int(r_dead_info.runner["pid"]), signal.SIGKILL)
    r_next = proj.submit("n0", "python3 -c 'print(\"ran_after_dead_queued\")'", resource="cpu", priority=0)

    (next_done,) = proj.wait([r_next.id], timeout=10.0)
    assert next_done.status == "ok"
    assert proj.run_info(r_dead.id).status == "failed"


def test_stdout_json_metrics_fallback_and_default_export_to_project(tmp_path: Path) -> None:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    (proj_dir / "eval.py").write_text(
        "import json\nprint('running eval...')\nprint(json.dumps({'rmse': 0.005, 'ms': 42.1}, indent=2))\n",
        encoding="utf-8",
    )
    (proj_dir / "val.txt").write_text("v0\n", encoding="utf-8")

    env = {"UR_STORE": str(tmp_path / "store")}
    run_cli(["init"], cwd=proj_dir, env=env, check=True)
    ws_path = Path(run_cli(["fork"], cwd=proj_dir, env=env, check=True).stdout.strip())
    (ws_path / "val.txt").write_text("v1\n", encoding="utf-8")

    # Script prints pretty JSON to stdout without touching $UR_METRICS — captured automatically!
    run_cli(["run", "-r", "cpu", "--", "python3", "eval.py"], cwd=ws_path, env=env, check=True)
    log_out = run_cli(["log"], cwd=proj_dir, env=env, check=True).stdout
    assert "rmse=0.005" in log_out and "ms=42.1" in log_out

    # `ur export n1` with no dest defaults directly to project root, preserving `.ur/`!
    run_cli(["export", "n1"], cwd=proj_dir, env=env, check=True)
    assert (proj_dir / "val.txt").read_text(encoding="utf-8") == "v1\n"
    assert (proj_dir / ".ur" / "config.toml").is_file()


