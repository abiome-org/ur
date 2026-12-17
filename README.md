# ur

Git for experiments, cgroup-escaped fair-share compute pools, anti-spiral research telemetry, and universal agent transcript linking.

Zero third-party runtime dependencies (Python 3.11+ stdlib + `git` only). Works across any computational domain — pretraining, CUDA kernels, computational biology, physics, compilers, or math — with both a CLI and an `import ur` Python API.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/abiome-org/ur/main/install.sh | sh
```

Non-interactive (`CI` / scripts), project-local skill (`./.agents/skills/ur`), or from a checkout:

```sh
curl -fsSL https://raw.githubusercontent.com/abiome-org/ur/main/install.sh | sh -s -- --yes
ur install --project
./install.sh
```

Or install directly with `uv`:

```sh
uv tool install /path/to/ur
ur install            # interactive TUI to link agent harnesses and default compute pool
```

## Quickstart

```sh
# 1. Initialize once at project root (detects CPU/GPU slots, writes .ur/config.toml, snapshots n0)
ur init

# 2. Submit directly from project root / git worktree (auto-snapshots edits),
#    or fork isolated sibling workspaces for parallel branches
ur submit -r gpu --group sweep --replace --coord scale=s -- python run.py --scale s
ur wait --fail-fast --progress
ur jobs --active

# Parallel isolated branch:
WS=$(ur fork)
cd "$WS"
ur run -r cpu -- python verify.py

# 3. Record outcomes, inspect the Pareto frontier and health pulse, clean up dead artifacts
ur mount r1 data/processed
ur save supported "2.1x throughput improvement" --tag area=kernel
ur frontier
ur pulse
ur apply n3
ur log
ur trace n2 -n 10
ur gc --dry-run
```

## Configuration (`.ur/config.toml`)

`ur init` writes a minimal config tailored to your machine. Optional `[objective]`, `[invariants]`, and `[telemetry]` sections enable Pareto frontier tracking, non-blocking invariant checks, and anti-spiral diagnostics with zero domain assumptions:

```toml
[workspace]
exclude = ["__pycache__/", "*.pyc", ".venv/"]
shared = ["data", ".venv"]  # symlinked into checkouts; shared .venv is protected with UV_NO_SYNC=1
protect_venv = true
max_file_mb = 50
max_total_mb = 500

[resources.cpu]
slots = 16

[resources.gpu]             # integer count or per-slot tables
slots = [
  { env = { CUDA_VISIBLE_DEVICES = "0" } },
]
max_queued = 32             # hard admission cap (0 = unlimited)
max_queued_per_session = 24
fair_share = true           # round-robin across sessions within each priority tier
# default_timeout = 14400   # optional wall-clock lease timeout (seconds)
# stall_timeout = 1800      # optional silence timeout (seconds)

[objective]                 # optional: drives `ur frontier` and inversion detection
metrics = { score = "max", eval_ms = "min" }
primary = "score"
scale_coord = "scale"
scale_order = ["xs", "s", "m", "l"]

[invariants]                # optional: non-blocking assertions that filter invalid nodes off the frontier
bounds = ["eval_ms <= 500", "require head_params == 0"]
checks = [
  { name = "contract", cmd = "python scripts/check_contract.py", timeout = 15, on_save = false },
]
```

Optional store override:
- `[store]\nroot = "/path/to/store"` or `UR_STORE=/path/to/store` overrides `~/.local/share/ur/<project>-<hash>`.
- Git worktrees automatically resolve to the shared repository store while tracking independent per-worktree checkout heads, preventing GPU slot collisions across parallel worktree agents.

## Architecture

### Unified Checkouts & Content-Addressed DAG
- Project root, git worktrees, and `ur fork` workspaces share a single `Checkout` model backed by bare `code.git` (`refs/ur/<nid>`).
- `ur submit` and `ur run` snapshot dirty edits atomically under a per-checkout lock (deduplicating unchanged trees), execute against the immutable commit in `tmp/<rid>`, protect shared `.venv` symlinks from mutation (`UV_NO_SYNC=1`), and warn if a command attempts to escape back to the mutable project root.
- `ur apply <node>` runs a 3-way `git merge-file` merge, carries over read-only artifact mounts, and records multi-parent lineage on the next save/submit.

### Cgroup-Escaped, O(active), Fair-Share Resource Pool
- `ur submit` validates admission limits (`max_queued`, `max_queued_per_session`), prevents duplicate active runs, optionally supersedes queued runs in the same `--group` or ancestor lineage (`--replace`), and spawns a detached runner via `systemd-run --user --no-block --collect` (escaping agent cgroup scopes so jobs survive harness restarts; falls back to POSIX `start_new_session=True` when systemd user sessions are unavailable).
- Runners coordinate via kernel `fcntl.flock` locks on `slots/<resource>/<idx>.lock` using an O(active) index (`active/<rid>.json`) and deterministic `(-priority, session_active + session_rank, created_at, id)` fair-share ordering.
- While running, each worker emits live heartbeats (`heartbeat.json`: elapsed time, RSS, log activity, last line), extracts nested or `UR_METRIC:` metrics, evaluates `[invariants].bounds`, seals `$UR_ARTIFACTS` read-only, and enforces wall-clock and stall timeouts.

### Pareto Frontier, Anti-Spiral Telemetry, and Safe GC
- `ur frontier` computes the non-dominated Pareto frontier over `[objective].metrics`, excludes nodes failing `[invariants]`, reports baseline deltas and compute since last improvement, and detects control inversions (`control`/`baseline` beating `candidate`) and scale inversions (larger `scale_coord` scoring worse than smaller).
- `ur pulse` surfaces structural failure modes in one 1:100 view: invariant violations, inversions, frontier plateaus, queue bloat, kill churn, consecutive open-node drift, metric-less diagnostic spin, stale-node runs, snapshot escapes, stalled jobs, and reclaimable storage.
- `ur gc` reclaims artifacts from killed, failed, and unreferenced superseded runs while preserving all active, mounted, `supported`, and Pareto-frontier artifacts (and keeping `run.json` + `run.log` intact).

### Archive-Resilient Universal Transcript Linking
- Every node and run captures `{harness, session_id, transcript, model}` (plus outer `t3_thread_id` when nested in T3 Code) across Prime Agent, Antigravity, Claude Code, Codex, T3 Code, OpenCode, Cursor, Terminal, and shell fallback.
- `ur trace` automatically recovers relocated or archived transcripts (such as Codex rollouts moved into `~/.codex/archived_sessions/`).

## Python API

```python
import ur

proj = ur.init(".")                        # or ur.open(".") from root, worktree, or workspace
co = proj.checkout()                       # live checkout (or proj.fork() for an isolated branch)
run = co.submit("python exp.py", resource="cpu", group="exp", replace=True, coords={"seed": 42})
(done,) = proj.wait([run], fail_fast=True)
node = co.save("baseline confirmed", status="supported")
frontier = proj.frontier()
health = proj.pulse()
turns = proj.trace(node.id, grep="baseline", limit=10)
```
