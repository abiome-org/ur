# ur

Git for experiments and shared compute, with automatic agent transcript linking.

Zero third-party runtime dependencies (Python 3.11+ stdlib + `git` only). Works across any computational domain — pretraining, CUDA kernels, computational biology, physics, compilers, or math — with both a crisp CLI and a first-class `import ur` Python API.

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

Running `ur install` interactively lets you choose which agent harnesses to link and which detected GPUs / CPU slots belong in your machine's default compute pool (`~/.config/ur/defaults.toml`, inherited by future `ur init` calls).

Or install the package directly with `uv`:

```sh
uv tool install /path/to/ur
ur install            # interactive TUI to link detected agent harnesses (`--yes` for non-interactive)
```

## Quickstart

```sh
# 1. Initialize once at project root (detects CPU/GPU slots, writes .ur/config.toml, snapshots n0)
ur init

# 2. Fork an isolated workspace
WS=$(ur fork)
cd "$WS"

# 3. Queue or run experiments on named compute pools without slot collisions
ur submit -r gpu -p 10 --coord width=512 -- python run.py --width 512
ur run -r cpu -- python verify.py
ur wait
ur jobs

# 4. Record findings, mount artifacts zero-copy, and merge branches
ur mount r1 data/processed
ur save supported "2.1x throughput improvement" --tag area=kernel
ur apply n3
ur log
ur trace n2 --limit 10
```

## Configuration (`.ur/config.toml`)

`ur init` writes a compact config tailored to your machine:

```toml
[workspace]
exclude = ["__pycache__/", "*.pyc", ".venv/"]
shared = []          # relative project paths symlinked into every workspace & run checkout
max_file_mb = 50
max_total_mb = 500

[resources.cpu]
slots = 16

[resources.gpu]      # integer count (with optional `env = {...}`) or per-slot tables:
slots = [
  { env = { CUDA_VISIBLE_DEVICES = "0" } },
]
```

Optional settings:
- `wrap = ""` on any `[resources.<name>]` wraps commands using `{cmd}` (raw) or `{qcmd}` (shell-quoted).
- `[store]\nroot = "/path/to/store"` or `UR_STORE=/path/to/store` overrides the default external store (`~/.local/share/ur/<project>-<hash>`).

## Two Quiet Primitives

### 1. Branching Research DAG & Zero-Copy Mounts
- Every workspace (`ur fork`) materializes an immutable node from bare `code.git` (`refs/ur/<nid>`) and links `workspace.shared` plus inherited read-only `mounts`.
- `ur save` mints a new node (`open`, `supported`, or `not_supported`) when files, mounts, or merge parents changed, or updates metadata in place when unchanged.
- `ur apply <node>` runs a 3-way `git merge-file` merge from the git merge-base, carries over mounts, and records multi-parent lineage (`parents: [head, <node>]`) on the next save/submit.
- `ur mount <run_id> <rel_path>` symlinks `runs/<run_id>/artifacts` read-only into a workspace (excluded from `code.git`).

### 2. Daemonless `flock` Resource Pool
- `ur submit` writes an atomic `runs/<rid>/run.json`, spawns a detached `python -m ur._runner` process, and returns immediately (`<30ms`).
- Runners coordinate exclusively via Linux kernel `fcntl.flock` locks on `slots/<resource>/<idx>.lock` with strict `(-priority, created_at, id)` ordering. If a process dies via `SIGKILL` or OOM, the kernel immediately releases the slot lock and the next queued runner takes over.
- Scripts can write a JSON object of metrics to `$UR_METRICS` and heavy outputs to `$UR_ARTIFACTS` (automatically sealed read-only upon exit).

## Universal Agent Transcript Linking

Every node and run automatically captures `{harness, session_id, transcript, model}` across:
- Explicit overrides (`UR_HARNESS`, `UR_SESSION_ID`, `UR_TRANSCRIPT`, `UR_MODEL`)
- Prime Agent (`PRIME_AGENT_*` session dirs)
- Antigravity / AGY (`ANTIGRAVITY_CONVERSATION_ID` + `ANTIGRAVITY_APP_DATA_DIR`)
- Claude Code (`CLAUDE_SESSION_ID` or `/proc` ancestor walk -> `~/.claude/sessions/<pid>.json`)
- Codex (`CODEX_THREAD_ID` or ancestor process -> `~/.codex/sessions/**/rollout-*.jsonl`)
- T3 Code (`T3CODE_THREAD_ID` -> `sqlite://.../statev2.sqlite#thread=<id>`)
- OpenCode, Cursor, Terminal, or shell fallback (`ppid-<pid>`)

Use `ur trace <node_or_run> [--limit N] [--grep REGEX] [--json]` to inspect normalized turns leading up to that node or run.

## Python API

```python
import ur

proj = ur.init(".")                        # or ur.open(".") from project or workspace
ws = proj.fork()
run = ws.submit("python exp.py", resource="cpu", priority=5, coords={"seed": 42})
(done,) = proj.wait([run])
ws.mount(done.id, "out")
node = ws.save("baseline confirmed", status="supported")
turns = proj.trace(node.id, grep="baseline", limit=10)
```
