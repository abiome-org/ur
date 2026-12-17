---
name: ur
description: Use ur to snapshot and branch research checkouts, run cgroup-escaped jobs across fair-share compute pools (CPU/GPU) without slot collisions, track Pareto frontiers and non-blocking invariants, monitor anti-spiral health telemetry, mount read-only artifacts zero-copy, and inspect linked agent transcripts. Use when working in a project with `.ur/config.toml` or when asked to manage experiments, runs, or compute slots with `ur`.
---

# ur

`ur` versions experiment snapshots (`n0, n1, ...`), schedules cgroup-escaped runs (`r1, r2, ...`) across fair-share resource pools, computes Pareto frontiers and invariant verdicts, surfaces anti-spiral telemetry, and links agent transcripts automatically.

## Core Loop

1. **Initialize once** (project root):
   ```sh
   ur init
   ```
   Creates `.ur/config.toml` with detected CPU/GPU slots and snapshots `n0`.

2. **Work directly in the project root / git worktree — or `ur fork` for parallel sibling branches**:
   - `ur submit`, `ur run`, and `ur save` work directly from the project root or any git worktree: dirty edits are auto-snapshotted into an immutable node (`n<k>`) and executed in an isolated checkout. **Never** bypass snapshots with `--node <old> -- bash -c 'cd /project/root; ...'`.
   - Use `ur fork` when testing multiple independent branches simultaneously:
     ```sh
     WS=$(ur fork)              # forks latest supported node (or n0); or `ur fork n3 --name exp-a`
     cd "$WS"
     ```

3. **Queue and monitor runs cleanly** (cgroup-escaped; survives session restarts):
   ```sh
   ur run -r gpu -- python bench.py --width 512
   ur submit -r gpu --group sweep-a --replace --coord scale=s -- python bench.py --scale s
   ur wait --fail-fast --progress          # streams transitions; exits non-zero immediately on failure
   ur jobs --active                        # fast O(active) queue + live elapsed time, RSS, stall flags
   ur output r1 --tail 40                  # or `ur output r1 -f` to stream live logs
   ur kill --queued --stale                # cancel obsolete queued jobs on superseded ancestor nodes
   ```
   - Tag non-candidate runs honestly with `--kind baseline|control|ablation|diagnostic` so `ur frontier` separates real candidates from controls and automatically detects control/scaling inversions.
   - Use `--group <name> --replace` when iterating on one line of work instead of piling up dozens of speculative jobs.
   - Never write `while true; do ur jobs ...` polling loops — use `ur wait --fail-fast --progress` or `ur wait --any`.

4. **Emit structured metrics and heavy outputs**:
   - Write a JSON object (scalar or nested) to `$UR_METRICS`, print `UR_METRIC: {"score": 0.62}` / `UR_METRIC: score=0.62`, or print a trailing JSON object on stdout.
   - Write checkpoints, datasets, or large outputs to `$UR_ARTIFACTS` (sealed read-only after exit; deleted if empty).
   - Mount any run's artifacts zero-copy (excluded from git snapshots):
     ```sh
     ur mount r1 data/derived
     ur submit -r cpu --mount data/derived=r1 -- python analyze.py
     ```

5. **Close the loop: record verdicts, inspect the frontier, avoid spirals**:
   ```sh
   ur save supported "1.8x faster kernel, passes invariants" --tag kind=kernel
   ur save not_supported "regresses OOD at larger scale"
   ur mark n4 supported "confirmed across seeds"
   ur frontier                             # valid Pareto frontier, deltas vs n0, invariant exclusions, inversions
   ur pulse                                # 1:100 health check: plateau, queue bloat, kill churn, stalls
   ur check                                # run configured [invariants].checks on current checkout
   ur apply n3                             # 3-way merge n3's diff & mounts; next save records multi-parent DAG
   ur export n4                            # materialize n4 back into project root
   ur gc --dry-run && ur gc                # reclaim killed/failed/stale artifacts safely
   ```
   Close branches with `supported` or `not_supported` instead of leaving dozens of `open` nodes. If `ur pulse` flags a plateau, invariant violation, or scaling/control inversion, diagnose and change mechanism before queueing more runs.

## Command Reference

```
ur init                                            detect hardware, write .ur/config.toml, snapshot n0
ur fork [<node>] [--name <wid>]                    materialize a node into an isolated workspace
ur ws [list | rm <wid>... | rm --all-clean]        list or remove isolated workspaces
ur save [<status>] [<note>] [-m NOTE] [--tag k=v]  snapshot checkout or update head (open|supported|not_supported)
ur mark <node> <status> [<note>] [--tag k=v ...]   update any node's status, note, or tags
ur diff [<a>] [<b>] [--stat] [-- <paths...>]       git diff between nodes or checkout
ur apply <node>                                    3-way merge node changes & mounts into workspace
ur reset [<node>]                                  restore workspace files & mounts (default: head)
ur mount <run_id> <rel_path>                       symlink runs/<rid>/artifacts read-only into workspace
ur export <node> [<dest>]                          materialize node files & mounts (default: project root)
ur status [--json]                                 context-aware checkout or project status + top alerts
ur log [--status ...] [--frontier] [--branch N]    graph history (aliases: nodes, list; `-n/--limit`)
ur frontier [--metrics k:max,j:min] [--json]       Pareto frontier, baseline deltas, exclusions, inversions
ur pulse [--session SID] [--sessions] [--gc]       1:100 health, progress, queue pressure, and spiral alerts
ur check [<node>] [--json]                         run configured [invariants].checks
ur gc [--dry-run] [--keep-days N] [--prune-open]   lineage-safe artifact & tmp cleanup
ur submit [-r RES] [-p PRI] [--timeout S]          snapshot checkout & queue detached run
          [--stall-timeout S] [--kind KIND] [--group G] [--replace]
          [--allow-duplicate] [--coord k=v] [--mount p=r] [--node N] -- <cmd>
ur run [same flags] -- <cmd>                       submit and wait; exit with command exit code
ur jobs [--active] [-r RES] [--status ST] [--node N] [--group G] [--kind K] [-n N] [--json]
ur wait [<rid>...] [--any] [--fail-fast] [--progress] [--group G] [--timeout S] [--json]
ur kill [<rid>...] [--queued] [--stale] [--all] [-r RES] [--group G] [--node N]  (alias: cancel)
ur output <rid> [-n/--tail N] [-f/--follow]        inspect or stream run log (aliases: logs, tail)
ur trace <node_or_run> [-n/--limit N] [--grep RE]  inspect linked agent transcript (auto-recovers archives)
```

## Python API

```python
import ur

p = ur.open(".")                           # works from project root, git worktree, or workspace
co = p.checkout()                          # live project/worktree checkout (or `p.fork("n0")`)
r = co.submit("python bench.py", resource="gpu", group="sweep", replace=True, coords={"scale": "s"})
(done,) = p.wait([r], fail_fast=True)      # done.status, done.metrics, done.invariants, done.artifacts_dir
n = co.save("confirmed speedup", status="supported")
fr = p.frontier()                          # Pareto frontier + scaling/control inversions
health = p.pulse()                         # 1:100 alerts & pool telemetry
turns = p.trace(n.id, limit=10)            # normalized turns from linked agent transcript
```
