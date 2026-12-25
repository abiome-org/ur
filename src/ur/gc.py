"""Lineage-safe storage garbage collection (`ur gc`).

Reclaims artifacts from killed, failed, and unreferenced superseded runs plus
orphaned `tmp/` checkouts while NEVER touching:
  - Active (`queued`/`running`) runs
  - Artifacts mounted by ANY node, workspace, or active run
  - Artifacts belonging to `supported` or Pareto-frontier nodes
  - Recent `ok` runs within `keep_days`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import frontier as frontier_mod, pool
from .config import Config
from .store import Store
from .util import dir_size, force_rmtree, now


@dataclass
class GcReport:
    dry_run: bool
    pruned_runs: list[str]
    pruned_tmp: list[str]
    protected_runs: int
    reclaimed_bytes: int
    total_artifacts_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "pruned_runs": list(self.pruned_runs),
            "pruned_tmp": list(self.pruned_tmp),
            "protected_runs": self.protected_runs,
            "reclaimed_bytes": self.reclaimed_bytes,
            "total_artifacts_bytes": self.total_artifacts_bytes,
        }


def collect_garbage(
    store: Store,
    cfg: Config,
    *,
    dry_run: bool = True,
    keep_days: float = 7.0,
    prune_killed: bool = True,
    prune_failed: bool = True,
    prune_unmounted_open: bool = False,
) -> GcReport:
    """Preview or execute lineage-safe artifact and tmp cleanup."""
    nodes = store.all_nodes()
    runs = store.run_history(cfg.objective.metrics)
    active_ids = {r["id"] for r in pool.reconcile_active(store)}
    fr = frontier_mod.compute_frontier(nodes, runs, cfg)
    frontier_nodes = {e.node_id for e in fr.frontier}
    supported_nodes = {n["id"] for n in nodes if n.get("status") == "supported"}
    protected_nodes = frontier_nodes | supported_nodes

    # Collect every run ID referenced by any mount anywhere in the store.
    mounted_rids: set[str] = set()
    for n in nodes:
        mounted_rids.update((n.get("mounts") or {}).values())
    for ws in store.all_ws():
        mounted_rids.update((ws.get("mounts") or {}).values())
    for r in runs:
        if r["id"] in active_ids:
            mounted_rids.update((r.get("mounts") or {}).values())

    cutoff_ts = now() - max(0.0, keep_days) * 86400.0

    pruned_runs: list[str] = []
    protected_count = 0
    reclaimed_bytes = 0
    total_art_bytes = 0

    for r in runs:
        rid = r["id"]
        art = store.artifacts_dir(rid)
        if not art.is_dir():
            continue
        size = dir_size(art)
        total_art_bytes += size

        # Absolute protection invariants.
        if rid in active_ids or rid in mounted_rids:
            protected_count += 1
            continue

        status = r.get("status")
        is_protected_node = r.get("node") in protected_nodes
        created_at = float(r.get("finished_at") or r.get("created_at") or 0.0)

        should_prune = False
        if status == "killed" and prune_killed:
            should_prune = True
        elif status in ("failed", "timeout") and prune_failed:
            should_prune = True
        elif not is_protected_node and status == "ok":
            if prune_unmounted_open or created_at < cutoff_ts:
                should_prune = True

        if not should_prune:
            protected_count += 1
            continue

        reclaimed_bytes += size
        pruned_runs.append(rid)
        if not dry_run:
            force_rmtree(art)
            with store.run_lock(rid):
                fresh = store.load_run(rid)
                fresh["artifacts_pruned"] = True
                fresh["artifacts_pruned_at"] = now()
                store.save_run(fresh)

    # Reclaim orphaned tmp/<rid> directories for terminal runs.
    pruned_tmp: list[str] = []
    tmp_root = store.tmp()
    if tmp_root.is_dir():
        for entry in sorted(tmp_root.iterdir()):
            name = entry.name
            if not name.startswith("r") or not name[1:].isdigit():
                continue
            if name in active_ids:
                continue
            size = dir_size(entry)
            reclaimed_bytes += size
            pruned_tmp.append(name)
            if not dry_run:
                force_rmtree(entry)

    return GcReport(
        dry_run=dry_run,
        pruned_runs=pruned_runs,
        pruned_tmp=pruned_tmp,
        protected_runs=protected_count,
        reclaimed_bytes=reclaimed_bytes,
        total_artifacts_bytes=total_art_bytes,
    )
