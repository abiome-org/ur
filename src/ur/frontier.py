"""Pareto frontier, lineage ancestry, stale-node detection, and scaling/control inversion checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .invariants import invariants_ok
from .metrics import lookup_metric
from .util import id_sort_key

_CANONICAL_SCALE_ORDER = {
    "xxs": 0,
    "xs": 1,
    "tiny": 1,
    "small": 2,
    "s": 2,
    "medium": 3,
    "med": 3,
    "m": 3,
    "large": 4,
    "l": 4,
    "xl": 5,
    "xxl": 6,
}


@dataclass
class FrontierEntry:
    node_id: str
    node_status: str
    note: str
    metrics: dict[str, float]
    deltas_vs_base: dict[str, float]
    run_ids: list[str]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node_id,
            "status": self.node_status,
            "note": self.note,
            "metrics": dict(self.metrics),
            "deltas_vs_base": dict(self.deltas_vs_base),
            "runs": list(self.run_ids),
            "created_at": self.created_at,
        }


@dataclass
class Inversion:
    kind: str  # "control" | "scale"
    metric: str
    direction: str
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "metric": self.metric,
            "direction": self.direction,
            "summary": self.summary,
            "detail": dict(self.detail),
        }


@dataclass
class FrontierReport:
    configured: bool
    directions: dict[str, str]
    primary: str | None
    baseline_node: str | None
    baseline_metrics: dict[str, float]
    frontier: list[FrontierEntry]
    excluded_invalid: list[dict[str, Any]]
    inversions: list[Inversion]
    last_gain_node: str | None
    last_gain_at: float | None
    nodes_since_gain: int
    runs_since_gain: int
    wall_s_since_gain: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "directions": dict(self.directions),
            "primary": self.primary,
            "baseline_node": self.baseline_node,
            "baseline_metrics": dict(self.baseline_metrics),
            "frontier": [e.to_dict() for e in self.frontier],
            "excluded_invalid": list(self.excluded_invalid),
            "inversions": [inv.to_dict() for inv in self.inversions],
            "last_gain_node": self.last_gain_node,
            "last_gain_at": self.last_gain_at,
            "nodes_since_gain": self.nodes_since_gain,
            "runs_since_gain": self.runs_since_gain,
            "wall_s_since_gain": round(self.wall_s_since_gain, 2),
        }


def parse_metrics_spec(spec: str | None) -> dict[str, str]:
    """Parse CLI `--metrics main:max,eval_ms:min` into `{metric: direction}`."""
    if not spec:
        return {}
    out: dict[str, str] = {}
    for item in spec.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" in tok:
            key, direction = tok.rsplit(":", 1)
            key, direction = key.strip(), direction.strip().lower()
        else:
            key, direction = tok, "max"
        if direction not in ("max", "min"):
            raise ValueError(f"Metric direction for {key!r} must be 'max' or 'min', got {direction!r}.")
        if key:
            out[key] = direction
    return out


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if f == f else None  # drop NaN
    return None


def _is_better(a: float, b: float, direction: str, eps: float = 1e-12) -> bool:
    return (a > b + eps) if direction == "max" else (a < b - eps)


def _is_ge(a: float, b: float, direction: str, eps: float = 1e-12) -> bool:
    return (a >= b - eps) if direction == "max" else (a <= b + eps)


def _dominates(
    a_metrics: dict[str, float],
    b_metrics: dict[str, float],
    directions: dict[str, str],
) -> bool:
    """True iff `a_metrics` covers all objective metrics in `b_metrics`, is >= on each,
    and either strictly beats `b_metrics` on >= 1 metric OR strictly covers more objective metrics.
    """
    if not b_metrics:
        return False
    strictly_better = False
    for k, b_val in b_metrics.items():
        if k not in a_metrics:
            return False
        direction = directions[k]
        a_val = a_metrics[k]
        if not _is_ge(a_val, b_val, direction):
            return False
        if _is_better(a_val, b_val, direction):
            strictly_better = True
    return strictly_better or (len(a_metrics) > len(b_metrics))


def ancestor_map(nodes: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Map each node id to the set of all its strict ancestor node ids."""
    parents_of = {n["id"]: list(n.get("parents") or []) for n in nodes}
    cache: dict[str, set[str]] = {}

    def _anc(nid: str) -> set[str]:
        if nid in cache:
            return cache[nid]
        seen: set[str] = set()
        stack = list(parents_of.get(nid, []))
        while stack:
            p = stack.pop()
            if p not in seen and p in parents_of:
                seen.add(p)
                stack.extend(parents_of.get(p, []))
        cache[nid] = seen
        return seen

    for n in nodes:
        _anc(n["id"])
    return cache


def find_stale_nodes(
    nodes: list[dict[str, Any]],
    *,
    frontier_ids: set[str] | None = None,
) -> set[str]:
    """Identify ancestor nodes superseded by newer `supported` or Pareto-frontier descendants.

    A node is stale if it is a strict ancestor of a newer `supported` or frontier node,
    is NOT itself on the frontier, and is not `n0` (root is kept as baseline reference).
    """
    anc = ancestor_map(nodes)
    protected = set(frontier_ids or set())
    anchors = set(protected) | {n["id"] for n in nodes if n.get("status") == "supported"}
    stale: set[str] = set()
    for anchor_id in anchors:
        for a in anc.get(anchor_id, set()):
            if a != "n0" and a not in protected:
                stale.add(a)
    return stale


def _scale_rank(val: Any, scale_order: list[str]) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower()
    if scale_order:
        low_order = [x.strip().lower() for x in scale_order]
        if s in low_order:
            return float(low_order.index(s))
    if s in _CANONICAL_SCALE_ORDER:
        return float(_CANONICAL_SCALE_ORDER[s])
    try:
        return float(s)
    except ValueError:
        return None


def _is_control_run(run: dict[str, Any]) -> bool:
    if run.get("kind") in ("control", "baseline"):
        return True
    coords = run.get("coords") or {}
    if coords.get("control") is True or coords.get("baseline") is True:
        return True
    role = str(coords.get("role") or coords.get("control") or "").lower()
    return role in ("control", "baseline", "scratch", "random", "null")


def _extract_objective_values(run: dict[str, Any], directions: dict[str, str]) -> dict[str, float]:
    raw = run.get("metrics") or {}
    if not raw:
        return {}
    out: dict[str, float] = {}
    for k in directions:
        found, val = lookup_metric(raw, k)
        if found:
            fv = _as_float(val)
            if fv is not None:
                out[k] = fv
    return out


def _detect_inversions(
    runs: list[dict[str, Any]],
    cfg: Config,
    directions: dict[str, str],
    primary: str | None,
) -> list[Inversion]:
    if not primary or primary not in directions:
        return []
    direction = directions[primary]
    inversions: list[Inversion] = []

    ok_runs = [r for r in runs if r.get("status") == "ok" and invariants_ok(r.get("invariants"))]

    # 1. Control inversions: on the same node, a control/baseline run beats the best candidate run.
    by_node: dict[str, list[dict[str, Any]]] = {}
    for r in ok_runs:
        vals = _extract_objective_values(r, {primary: direction})
        if primary in vals:
            by_node.setdefault(r["node"], []).append(r)

    for nid, nruns in by_node.items():
        cands = [r for r in nruns if not _is_control_run(r) and r.get("kind", "candidate") == "candidate"]
        ctrls = [r for r in nruns if _is_control_run(r)]
        if not cands or not ctrls:
            continue
        best_cand = max(
            cands,
            key=lambda r: _extract_objective_values(r, {primary: direction})[primary]
            * (1.0 if direction == "max" else -1.0),
        )
        best_ctrl = max(
            ctrls,
            key=lambda r: _extract_objective_values(r, {primary: direction})[primary]
            * (1.0 if direction == "max" else -1.0),
        )
        c_val = _extract_objective_values(best_cand, {primary: direction})[primary]
        k_val = _extract_objective_values(best_ctrl, {primary: direction})[primary]
        if _is_better(k_val, c_val, direction, eps=1e-6):
            inversions.append(
                Inversion(
                    kind="control",
                    metric=primary,
                    direction=direction,
                    summary=(
                        f"control {best_ctrl['id']} ({primary}={k_val:.4g}) beats candidate "
                        f"{best_cand['id']} ({primary}={c_val:.4g}) on {nid}"
                    ),
                    detail={
                        "node": nid,
                        "control_run": best_ctrl["id"],
                        "control_value": k_val,
                        "candidate_run": best_cand["id"],
                        "candidate_value": c_val,
                    },
                )
            )

    # 2. Scale monotonicity inversions along configured `[objective].scale_coord`.
    scale_coord = cfg.objective.scale_coord
    if scale_coord:
        groups: dict[tuple[str, tuple[tuple[str, str], ...]], list[tuple[float, Any, float, str]]] = {}
        for r in ok_runs:
            if _is_control_run(r) or r.get("kind", "candidate") != "candidate":
                continue
            coords = r.get("coords") or {}
            if scale_coord not in coords:
                continue
            s_rank = _scale_rank(coords[scale_coord], cfg.objective.scale_order)
            if s_rank is None:
                continue
            vals = _extract_objective_values(r, {primary: direction})
            if primary not in vals:
                continue
            other_coords = tuple(
                sorted((str(k), str(v)) for k, v in coords.items() if k != scale_coord)
            )
            groups.setdefault((r["node"], other_coords), []).append(
                (s_rank, coords[scale_coord], vals[primary], r["id"])
            )

        for (nid, _other), pts in groups.items():
            # Keep best score per scale value.
            best_by_rank: dict[float, tuple[Any, float, str]] = {}
            for rank, raw_s, score, rid in pts:
                prev = best_by_rank.get(rank)
                if prev is None or _is_better(score, prev[1], direction):
                    best_by_rank[rank] = (raw_s, score, rid)
            sorted_ranks = sorted(best_by_rank)
            for i in range(len(sorted_ranks)):
                for j in range(i + 1, len(sorted_ranks)):
                    s_lo, v_lo, r_lo = best_by_rank[sorted_ranks[i]]
                    s_hi, v_hi, r_hi = best_by_rank[sorted_ranks[j]]
                    if _is_better(v_lo, v_hi, direction, eps=1e-6):
                        inversions.append(
                            Inversion(
                                kind="scale",
                                metric=primary,
                                direction=direction,
                                summary=(
                                    f"scale inversion on {nid}: {scale_coord}={s_lo} ({primary}={v_lo:.4g}, {r_lo}) "
                                    f"outscores {scale_coord}={s_hi} ({primary}={v_hi:.4g}, {r_hi})"
                                ),
                                detail={
                                    "node": nid,
                                    "coord": scale_coord,
                                    "smaller": {"scale": s_lo, "value": v_lo, "run": r_lo},
                                    "larger": {"scale": s_hi, "value": v_hi, "run": r_hi},
                                },
                            )
                        )
                        break

    return inversions


def compute_frontier(
    nodes: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    cfg: Config,
    *,
    directions_override: dict[str, str] | None = None,
) -> FrontierReport:
    """Compute the valid Pareto frontier, baseline deltas, plateau stats, and inversions."""
    directions = dict(directions_override) if directions_override else dict(cfg.objective.metrics)
    configured = bool(directions)
    primary = (
        next(iter(directions))
        if directions_override and directions
        else (cfg.objective.primary_metric if configured else None)
    )

    ordered_nodes = sorted(nodes, key=lambda n: id_sort_key(n["id"]))
    node_map = {n["id"]: n for n in ordered_nodes}
    ordered_runs = sorted(runs, key=lambda r: id_sort_key(r["id"]))

    if not configured:
        # Even without [objective], track time/nodes/runs since last `supported` node!
        sup_nodes = [n for n in ordered_nodes if n.get("status") == "supported"]
        last_sup = sup_nodes[-1] if sup_nodes else None
        last_at = float(last_sup["created_at"]) if last_sup else None
        if last_sup:
            last_idx = next((i for i, n in enumerate(ordered_nodes) if n["id"] == last_sup["id"]), 0)
            nodes_since = len(ordered_nodes) - 1 - last_idx
            runs_after = [r for r in ordered_runs if float(r.get("created_at", 0.0)) > (last_at or 0.0)]
        else:
            nodes_since = max(0, len(ordered_nodes) - 1)
            runs_after = ordered_runs
        wall_since = sum(float(r.get("wall_s") or 0.0) for r in runs_after)
        return FrontierReport(
            configured=False,
            directions={},
            primary=None,
            baseline_node="n0" if "n0" in node_map else None,
            baseline_metrics={},
            frontier=[],
            excluded_invalid=[],
            inversions=[],
            last_gain_node=last_sup["id"] if last_sup else None,
            last_gain_at=last_at,
            nodes_since_gain=nodes_since,
            runs_since_gain=len(runs_after),
            wall_s_since_gain=wall_since,
        )

    runs_by_node: dict[str, list[dict[str, Any]]] = {}
    for r in ordered_runs:
        runs_by_node.setdefault(r["node"], []).append(r)

    valid_entries: list[FrontierEntry] = []
    excluded_invalid: list[dict[str, Any]] = []
    baseline_metrics: dict[str, float] = {}

    # Aggregate each node's candidate metrics and check invariants.
    for n in ordered_nodes:
        nid = n["id"]
        nruns = runs_by_node.get(nid, [])
        cand_ok = [
            r
            for r in nruns
            if r.get("status") == "ok" and r.get("kind", "candidate") == "candidate" and not _is_control_run(r)
        ]
        # Allow n0 baseline to pick up `baseline` runs too.
        if nid == "n0" and not cand_ok:
            cand_ok = [r for r in nruns if r.get("status") == "ok"]

        agg_metrics: dict[str, float] = {}
        used_rids: list[str] = []
        inv_failures: list[dict[str, Any]] = []

        if not invariants_ok(n.get("checks")):
            inv_failures.extend(list((n.get("checks") or {}).get("failed") or []))

        # Prefer the run with the strongest primary objective score on overlap while still merging disjoint metrics.
        valid_cand_runs: list[tuple[dict[str, Any], dict[str, float]]] = []
        for r in cand_ok:
            vals = _extract_objective_values(r, directions)
            if not invariants_ok(r.get("invariants")):
                inv_failures.extend(list((r.get("invariants") or {}).get("failed") or []))
                continue
            if vals:
                valid_cand_runs.append((r, vals))

        if primary and valid_cand_runs:
            sign = 1.0 if directions[primary] == "max" else -1.0
            valid_cand_runs.sort(
                key=lambda pair: (
                    0 if primary not in pair[1] else 1,
                    sign * pair[1].get(primary, 0.0),
                    id_sort_key(pair[0]["id"]),
                )
            )
        for r, vals in valid_cand_runs:
            agg_metrics.update(vals)
            used_rids.append(r["id"])

        if nid == "n0" and agg_metrics:
            baseline_metrics = dict(agg_metrics)

        if inv_failures:
            excluded_invalid.append({
                "node": nid,
                "status": n.get("status", "open"),
                "failed": inv_failures,
            })
            continue

        if n.get("status") == "not_supported":
            continue
        if not agg_metrics:
            continue

        valid_entries.append(
            FrontierEntry(
                node_id=nid,
                node_status=str(n.get("status", "open")),
                note=str(n.get("note", "")),
                metrics=agg_metrics,
                deltas_vs_base={},
                run_ids=used_rids,
                created_at=float(n.get("created_at", 0.0)),
            )
        )

    # Compute baseline deltas against n0 (or earliest valid entry if n0 has no metrics).
    if not baseline_metrics and valid_entries:
        baseline_metrics = dict(valid_entries[0].metrics)
    for entry in valid_entries:
        for k, v in entry.metrics.items():
            if k in baseline_metrics:
                entry.deltas_vs_base[k] = round(v - baseline_metrics[k], 6)

    # If primary metric is configured and at least one valid entry has it, drop partial entries missing primary.
    if primary and any(primary in e.metrics for e in valid_entries):
        valid_entries = [e for e in valid_entries if primary in e.metrics]

    # Track chronological frontier improvements to measure plateau duration accurately.
    running_frontier: list[FrontierEntry] = []
    last_gain_entry: FrontierEntry | None = None
    for entry in valid_entries:
        if any(_dominates(prev.metrics, entry.metrics, directions) for prev in running_frontier):
            continue
        # Collapse exact metric ties: prefer `supported` over `open`, else keep latest representative.
        tie_idx = next((i for i, prev in enumerate(running_frontier) if prev.metrics == entry.metrics), None)
        if tie_idx is not None:
            prev = running_frontier[tie_idx]
            if prev.node_status != "supported" and entry.node_status == "supported":
                running_frontier[tie_idx] = entry
            continue
        last_gain_entry = entry
        running_frontier = [
            prev for prev in running_frontier if not _dominates(entry.metrics, prev.metrics, directions)
        ]
        running_frontier.append(entry)

    # Sort final frontier nicely by primary metric (best first).
    if primary:
        sign = -1.0 if directions[primary] == "max" else 1.0
        running_frontier.sort(
            key=lambda e: (
                0 if primary in e.metrics else 1,
                sign * e.metrics.get(primary, 0.0),
                id_sort_key(e.node_id),
            )
        )

    last_gain_node = last_gain_entry.node_id if last_gain_entry else None
    last_gain_at: float | None = None
    if last_gain_entry is not None:
        # Timestamp of the run that achieved the last gain (more accurate than node creation time).
        gain_runs = [r for r in runs_by_node.get(last_gain_entry.node_id, []) if r["id"] in last_gain_entry.run_ids]
        last_gain_at = max(
            [float(r.get("finished_at") or r.get("created_at") or 0.0) for r in gain_runs]
            + [last_gain_entry.created_at]
        )
        gain_idx = next((i for i, n in enumerate(ordered_nodes) if n["id"] == last_gain_entry.node_id), 0)
        nodes_since = len(ordered_nodes) - 1 - gain_idx
        runs_after = [
            r
            for r in ordered_runs
            if float(r.get("created_at", 0.0)) > last_gain_at
            and r.get("status") not in ("queued", "running")
        ]
    else:
        nodes_since = max(0, len(ordered_nodes) - 1)
        runs_after = [r for r in ordered_runs if r.get("status") not in ("queued", "running")]

    wall_since = sum(float(r.get("wall_s") or 0.0) for r in runs_after)
    inversions = _detect_inversions(ordered_runs, cfg, directions, primary)

    return FrontierReport(
        configured=True,
        directions=directions,
        primary=primary,
        baseline_node="n0" if "n0" in node_map else None,
        baseline_metrics=baseline_metrics,
        frontier=running_frontier,
        excluded_invalid=excluded_invalid,
        inversions=inversions,
        last_gain_node=last_gain_node,
        last_gain_at=last_gain_at,
        nodes_since_gain=nodes_since,
        runs_since_gain=len(runs_after),
        wall_s_since_gain=wall_since,
    )
