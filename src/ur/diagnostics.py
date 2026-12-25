"""Structural anti-spiral and alignment telemetry (`ur pulse` + ambient warnings).

Analyzes DAG history, active queue, run outcomes, heartbeats, invariant verdicts,
and Pareto frontier progression in <15ms with zero LLM calls and zero bureaucracy.
Clean projects produce zero alerts; spiralling or misaligned sessions receive crisp,
actionable alerts with exact commands.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from . import frontier as frontier_mod, pool
from .config import Config
from .invariants import invariants_ok
from .store import Store
from .util import human_bytes, human_duration, now

_SEV_ORDER = {"high": 0, "medium": 1, "low": 2}


@dataclass
class Alert:
    code: str
    severity: str  # "high" | "medium" | "low"
    summary: str
    action: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "summary": self.summary,
            "action": self.action,
            "detail": dict(self.detail),
        }


@dataclass
class HealthReport:
    project: str
    frontier: frontier_mod.FrontierReport
    alerts: list[Alert]
    resources: dict[str, dict[str, Any]]
    sessions: list[dict[str, Any]]
    node_counts: dict[str, int]
    run_counts: dict[str, int]
    stale_node_count: int
    reclaimable_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "ok": not any(a.severity == "high" for a in self.alerts),
            "alerts": [a.to_dict() for a in self.alerts],
            "frontier": self.frontier.to_dict(),
            "resources": self.resources,
            "sessions": self.sessions,
            "nodes": self.node_counts,
            "runs": self.run_counts,
            "stale_node_count": self.stale_node_count,
            "reclaimable_bytes": self.reclaimable_bytes,
        }


def _session_id(rec: dict[str, Any]) -> str:
    ag = rec.get("agent")
    if isinstance(ag, dict) and ag.get("session_id"):
        return str(ag["session_id"])
    return str(rec.get("session_id") or "_unknown")


def analyze_health(
    store: Store,
    cfg: Config,
    *,
    session_id: str | None = None,
    reclaimable_bytes: int | None = None,
) -> HealthReport:
    """Compute a 1:100 compressed health & anti-spiral report for the project (or one session)."""
    nodes = store.all_nodes()
    runs = store.run_history(cfg.objective.metrics)
    active = pool.reconcile_active(store)
    tcfg = cfg.telemetry
    t_now = now()

    fr = frontier_mod.compute_frontier(nodes, runs, cfg)
    frontier_ids = {e.node_id for e in fr.frontier}
    stale_ids = frontier_mod.find_stale_nodes(nodes, frontier_ids=frontier_ids)

    scoped_runs = [r for r in runs if session_id is None or _session_id(r) == session_id]
    scoped_nodes = [n for n in nodes if session_id is None or _session_id(n) == session_id]
    scoped_active = [r for r in active if session_id is None or _session_id(r) == session_id]

    alerts: list[Alert] = []

    # 1. Invariant violations (excluded from valid frontier).
    if fr.excluded_invalid:
        recent_bad = [e for e in fr.excluded_invalid[-5:]]
        bad_nodes = ", ".join(e["node"] for e in recent_bad)
        first_reason = ""
        if recent_bad[-1].get("failed"):
            f0 = recent_bad[-1]["failed"][0]
            first_reason = f0.get("reason") or f0.get("rule") or ""
        alerts.append(
            Alert(
                code="invariant_violation",
                severity="high",
                summary=(
                    f"{len(fr.excluded_invalid)} node(s) violated [invariants] and were excluded from the valid frontier "
                    f"(latest: {bad_nodes}" + (f": {first_reason}" if first_reason else "") + ")"
                ),
                action="Fix the violated invariant or inspect with `ur frontier` / `ur check`.",
                detail={"nodes": [e["node"] for e in recent_bad]},
            )
        )
    else:
        # Also catch invariant failures on recent runs even if [objective] isn't configured.
        recent_inv_bad = [
            r for r in scoped_runs[-20:] if r.get("status") == "ok" and not invariants_ok(r.get("invariants"))
        ]
        if recent_inv_bad:
            r_last = recent_inv_bad[-1]
            f0 = (r_last.get("invariants") or {}).get("failed", [{}])[0]
            alerts.append(
                Alert(
                    code="invariant_violation",
                    severity="high",
                    summary=(
                        f"{len(recent_inv_bad)} recent run(s) failed [invariants] "
                        f"(latest {r_last['id']} on {r_last['node']}: {f0.get('reason') or f0.get('rule')})"
                    ),
                    action="Inspect failing runs with `ur jobs --limit 10` or `ur check`.",
                    detail={"runs": [r["id"] for r in recent_inv_bad[-5:]]},
                )
            )

    # 2. Scaling & control inversions ("Your XS outscores M" / "scratch beats pretrained").
    for inv in fr.inversions[:3]:
        alerts.append(
            Alert(
                code="control_inversion" if inv.kind == "control" else "scaling_inversion",
                severity="high",
                summary=inv.summary,
                action="Inspect the inverted mechanism before scaling further (`ur frontier`).",
                detail=inv.detail,
            )
        )

    # 3. Stalled running jobs (no log output for >= stall_warn_s).
    stalled: list[dict[str, Any]] = []
    for a in scoped_active:
        if a.get("status") != "running":
            continue
        rid = a["id"]
        hb = store.read_heartbeat(rid)
        last_activity = None
        if hb and hb.get("log_mtime"):
            last_activity = float(hb["log_mtime"])
        elif a.get("started_at"):
            lp = store.run_log(rid)
            if lp.is_file():
                last_activity = max(float(a["started_at"]), lp.stat().st_mtime)
            else:
                last_activity = float(a["started_at"])
        if last_activity is not None:
            idle_s = t_now - last_activity
            if idle_s >= tcfg.stall_warn_s:
                stalled.append({"id": rid, "resource": a.get("resource"), "idle_s": round(idle_s, 1)})
    if stalled:
        desc = ", ".join(f"{s['id']} ({human_duration(s['idle_s'])} silent)" for s in stalled[:4])
        alerts.append(
            Alert(
                code="stalled_runs",
                severity="high",
                summary=f"{len(stalled)} running job(s) appear stalled: {desc}",
                action=f"Check logs (`ur output {stalled[0]['id']} --tail 40`) or kill (`ur kill {stalled[0]['id']}`).",
                detail={"stalled": stalled},
            )
        )

    # 4. Speculative queue bloat & estimated wait backlog.
    res_info: dict[str, dict[str, Any]] = {}
    occ = pool.resource_occupancy(store, cfg)
    for rname, rcfg in cfg.resources.items():
        stats = dict(occ.get(rname, {"total": rcfg.count, "busy": 0, "free": rcfg.count, "queued": 0}))
        recent_ok = [
            float(r["wall_s"])
            for r in runs[-80:]
            if r.get("resource") == rname and r.get("status") == "ok" and r.get("wall_s")
        ]
        med_wall = sorted(recent_ok)[len(recent_ok) // 2] if recent_ok else None
        est_drain_s = (
            (stats["queued"] * med_wall / max(1, rcfg.count))
            if (med_wall is not None and stats["queued"] > 0)
            else None
        )
        stats["median_wall_s"] = round(med_wall, 1) if med_wall is not None else None
        stats["est_drain_s"] = round(est_drain_s, 1) if est_drain_s is not None else None
        stats["max_queued"] = rcfg.effective_max_queued
        res_info[rname] = stats

        warn_q = max(8, rcfg.count * 4)
        if stats["queued"] > warn_q:
            eta = f" (~{human_duration(est_drain_s)} backlog)" if est_drain_s else ""
            alerts.append(
                Alert(
                    code="queue_bloat",
                    severity="high" if stats["queued"] >= max(16, rcfg.count * 8) else "medium",
                    summary=f"Resource {rname!r} has {stats['queued']} queued jobs across {rcfg.count} slot(s){eta}.",
                    action=f"Inspect with `ur jobs --active -r {rname}` and clear obsolete runs with `ur kill --queued --stale -r {rname}`.",
                    detail={"resource": rname, "queued": stats["queued"], "slots": rcfg.count},
                )
            )

    # 5. Frontier plateau (many runs or nodes without improving the Pareto frontier or saving `supported`).
    if fr.runs_since_gain >= tcfg.plateau_runs or fr.nodes_since_gain >= tcfg.plateau_nodes:
        since_parts: list[str] = []
        if fr.nodes_since_gain > 0:
            since_parts.append(f"{fr.nodes_since_gain} nodes")
        if fr.runs_since_gain > 0:
            since_parts.append(f"{fr.runs_since_gain} runs")
        if fr.wall_s_since_gain >= 60:
            since_parts.append(f"{human_duration(fr.wall_s_since_gain)} compute")
        anchor = f" since {fr.last_gain_node}" if fr.last_gain_node else ""
        label = "frontier" if fr.configured else "supported node"
        sev = "high" if (fr.runs_since_gain >= tcfg.plateau_runs * 2 or fr.nodes_since_gain >= tcfg.plateau_nodes * 2) else "medium"
        alerts.append(
            Alert(
                code="frontier_plateau",
                severity=sev,
                summary=f"No {label} progress across {', '.join(since_parts)}{anchor}.",
                action="Step back, inspect `ur frontier` / `ur log --limit 15`, and test a qualitatively different hypothesis rather than micro-tweaking.",
                detail={
                    "nodes_since_gain": fr.nodes_since_gain,
                    "runs_since_gain": fr.runs_since_gain,
                    "wall_s_since_gain": round(fr.wall_s_since_gain, 1),
                    "last_gain_node": fr.last_gain_node,
                },
            )
        )

    # 6. Kill churn (high fraction of recent runs killed, checked across both recent & scarce-resource windows
    # so flooding cheap CPU runs cannot mask heavy GPU kill churn).
    kill_alert_data: tuple[int, int, float, str] | None = None
    scarce_resources = {name for name, rcfg in cfg.resources.items() if rcfg.count <= 4}
    windows: list[tuple[str, list[dict[str, Any]]]] = [
        ("recent", scoped_runs[-50:]),
        ("recent-200", scoped_runs[-200:]),
    ]
    if scarce_resources:
        scarce_runs = [r for r in scoped_runs if r.get("resource") in scarce_resources]
        windows.append(("scarce-resource", scarce_runs[-100:]))
    for label, win in windows:
        if len(win) < 10:
            continue
        k_runs = [r for r in win if r.get("status") == "killed"]
        if len(k_runs) < tcfg.kill_churn_min:
            continue
        ratio = len(k_runs) / len(win)
        if ratio >= tcfg.kill_churn_ratio:
            wasted = sum(float(r.get("wall_s") or 0.0) for r in k_runs if r.get("started_at"))
            kill_alert_data = (len(k_runs), len(win), wasted, label)
            break
    if kill_alert_data is not None:
        k_cnt, w_cnt, wasted, w_label = kill_alert_data
        ratio = k_cnt / w_cnt
        wasted_txt = f" ({human_duration(wasted)} wasted mid-run)" if wasted >= 30 else ""
        alerts.append(
            Alert(
                code="kill_churn",
                severity="high" if (ratio >= 0.50 or wasted >= 3600) else "medium",
                summary=f"High kill churn ({w_label}): {k_cnt}/{w_cnt} ({ratio*100:.0f}%) runs were killed{wasted_txt}.",
                action="Submit fewer speculative jobs at once, verify on small probes first, and use `--replace` when superseding a branch.",
                detail={"killed": k_cnt, "window": w_cnt, "window_kind": w_label, "wasted_wall_s": round(wasted, 1)},
            )
        )

    # 7. Open-node bloat (many consecutive unclosed `open` nodes with no verdict).
    non_root_nodes = [n for n in scoped_nodes if n["id"] != "n0"]
    open_tail = 0
    for n in reversed(non_root_nodes):
        if n.get("status") == "open":
            open_tail += 1
        else:
            break
    if open_tail >= tcfg.open_node_warn:
        alerts.append(
            Alert(
                code="open_node_bloat",
                severity="medium",
                summary=f"{open_tail} consecutive nodes are left `open` without a `supported` or `not_supported` verdict.",
                action="Record verdicts (`ur save supported ...` / `ur mark <node> not_supported ...`) so the DAG separates dead ends from keepers.",
                detail={"consecutive_open": open_tail},
            )
        )

    # 8. Diagnostic / metric-less spin.
    recent_term = [r for r in scoped_runs if r.get("status") in pool.TERMINAL_STATUSES][-30:]
    spin_tail = 0
    for r in reversed(recent_term):
        is_diag = r.get("kind") in ("diagnostic", "ablation")
        no_metrics = not r["has_metrics"]
        if is_diag or no_metrics:
            spin_tail += 1
        else:
            break
    if spin_tail >= tcfg.diagnostic_spin_runs:
        alerts.append(
            Alert(
                code="diagnostic_spin",
                severity="medium",
                summary=f"Last {spin_tail} completed runs emitted no objective metrics or were diagnostic/ablation-only.",
                action="Emit structured metrics via `$UR_METRICS` or `UR_METRIC:` and run a falsifiable candidate experiment against the frontier.",
                detail={"consecutive_non_frontier_runs": spin_tail},
            )
        )

    # 9. Stale-node execution (active or recent runs targeting superseded ancestor nodes).
    stale_active = [r for r in scoped_active if r.get("node") in stale_ids and r.get("kind", "candidate") == "candidate"]
    if stale_active:
        sample = ", ".join(f"{r['id']}({r['node']})" for r in stale_active[:4])
        alerts.append(
            Alert(
                code="stale_node_runs",
                severity="medium",
                summary=f"{len(stale_active)} active candidate run(s) target superseded ancestor nodes: {sample}.",
                action="Cancel obsolete queued runs with `ur kill --queued --stale` or pass `--kind control` if intentional.",
                detail={"runs": [r["id"] for r in stale_active]},
            )
        )

    # 10. Snapshot-escape bypass (`cd /project/root` inside ur submit).
    recent_escaped = [
        r
        for r in scoped_runs[-25:]
        if r.get("escaped_snapshot")
        or pool.detect_snapshot_escape(str(store.load_run(r["id"]).get("cmd") or ""), cfg.project)
    ]
    if recent_escaped:
        alerts.append(
            Alert(
                code="snapshot_escape",
                severity="medium",
                summary=(
                    f"{len(recent_escaped)}/{len(scoped_runs[-25:])} recent run(s) escaped `ur`'s immutable snapshot "
                    f"by targeting mutable project root directly."
                ),
                action="Run `ur submit` directly from the project root or workspace (auto-snapshots your edits); drop `cd <project>` and stale `--node`.",
                detail={"runs": [r["id"] for r in recent_escaped[-5:]]},
            )
        )

    # 11. Reclaimable store bloat.
    if reclaimable_bytes is not None and reclaimable_bytes >= int(tcfg.store_bloat_gb * (1024**3)):
        alerts.append(
            Alert(
                code="store_bloat",
                severity="low",
                summary=f"{human_bytes(reclaimable_bytes)} of dead/unreferenced run artifacts can be reclaimed.",
                action="Preview and reclaim with `ur gc --dry-run` then `ur gc`.",
                detail={"reclaimable_bytes": reclaimable_bytes},
            )
        )

    alerts.sort(key=lambda a: (_SEV_ORDER.get(a.severity, 9), a.code))

    # Session summary (top recent/active sessions so orchestrators see who is doing what).
    sess_stats: dict[str, dict[str, Any]] = {}
    for r in runs:
        sid = _session_id(r)
        ag = r.get("agent") or {}
        st = sess_stats.setdefault(
            sid,
            {
                "session_id": sid,
                "harness": ag.get("harness") or "unknown",
                "model": ag.get("model"),
                "total": 0,
                "active": 0,
                "ok": 0,
                "failed": 0,
                "killed": 0,
                "last_ts": 0.0,
            },
        )
        st["total"] += 1
        status = r.get("status")
        if status in pool.ACTIVE_STATUSES:
            st["active"] += 1
        elif status == "ok":
            st["ok"] += 1
        elif status == "killed":
            st["killed"] += 1
        elif status in ("failed", "timeout"):
            st["failed"] += 1
        st["last_ts"] = max(st["last_ts"], float(r.get("created_at") or 0.0))

    sessions = sorted(sess_stats.values(), key=lambda s: (-s["active"], -s["last_ts"]))[:10]

    node_counts = Counter(n.get("status", "open") for n in nodes)
    run_counts = Counter(r.get("status", "unknown") for r in runs)

    return HealthReport(
        project=str(cfg.project),
        frontier=fr,
        alerts=alerts,
        resources=res_info,
        sessions=sessions,
        node_counts={"total": len(nodes), **{k: node_counts.get(k, 0) for k in ("supported", "not_supported", "open")}},
        run_counts={"total": len(runs), **dict(run_counts)},
        stale_node_count=len(stale_ids),
        reclaimable_bytes=reclaimable_bytes,
    )
