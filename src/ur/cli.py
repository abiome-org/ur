"""The `ur` CLI."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__, api, execute, pool
from .api import NODE_STATUSES, Checkout, Project, Run
from .frontier import parse_metrics_spec
from .install import install_cmd
from .invariants import invariants_ok
from .metrics import flatten_metrics
from .store import NODE_ID, RUN_ID
from .util import UrError, fmt_num, human_bytes, human_duration, now, parse_kv


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

_STATUS_BADGE = {
    "supported": "[+]",
    "not_supported": "[-]",
    "open": "[o]",
}

_SEV_TAG = {
    "high": "!",
    "medium": "~",
    "low": ".",
}


def _fmt_kv(d: dict[str, Any], *, max_items: int = 5) -> str:
    if not d:
        return ""
    flat = flatten_metrics(d)
    if not flat:
        return ""
    items = list(flat.items())[:max_items]
    s = " ".join(f"{k}={fmt_num(v)}" for k, v in items)
    if len(flat) > max_items:
        s += f" (+{len(flat) - max_items})"
    return s


def _fmt_diff_stat(stat: dict[str, int] | None) -> str:
    if not stat or not stat.get("files"):
        return ""
    return f"+{stat.get('insertions', 0)}/-{stat.get('deletions', 0)}"


def _fmt_run_line(
    r: Run,
    *,
    store: Any | None = None,
    queue_rank: int | None = None,
    stall_warn_s: float = 900.0,
) -> str:
    slot_txt = f"{r.resource}:{r.slot}" if r.slot is not None else r.resource
    if r.status == "queued" and queue_rank is not None:
        slot_txt = f"{r.resource}#{queue_rank + 1}"
    prio = f"p={r.priority}" if r.priority else ""
    kind_tag = f"[{r.kind}]" if r.kind and r.kind != "candidate" else ""
    grp_tag = f"g={r.group}" if r.group else ""
    inv_tag = "[!INV]" if (r.invariants and not invariants_ok(r.invariants)) else ""

    if r.wall_s is not None:
        wall = human_duration(r.wall_s)
    elif r.status == "running" and r.started_at is not None:
        wall = human_duration(max(0.0, now() - r.started_at))
    else:
        wall = "-"

    stall_tag = ""
    rss_txt = ""
    if r.status == "running" and store is not None:
        hb = store.read_heartbeat(r.id)
        if hb:
            if hb.get("rss_mb") is not None:
                rss_txt = f"{hb['rss_mb']:.0f}MB"
            if hb.get("log_mtime"):
                idle = now() - float(hb["log_mtime"])
                if idle >= stall_warn_s:
                    stall_tag = f"[stalled {human_duration(idle)}]"
    elif r.peak_rss_mb is not None and r.status in pool.TERMINAL_STATUSES:
        rss_txt = f"{r.peak_rss_mb:.0f}MB"

    metrics = _fmt_kv(r.metrics, max_items=4)
    coords = _fmt_kv(r.coords, max_items=3)
    cmd_short = r.cmd if len(r.cmd) <= 48 else r.cmd[:45] + "..."
    parts = [f"{r.id:<4}", f"{r.node:<4}", f"{r.status:<8}", f"{slot_txt:<9}"]
    if prio:
        parts.append(prio)
    if kind_tag:
        parts.append(kind_tag)
    if grp_tag:
        parts.append(grp_tag)
    if inv_tag:
        parts.append(inv_tag)
    if stall_tag:
        parts.append(stall_tag)
    parts.append(f"{wall:<7}")
    if rss_txt:
        parts.append(rss_txt)
    if coords:
        parts.append(f"({coords})")
    if metrics:
        parts.append(metrics)
    parts.append(f"| {cmd_short}")
    return " ".join(p for p in parts if p)


def _join_cmd(tokens: list[str]) -> str:
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    if not tokens:
        raise UrError("Missing command. Pass `-- <cmd>`.")
    if len(tokens) == 1:
        return tokens[0]
    return shlex.join(tokens)


def _resolve_node_ref(proj: Project, co: Checkout | None, ref: str) -> str:
    if co is not None and ref in ("head", "base"):
        return co.resolve_ref(ref)
    proj.store.load_node(ref)
    return ref


def _print_warnings(warnings: list[str]) -> None:
    for w in warnings:
        print(f"ur: warning: {w}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_init(args: argparse.Namespace) -> int:
    proj = api.init(Path.cwd())
    res_summary = ", ".join(f"{name}={rcfg.count}" for name, rcfg in proj.cfg.resources.items())
    print(f"Initialized ur at {proj.root / '.ur' / 'config.toml'}")
    print(f"  store:     {proj.store.root}")
    print(f"  resources: {res_summary}")
    print("  root node: n0")
    return 0


def cmd_fork(args: argparse.Namespace) -> int:
    ws_cur = api.current_workspace(Path.cwd())
    proj = ws_cur.project if ws_cur is not None else api.open_project(Path.cwd())
    ref = args.node
    if ref is None and ws_cur is not None:
        ref = ws_cur.head
    elif ref is not None and ws_cur is not None and ref in ("head", "base"):
        ref = ws_cur.resolve_ref(ref)
    elif ref is not None and ref in ("head", "base"):
        ref = proj.checkout(Path.cwd()).resolve_ref(ref)
    ws = proj.fork(ref=ref, name=args.name)
    print(ws.path)
    return 0


def cmd_save(args: argparse.Namespace) -> int:
    co = api.current_checkout(Path.cwd())
    pos = list(args.pos)
    status: str | None = None
    note = args.message or ""
    if len(pos) == 1:
        if pos[0] in NODE_STATUSES:
            status = pos[0]
        else:
            if note:
                raise UrError("Pass note either positionally or via `-m`, not both.")
            note = pos[0]
    elif len(pos) == 2:
        if pos[0] not in NODE_STATUSES:
            raise UrError(
                f"First argument {pos[0]!r} must be a status ({', '.join(NODE_STATUSES)}) when passing both status and note."
            )
        if note:
            raise UrError("Pass note either positionally or via `-m`, not both.")
        status, note = pos[0], pos[1]
    elif len(pos) > 2:
        raise UrError("Usage: ur save [<status>] [<note>] [-m <note>] [--tag k=v ...]")

    tags = parse_kv(args.tag, cast=True, flag="--tag")
    node = co.save(note=note, status=status, tags=tags or None)
    parents = ",".join(node.parents) if node.parents else "root"
    stat = _fmt_diff_stat(node.diff_stat)
    extra = f" {stat}" if stat else ""
    chk_tag = " [!CHECK]" if (node.checks and not invariants_ok(node.checks)) else ""
    note_part = f"  {node.note}" if node.note else ""
    print(f"{node.id} {_STATUS_BADGE.get(node.status, '[o]')} {node.status}{chk_tag} (<- {parents}{extra}){note_part}")
    if node.checks and not invariants_ok(node.checks):
        for f in node.checks.get("failed") or []:
            print(f"ur: invariant check failed [{f.get('rule')}]: {f.get('reason')}", file=sys.stderr)
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    co = api.current_checkout(Path.cwd())
    proj = co.project
    nid = _resolve_node_ref(proj, co, args.node)
    tags = parse_kv(args.tag, cast=True, flag="--tag")
    note = args.note if args.note is not None else args.message
    node = proj.mark(nid, args.status, note=note, tags=tags or None)
    note_part = f"  {node.note}" if node.note else ""
    print(f"{node.id} {_STATUS_BADGE.get(node.status, '[o]')} {node.status}{note_part}")
    return 0


def cmd_diff(args: argparse.Namespace, extra_paths: list[str] | None = None) -> int:
    ws = api.current_workspace(Path.cwd())
    paths = extra_paths or None
    if ws is not None:
        out = ws.diff(args.a, args.b, stat=args.stat, paths=paths)
    else:
        proj = api.open_project(Path.cwd())
        if args.a is None:
            out = proj.checkout(Path.cwd()).diff(None, None, stat=args.stat, paths=paths)
        else:
            out = proj.diff(args.a, args.b, stat=args.stat, paths=paths)
    print(out, end="")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is None:
        raise UrError("`ur apply` must be run inside a workspace (`ur fork` creates one).")
    res = ws.apply(args.node)
    if not res.applied and not res.conflicts and not res.mounts_added:
        print(f"{res.node} has no new changes to apply.")
        return 0
    parts: list[str] = []
    if res.applied:
        parts.append(f"{len(res.applied)} file{'s' if len(res.applied) != 1 else ''} merged cleanly")
    if res.mounts_added:
        parts.append(f"{len(res.mounts_added)} mount{'s' if len(res.mounts_added) != 1 else ''} linked")
    if res.conflicts:
        parts.append(f"{len(res.conflicts)} conflict{'s' if len(res.conflicts) != 1 else ''}")
    print(f"Applied {res.node}: {', '.join(parts)}" + (":" if res.conflicts else "."))
    for c in res.conflicts:
        print(f"  CONFLICT {c}")
    if res.conflicts:
        print("Resolve conflict markers (<<<<<<< ours ... >>>>>>> " + res.node + "), then run `ur save` or `ur submit`.")
    else:
        print("Next `ur save` or `ur submit` will record multi-parent lineage.")
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is None:
        raise UrError("`ur reset` must be run inside a workspace.")
    node = ws.reset(args.node)
    print(f"Reset {ws.id} to {node.id}.")
    return 0


def cmd_mount(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is None:
        raise UrError("`ur mount` must be run inside a workspace.")
    dst = ws.mount(args.run_id, args.rel_path)
    print(f"Mounted {args.run_id} artifacts at {args.rel_path} ({dst})")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    co = api.current_checkout(Path.cwd())
    proj = co.project
    nid = _resolve_node_ref(proj, co, args.node)
    dest = Path(args.dest) if args.dest else proj.root
    out = proj.export(nid, dest)
    print(f"Exported {nid} to {out}")
    return 0


def cmd_ws(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    action = args.ws_action or "list"
    if action == "list":
        wss = proj.workspaces()
        if args.json:
            print(json.dumps([w.status() for w in wss], indent=2))
            return 0
        if not wss:
            print("No workspaces (`ur fork` creates one).")
            return 0
        for w in wss:
            dirty = len(w.dirty_files())
            dirty_txt = f"dirty={dirty}" if dirty else "clean"
            print(f"{w.id:<22} head={w.head:<5} base={w.base:<5} {dirty_txt:<9} {w.path}")
        return 0
    if action == "rm":
        if args.all_clean:
            removed = 0
            for w in proj.workspaces():
                if not w.dirty_files() and not [r for r in proj.active_runs() if r.workspace == w.id]:
                    proj.remove_workspace(w.id)
                    print(f"Removed workspace {w.id}")
                    removed += 1
            if not removed:
                print("No clean idle workspaces to remove.")
            return 0
        if not args.wids:
            raise UrError("Specify workspace id(s) to remove or `--all-clean`.")
        for wid in args.wids:
            proj.remove_workspace(wid, force=args.force)
            print(f"Removed workspace {wid}")
        return 0
    raise UrError(f"Unknown ws action: {action}")


def cmd_status(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is not None:
        info = ws.status()
        if args.json:
            print(json.dumps(info, indent=2))
            return 0
        print(f"Workspace {info['workspace']} ({info['path']})")
        note = f"  {info['head_note']}" if info["head_note"] else ""
        print(f"  head:    {info['head']} [{info['head_status']}]{note}")
        if info["dirty_files"]:
            shown = ", ".join(info["dirty_files"][:8])
            more = f" (+{len(info['dirty_files']) - 8} more)" if len(info["dirty_files"]) > 8 else ""
            print(f"  dirty:   {shown}{more}")
        else:
            print("  dirty:   clean")
        if info["mounts"]:
            m_txt = ", ".join(f"{k}={v}" for k, v in sorted(info["mounts"].items()))
            print(f"  mounts:  {m_txt}")
        if info["pending_parents"]:
            print(f"  merging: {', '.join(info['pending_parents'])}")
        if info["active_runs"]:
            print(f"  active:  {len(info['active_runs'])} run(s)")
            for r in info["active_runs"]:
                print(
                    f"    {_fmt_run_line(Run.from_dict(r), store=ws.project.store, stall_warn_s=ws.project.cfg.telemetry.stall_warn_s)}"
                )
        elif info["recent_runs"]:
            print("  recent:")
            for r in info["recent_runs"][-3:]:
                print(f"    {_fmt_run_line(Run.from_dict(r))}")
        return 0

    proj = api.open_project(Path.cwd())
    info = proj.status()
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    nc = info["nodes"]
    print(f"Project {info['project']}")
    print(
        f"  nodes:      {nc['total']} total "
        f"({nc['supported']} supported, {nc['not_supported']} not_supported, {nc['open']} open)"
    )
    res_parts = [
        f"{name} {r['busy']}/{r['total']} busy" + (f" ({r['queued']} queued)" if r["queued"] else "")
        for name, r in info["resources"].items()
    ]
    print(f"  resources:  {', '.join(res_parts)}")
    fr = info.get("frontier") or {}
    if fr.get("configured") and fr.get("frontier"):
        top = fr["frontier"][0]
        m_txt = _fmt_kv(top.get("metrics") or {}, max_items=4)
        print(f"  frontier:   {len(fr['frontier'])} Pareto node(s); top {top['node']} [{m_txt}]")
    if info["workspaces"]:
        print(f"  workspaces: {len(info['workspaces'])}")
        for w in info["workspaces"][-6:]:
            print(f"    {w['id']:<18} head={w['head']:<5} {w['path']}")
    else:
        print("  workspaces: none (run `ur submit` directly here or `ur fork` for parallel branches)")
    if info["active_runs"]:
        print(f"  active:     {len(info['active_runs'])} run(s)")
        for r in info["active_runs"][:8]:
            print(
                f"    {_fmt_run_line(Run.from_dict(r), store=proj.store, stall_warn_s=proj.cfg.telemetry.stall_warn_s)}"
            )
    alerts = info.get("alerts") or []
    if alerts:
        print(f"  alerts:     {len(alerts)} (run `ur pulse` for details)")
        for a in alerts[:3]:
            tag = _SEV_TAG.get(a["severity"], "!")
            print(f"    [{tag}] {a['code']}: {a['summary']}")
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    nodes = proj.nodes(status=args.status)

    if args.branch:
        co = api.current_checkout(Path.cwd())
        tip = _resolve_node_ref(proj, co, args.branch)
        all_raw = proj.store.all_nodes()
        from .frontier import ancestor_map

        keep_ids = ancestor_map(all_raw).get(tip, set()) | {tip}
        nodes = [n for n in nodes if n.id in keep_ids]

    if args.frontier:
        fr = proj.frontier()
        f_ids = {e.node_id for e in fr.frontier}
        nodes = [n for n in nodes if n.id in f_ids]

    if args.limit is not None and args.limit > 0:
        nodes = nodes[-args.limit :]
    runs_by_node: dict[str, list[dict[str, Any]]] = {}
    for r in pool.reconcile_history(proj.store):
        runs_by_node.setdefault(r["node"], []).append(r)

    if args.json:
        payload = []
        for n in nodes:
            d = n.to_dict()
            nruns = runs_by_node.get(n.id, [])
            if nruns:
                latest = Run.from_dict(proj.store.load_run(nruns[-1]["id"]))
                d["latest_run"] = {
                    "id": latest.id,
                    "status": latest.status,
                    "metrics": latest.metrics,
                    "wall_s": latest.wall_s,
                    "invariants": latest.invariants,
                }
            payload.append(d)
        print(json.dumps(payload, indent=2))
        return 0

    for n in nodes:
        badge = _STATUS_BADGE.get(n.status, "[o]")
        parents = ",".join(n.parents) if n.parents else "root"
        nruns = runs_by_node.get(n.id, [])
        metrics_txt = ""
        inv_bad = bool(n.checks and not invariants_ok(n.checks))
        if nruns:
            ok_runs = [r for r in nruns if r["status"] == "ok" and r.get("has_metrics", r.get("metrics"))]
            chosen = Run.from_dict(proj.store.load_run((ok_runs or nruns)[-1]["id"]))
            if chosen.invariants and not invariants_ok(chosen.invariants):
                inv_bad = True
            if chosen.metrics:
                metrics_txt = _fmt_kv(chosen.metrics, max_items=6)
            else:
                metrics_txt = f"{chosen.id}:{chosen.status}"
        stat = _fmt_diff_stat(n.diff_stat)
        harness = str(n.agent.get("harness") or "")
        parts = [f"{n.id:<4}", f"{badge}", f"<-{parents:<9}"]
        if inv_bad:
            parts.append("[!INV]")
        if stat:
            parts.append(f"{stat:<9}")
        if metrics_txt:
            parts.append(f"[{metrics_txt}]")
        if harness:
            parts.append(f"({harness})")
        if n.note:
            parts.append(n.note)
        print(" ".join(parts))
    return 0


def cmd_frontier(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    try:
        override = parse_metrics_spec(args.metrics) if args.metrics else None
    except ValueError as e:
        raise UrError(str(e)) from None
    fr = proj.frontier(metrics_override=override)
    if args.json:
        print(json.dumps(fr.to_dict(), indent=2))
        return 0
    if not fr.configured:
        print("No [objective].metrics configured in .ur/config.toml.")
        print("Pass `--metrics key1:max,key2:min` or add `[objective]` to .ur/config.toml.")
        if fr.last_gain_node:
            print(
                f"Latest supported node: {fr.last_gain_node} "
                f"({fr.nodes_since_gain} nodes / {fr.runs_since_gain} runs since)."
            )
        return 0

    dir_txt = ", ".join(f"{k}({d})" for k, d in fr.directions.items())
    print(f"Frontier · {dir_txt}")
    if fr.baseline_metrics:
        print(f"  baseline ({fr.baseline_node or 'n0'}): {_fmt_kv(fr.baseline_metrics, max_items=6)}")
    if not fr.frontier:
        print("  (no valid candidate nodes with objective metrics yet)")
    else:
        for e in fr.frontier:
            badge = _STATUS_BADGE.get(e.node_status, "[o]")
            m_parts: list[str] = []
            for k, v in e.metrics.items():
                delta = e.deltas_vs_base.get(k)
                d_txt = f" ({delta:+.4g})" if delta is not None and abs(delta) > 1e-12 else ""
                m_parts.append(f"{k}={fmt_num(v)}{d_txt}")
            note = f"  {e.note}" if e.note else ""
            print(f"  {e.node_id:<4} {badge}  {' '.join(m_parts)}  [{','.join(e.run_ids[-2:])}]{note}")

    if fr.last_gain_node:
        since_wall = human_duration(fr.wall_s_since_gain) if fr.wall_s_since_gain > 0 else "0s"
        print(
            f"  progress: last gain at {fr.last_gain_node} "
            f"({fr.nodes_since_gain} nodes, {fr.runs_since_gain} runs, {since_wall} compute since)"
        )
    if fr.excluded_invalid:
        print(f"  excluded ({len(fr.excluded_invalid)} invariant violation(s)):")
        for ex in fr.excluded_invalid[-5:]:
            reasons = "; ".join(str(f.get("reason") or f.get("rule")) for f in ex.get("failed") or [])
            print(f"    [!INV] {ex['node']}  {reasons}")
    if fr.inversions:
        print(f"  inversions ({len(fr.inversions)}):")
        for inv in fr.inversions:
            print(f"    [!] {inv.summary}")
    return 0


def cmd_pulse(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    rep = proj.pulse(session_id=args.session, include_gc=args.gc)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    nc = rep.node_counts
    rc = rep.run_counts
    print(f"Pulse · {rep.project}")
    print(
        f"  graph:     {nc['total']} nodes "
        f"({nc['supported']} supported, {nc['not_supported']} not_supported, {nc['open']} open; {rep.stale_node_count} stale)"
    )
    print(
        f"  runs:      {rc['total']} total "
        f"(ok={rc.get('ok', 0)} running={rc.get('running', 0)} queued={rc.get('queued', 0)} "
        f"failed={rc.get('failed', 0)} killed={rc.get('killed', 0)} timeout={rc.get('timeout', 0)})"
    )
    res_parts: list[str] = []
    for name, r in rep.resources.items():
        part = f"{name} {r['busy']}/{r['total']} busy"
        if r["queued"]:
            eta = f", ~{human_duration(r['est_drain_s'])}" if r.get("est_drain_s") else ""
            part += f" ({r['queued']}/{r['max_queued']} queued{eta})"
        res_parts.append(part)
    print(f"  pool:      {', '.join(res_parts)}")

    fr = rep.frontier
    if fr.configured and fr.frontier:
        top = fr.frontier[0]
        print(
            f"  frontier:  {len(fr.frontier)} Pareto node(s); top {top.node_id} [{_fmt_kv(top.metrics, max_items=5)}] "
            f"(+{fr.nodes_since_gain} nodes / +{fr.runs_since_gain} runs since last gain)"
        )
    elif fr.last_gain_node:
        print(
            f"  frontier:  latest supported {fr.last_gain_node} "
            f"(+{fr.nodes_since_gain} nodes / +{fr.runs_since_gain} runs since)"
        )

    if rep.reclaimable_bytes is not None:
        print(f"  storage:   {human_bytes(rep.reclaimable_bytes)} reclaimable via `ur gc`")

    if rep.alerts:
        print(f"  alerts ({len(rep.alerts)}):")
        for a in rep.alerts:
            tag = _SEV_TAG.get(a.severity, "!")
            print(f"    [{tag} {a.severity:<6}] {a.code}: {a.summary}")
            print(f"               -> {a.action}")
    else:
        print("  alerts:    none (healthy)")

    if rep.sessions and args.sessions:
        print("  sessions:")
        for s in rep.sessions[:6]:
            sid_short = s["session_id"][:16]
            mod = f" ({s['model']})" if s.get("model") else ""
            print(
                f"    {s['harness']:<11} {sid_short:<16} active={s['active']:<3} "
                f"ok={s['ok']:<4} failed={s['failed']:<3} killed={s['killed']:<4}{mod}"
            )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    co = api.current_checkout(Path.cwd())
    proj = co.project
    if not proj.cfg.invariants.checks:
        if args.json:
            print(json.dumps({"ok": True, "passed": [], "failed": [], "skipped": []}, indent=2))
        else:
            print("No [invariants].checks configured in .ur/config.toml.")
        return 0
    target: Any = _resolve_node_ref(proj, co, args.node) if args.node else co
    res = proj.check(target)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    for name in res["passed"]:
        print(f"  [+] {name}")
    for f in res["failed"]:
        print(f"  [!] {f['rule']}: {f['reason']}")
    return 0 if res["ok"] else 1


def cmd_gc(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    rep = proj.gc(
        dry_run=args.dry_run,
        keep_days=args.keep_days,
        prune_killed=not args.keep_killed,
        prune_failed=not args.keep_failed,
        prune_unmounted_open=args.prune_open,
    )
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
        return 0
    verb = "Would reclaim" if rep.dry_run else "Reclaimed"
    print(
        f"{verb} {human_bytes(rep.reclaimed_bytes)} "
        f"({len(rep.pruned_runs)} run artifact dir(s), {len(rep.pruned_tmp)} orphan tmp dir(s); "
        f"{rep.protected_runs} protected run(s) kept)."
    )
    if rep.dry_run and rep.reclaimed_bytes > 0:
        print("Run `ur gc` without `--dry-run` to delete reclaimable artifacts (run.json and run.log stay intact).")
    return 0


def _submit_from_args(args: argparse.Namespace, cmd_tokens: list[str]) -> tuple[Project, Run]:
    cmd_str = _join_cmd(cmd_tokens)
    coords = parse_kv(args.coord, cast=True, flag="--coord")
    mounts = parse_kv(args.mount, cast=False, flag="--mount")
    co = api.current_checkout(Path.cwd())
    proj = co.project

    if args.node:
        target: Any = _resolve_node_ref(proj, co, args.node)
    else:
        target = co

    run = proj.submit(
        target,
        cmd_str,
        resource=args.resource,
        priority=args.priority,
        timeout=args.timeout,
        stall_timeout=args.stall_timeout,
        coords=coords or None,
        mounts=mounts or None,
        kind=args.kind,
        group=args.group,
        replace=args.replace,
        allow_duplicate=args.allow_duplicate,
    )
    return proj, run


def cmd_submit(args: argparse.Namespace, cmd_tokens: list[str]) -> int:
    _, run = _submit_from_args(args, cmd_tokens)
    prio = f" p={run.priority}" if run.priority else ""
    grp = f" g={run.group}" if run.group else ""
    kind = f" {run.kind}" if run.kind != "candidate" else ""
    rep = f" (replaced {','.join(run.replaced)})" if run.replaced else ""
    print(f"{run.id}  {run.node}  [{run.resource}{prio}{grp}{kind}] queued{rep}")
    _print_warnings(run.warnings)
    return 0


def cmd_run(args: argparse.Namespace, cmd_tokens: list[str]) -> int:
    proj, submitted = _submit_from_args(args, cmd_tokens)
    _print_warnings(submitted.warnings)
    interrupted: list[int] = []

    def _handle_sig(signum: int, _frame: Any) -> None:
        interrupted.append(signum)
        raise KeyboardInterrupt

    prev_term = signal.signal(signal.SIGTERM, _handle_sig)
    prev_int = signal.signal(signal.SIGINT, _handle_sig)
    try:
        finished = proj.wait([submitted.id])[0]
    except KeyboardInterrupt:
        proj.kill(submitted.id)
        sig = interrupted[0] if interrupted else signal.SIGINT
        return 128 + sig
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)

    slot_txt = f"{finished.resource}:{finished.slot}" if finished.slot is not None else finished.resource
    wall = human_duration(finished.wall_s)
    metrics_txt = _fmt_kv(finished.metrics, max_items=6)
    inv_tag = "  [!INV]" if (finished.invariants and not invariants_ok(finished.invariants)) else ""
    line = f"{finished.id}  {finished.node}  {finished.status}  {slot_txt}  {wall}{inv_tag}"
    if metrics_txt:
        line += f"  {metrics_txt}"
    print(line)
    if finished.invariants and not invariants_ok(finished.invariants):
        for f in finished.invariants.get("failed") or []:
            print(f"ur: invariant violated: {f.get('reason') or f.get('rule')}", file=sys.stderr)
    if finished.artifacts_dir is not None:
        print(f"  artifacts: {finished.artifacts_dir}")

    if finished.status != "ok":
        log_tail = execute.tail(finished.log_path, lines=30)
        if log_tail:
            print(f"--- tail of {finished.log_path} ---", file=sys.stderr)
            print(log_tail, file=sys.stderr)
        if isinstance(finished.exit, int) and finished.exit != 0:
            return finished.exit if finished.exit > 0 else 128 + abs(finished.exit)
        return 1
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    ws_filter = args.workspace
    if ws_filter == ".":
        ws_filter = api.current_checkout(Path.cwd()).id
    runs = proj.runs(
        node=args.node,
        resource=args.resource,
        status=args.status,
        workspace=ws_filter,
        group=args.group,
        kind=args.kind,
        session_id=args.session,
        active_only=args.active,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in runs], indent=2))
        return 0
    if not runs:
        print("No runs.")
        return 0

    # Precompute fair-share queue ranks for queued jobs so agents see exact order.
    rank_map: dict[str, int] = {}
    queued_by_res: dict[str, list[dict[str, Any]]] = {}
    running_by_res: dict[str, list[dict[str, Any]]] = {}
    for entry in pool.reconcile_active(proj.store):
        if entry.get("status") == "queued":
            queued_by_res.setdefault(str(entry["resource"]), []).append(entry)
        elif entry.get("status") == "running":
            running_by_res.setdefault(str(entry["resource"]), []).append(entry)
    for res_name, qlist in queued_by_res.items():
        rcfg = proj.cfg.resources.get(res_name)
        ordered = pool.rank_queued_runs(qlist, running_by_res.get(res_name, []), fair_share=rcfg.fair_share if rcfg else True)
        for idx, item in enumerate(ordered):
            rank_map[item["id"]] = idx

    stall_warn = proj.cfg.telemetry.stall_warn_s
    for r in runs:
        print(_fmt_run_line(r, store=proj.store, queue_rank=rank_map.get(r.id), stall_warn_s=stall_warn))
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    proj = ws.project if ws is not None else api.open_project(Path.cwd())
    if args.rids:
        target_rids = list(args.rids)
    elif args.group or args.node or args.workspace:
        ws_f = args.workspace
        if ws_f == ".":
            ws_f = api.current_checkout(Path.cwd()).id
        target_rids = [
            r.id
            for r in proj.runs(
                group=args.group,
                node=args.node,
                workspace=ws_f,
                active_only=True,
            )
        ]
    elif ws is not None:
        target_rids = [r.id for r in proj.active_runs(workspace=ws.id)]
    else:
        target_rids = [r.id for r in proj.active_runs()]

    def _on_event(kind: str, rec: dict[str, Any]) -> None:
        if not args.progress or args.json:
            return
        r = Run.from_dict(rec, store=proj.store)
        if kind == "transition":
            print(f"[ur] {_fmt_run_line(r, store=proj.store)}", file=sys.stderr, flush=True)
        elif kind == "heartbeat":
            hb = proj.store.read_heartbeat(r.id) or {}
            elapsed = human_duration(max(0.0, now() - (r.started_at or r.created_at)))
            tail_ln = hb.get("last_line") or ""
            rss = f" {hb['rss_mb']:.0f}MB" if hb.get("rss_mb") is not None else ""
            suffix = f" | {tail_ln[:80]}" if tail_ln else ""
            print(f"[ur] {r.id} running {elapsed}{rss}{suffix}", file=sys.stderr, flush=True)

    try:
        done = proj.wait(
            target_rids,
            any_one=args.any,
            fail_fast=args.fail_fast,
            timeout=args.timeout,
            on_event=_on_event if args.progress else None,
            progress_interval=args.interval,
        )
    except TimeoutError as e:
        print(f"ur: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps([r.to_dict() for r in done], indent=2))
        if args.fail_fast and any(r.status != "ok" for r in done):
            return 1
        return 0
    if not done:
        print("No active runs.")
        return 0
    for r in done:
        print(_fmt_run_line(r, store=proj.store))
    if args.fail_fast:
        bad = [r for r in done if r.status != "ok"]
        if bad:
            first = bad[0]
            log_tail = execute.tail(first.log_path, lines=25)
            if log_tail:
                print(f"--- tail of {first.log_path} ---", file=sys.stderr)
                print(log_tail, file=sys.stderr)
            return 1
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    if args.rids:
        for rid in args.rids:
            r = proj.kill(rid)
            print(f"{r.id}  {r.status}")
        return 0
    if not any([args.queued, args.stale, args.group, args.node, args.resource, args.session, args.all]):
        raise UrError("Specify run id(s) to kill, or a filter like `--queued`, `--stale`, `--group`, `--node`.")
    killed = proj.kill_matching(
        queued_only=not args.all,
        resource=args.resource,
        group=args.group,
        node=args.node,
        session_id=args.session,
        stale=args.stale,
    )
    if not killed:
        print("No matching active runs.")
        return 0
    for r in killed:
        print(f"{r.id}  {r.status}")
    return 0


def cmd_output(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    r = proj.run_info(args.rid)
    log_path = proj.store.run_log(r.id)
    if args.follow:
        pos = 0
        if log_path.is_file():
            data = log_path.read_text(encoding="utf-8", errors="replace")
            if args.tail is not None and args.tail > 0:
                lines = data.splitlines()
                if lines:
                    print("\n".join(lines[-args.tail :]), flush=True)
            else:
                sys.stdout.write(data)
                sys.stdout.flush()
            pos = log_path.stat().st_size
        while True:
            if log_path.is_file():
                with open(log_path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                    if chunk:
                        pos += len(chunk)
                        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                        sys.stdout.flush()
            cur = proj.run_info(r.id)
            if cur.status in pool.TERMINAL_STATUSES:
                # One final drain after terminal state.
                if log_path.is_file():
                    with open(log_path, "rb") as f:
                        f.seek(pos)
                        chunk = f.read()
                        if chunk:
                            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                            sys.stdout.flush()
                return 0
            time.sleep(0.15)

    if not log_path.is_file():
        print("(no output)", file=sys.stderr)
        return 0
    if args.tail is not None and args.tail > 0:
        text = execute.tail(log_path, lines=args.tail)
        if text:
            print(text)
    else:
        sys.stdout.write(log_path.read_text(encoding="utf-8", errors="replace"))
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    co = api.current_checkout(Path.cwd())
    proj = co.project
    ref = args.ref
    if ref in ("head", "base"):
        ref = co.resolve_ref(ref)
    if NODE_ID.match(ref):
        obj_agent = proj.node(ref).agent
    elif RUN_ID.match(ref):
        obj_agent = proj.run_info(ref).agent
    else:
        raise UrError(f"{ref!r} is not a node id (n<k>) or run id (r<m>).")

    turns = proj.trace(ref, grep=args.grep, limit=args.limit)
    if args.json:
        print(json.dumps(turns, indent=2))
        return 0

    harness = obj_agent.get("harness") or "unknown"
    sid = obj_agent.get("session_id") or "-"
    model = obj_agent.get("model")
    header = f"Trace {ref} · {harness} · session={sid}"
    if model:
        header += f" · model={model}"
    print(header)
    if not turns:
        if not obj_agent.get("transcript"):
            print("  (no transcript file linked for this harness/session)")
        else:
            print("  (no matching transcript entries)")
        return 0
    for t in turns:
        role = t["role"]
        idx = t["index"]
        text = (t.get("text") or "").strip()
        if text:
            first_line = text.replace("\n", " ")
            if len(first_line) > 200:
                first_line = first_line[:197] + "..."
            print(f"  [#{idx} {role}] {first_line}")
        for tc in t.get("tool_calls") or []:
            arg_s = json.dumps(tc.get("arguments"), ensure_ascii=False)
            if len(arg_s) > 120:
                arg_s = arg_s[:117] + "..."
            print(f"  [#{idx} {role}->tool] {tc.get('name')}({arg_s})")
        if t.get("tool_output"):
            out_s = str(t["tool_output"]).strip().replace("\n", " ")
            if len(out_s) > 160:
                out_s = out_s[:157] + "..."
            print(f"  [#{idx} tool] {out_s}")
    return 0


# ---------------------------------------------------------------------------
# Parser & entrypoint
# ---------------------------------------------------------------------------


def _add_exec_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("-r", "--resource", default=None, help="resource pool name (default: cpu or first configured)")
    p.add_argument("-p", "--priority", type=int, default=0, help="queue priority (higher runs first)")
    p.add_argument("--timeout", type=float, default=None, help="hard wall-clock timeout in seconds")
    p.add_argument("--stall-timeout", type=float, default=None, help="terminate if no output for S seconds")
    p.add_argument("--coord", action="append", default=[], metavar="K=V", help="scaling coordinate (repeatable)")
    p.add_argument("--mount", action="append", default=[], metavar="PATH=RUN", help="extra artifact mount (repeatable)")
    p.add_argument(
        "--kind",
        choices=pool.RUN_KINDS,
        default="candidate",
        help="run role (candidate|baseline|control|ablation|diagnostic)",
    )
    p.add_argument("--group", default=None, help="logical experiment group (for --replace, wait, jobs, kill)")
    p.add_argument("--replace", action="store_true", help="cancel queued runs in same group/lineage before queueing")
    p.add_argument("--allow-duplicate", action="store_true", help="allow submitting identical active (node, cmd)")
    p.add_argument("--node", default=None, help="explicit node id to run against (default: snapshot current checkout)")
    p.add_argument("exec_cmd", nargs=argparse.REMAINDER, metavar="CMD", help="command to execute (use `-- <cmd>`)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ur",
        description="Git for experiments, cgroup-escaped compute pools, and anti-spiral research telemetry.",
    )
    parser.add_argument("-C", dest="chdir", metavar="DIR", help="run as if started in DIR")
    parser.add_argument("--version", action="version", version=f"ur {__version__}")
    sub = parser.add_subparsers(dest="subcmd", metavar="<command>")

    sub.add_parser("init", help="detect hardware, write .ur/config.toml, and snapshot n0")

    p = sub.add_parser("fork", help="materialize a node into an isolated workspace")
    p.add_argument("node", nargs="?", default=None, help="node id (default: head in workspace, else latest supported or n0)")
    p.add_argument("--name", default=None, help="custom workspace name")

    p = sub.add_parser("ws", help="list or remove isolated workspaces")
    p.add_argument("ws_action", nargs="?", choices=("list", "rm"), default="list", help="list or rm")
    p.add_argument("wids", nargs="*", metavar="WS", help="workspace id(s) to remove")
    p.add_argument("--all-clean", action="store_true", help="remove all clean idle workspaces")
    p.add_argument("-f", "--force", action="store_true", help="force removal even if dirty or active")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("save", help="snapshot checkout into a new node or update head status/note")
    p.add_argument("pos", nargs="*", metavar="[<status>] [<note>]", help="optional status (open|supported|not_supported) and/or note")
    p.add_argument("-m", "--message", default=None, help="note/message (git-style alias)")
    p.add_argument("--tag", action="append", default=[], metavar="K=V", help="attach metadata tag (repeatable)")

    p = sub.add_parser("mark", help="update any node's status, note, or tags")
    p.add_argument("node", help="node id")
    p.add_argument("status", choices=NODE_STATUSES, help="node status")
    p.add_argument("note", nargs="?", default=None, help="optional note")
    p.add_argument("-m", "--message", default=None, help="optional note (alias)")
    p.add_argument("--tag", action="append", default=[], metavar="K=V", help="attach metadata tag (repeatable)")

    p = sub.add_parser("diff", help="show git diff between nodes or checkout (use `-- <paths...>` to filter)")
    p.add_argument("a", nargs="?", default=None, help="first node (default: head in checkout)")
    p.add_argument("b", nargs="?", default=None, help="second node (default: working tree or parent)")
    p.add_argument("--stat", action="store_true", help="diffstat summary only")

    p = sub.add_parser("apply", help="3-way merge a node's changes and mounts into this workspace")
    p.add_argument("node", help="node id to merge")

    p = sub.add_parser("reset", help="restore workspace files & mounts to a node (default: head)")
    p.add_argument("node", nargs="?", default=None, help="node id, head, or base")

    p = sub.add_parser("mount", help="mount a run's read-only artifacts at a workspace path")
    p.add_argument("run_id", help="run id (e.g. r3)")
    p.add_argument("rel_path", help="relative path inside the workspace")

    p = sub.add_parser("export", help="materialize a node to a directory (default: project root; preserves .git/.ur)")
    p.add_argument("node", help="node id (or head/base)")
    p.add_argument("dest", nargs="?", default=None, help="destination directory (default: project root)")

    p = sub.add_parser("status", help="context-aware checkout or project status")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("log", aliases=["nodes", "list"], help="compact 1-line-per-node research graph history")
    p.add_argument("--status", choices=NODE_STATUSES, default=None, help="filter by node status")
    p.add_argument("--frontier", action="store_true", help="show only Pareto-frontier nodes")
    p.add_argument("--branch", default=None, metavar="NODE", help="show ancestry chain leading to NODE")
    p.add_argument("-n", "--limit", type=int, default=None, help="show only the last N nodes")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("frontier", help="Pareto frontier across [objective] metrics, deltas, and inversions")
    p.add_argument("--metrics", default=None, help="override objective metrics (e.g. main:max,eval_ms:min)")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("pulse", help="1:100 health, frontier progress, queue pressure, and anti-spiral telemetry")
    p.add_argument("--session", default=None, help="scope diagnostics to one agent session id")
    p.add_argument("--sessions", action="store_true", help="include per-session breakdown")
    p.add_argument("--gc", action="store_true", help="include reclaimable artifact size estimate")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("check", help="run configured [invariants].checks against current checkout or node")
    p.add_argument("node", nargs="?", default=None, help="optional node id (default: current checkout)")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("gc", help="reclaim dead/killed/failed run artifacts without touching frontier or mounted runs")
    p.add_argument("--dry-run", action="store_true", help="report reclaimable bytes without deleting anything")
    p.add_argument("--keep-days", type=float, default=7.0, help="protect unreferenced ok runs newer than N days (default: 7)")
    p.add_argument("--keep-killed", action="store_true", help="do not prune killed run artifacts")
    p.add_argument("--keep-failed", action="store_true", help="do not prune failed/timeout run artifacts")
    p.add_argument("--prune-open", action="store_true", help="also prune unmounted ok runs on non-supported/non-frontier open nodes")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("submit", help="snapshot current checkout and queue a command on a resource pool")
    _add_exec_flags(p)

    p = sub.add_parser("run", help="snapshot current checkout, submit on a resource pool, and wait for completion")
    _add_exec_flags(p)

    p = sub.add_parser("jobs", help="list queued, running, and completed runs")
    p.add_argument("--active", action="store_true", help="show only queued and running jobs (fast O(active))")
    p.add_argument("-r", "--resource", default=None, help="filter by resource")
    p.add_argument("--status", default=None, help="filter by run status")
    p.add_argument("--node", default=None, help="filter by node id")
    p.add_argument("--workspace", default=None, help="filter by workspace/checkout id (`.` for current)")
    p.add_argument("--group", default=None, help="filter by group")
    p.add_argument("--kind", choices=pool.RUN_KINDS, default=None, help="filter by run kind")
    p.add_argument("--session", default=None, help="filter by agent session id")
    p.add_argument("-n", "--limit", type=int, default=None, help="show only the last N runs")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("wait", help="wait for runs to finish")
    p.add_argument("rids", nargs="*", metavar="RUN", help="run ids (default: active runs)")
    p.add_argument("--any", action="store_true", help="return as soon as any watched run finishes")
    p.add_argument("--fail-fast", action="store_true", help="return non-zero immediately if any watched run fails/is killed")
    p.add_argument("--progress", action="store_true", help="stream state transitions and heartbeats to stderr")
    p.add_argument("--interval", type=float, default=15.0, help="heartbeat interval in seconds with --progress (default: 15)")
    p.add_argument("--group", default=None, help="wait for active runs in this group")
    p.add_argument("--node", default=None, help="wait for active runs on this node")
    p.add_argument("--workspace", default=None, help="wait for active runs in this workspace (`.` for current)")
    p.add_argument("--timeout", type=float, default=None, help="timeout in seconds (exit 1 if exceeded)")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("kill", aliases=["cancel"], help="stop queued or running jobs cleanly (by id or filter)")
    p.add_argument("rids", nargs="*", metavar="RUN", help="run ids to kill")
    p.add_argument("--queued", action="store_true", help="kill matching queued runs")
    p.add_argument("--stale", action="store_true", help="target runs on superseded ancestor nodes")
    p.add_argument("--all", action="store_true", help="include running jobs when using filter flags")
    p.add_argument("-r", "--resource", default=None, help="filter by resource")
    p.add_argument("--group", default=None, help="filter by group")
    p.add_argument("--node", default=None, help="filter by node id")
    p.add_argument("--session", default=None, help="filter by agent session id")

    p = sub.add_parser("output", aliases=["logs", "tail"], help="print, tail, or follow a run's combined stdout/stderr log")
    p.add_argument("rid", metavar="RUN", help="run id")
    p.add_argument("-n", "--tail", type=int, default=None, metavar="N", help="show only the last N lines")
    p.add_argument("-f", "--follow", action="store_true", help="stream output until run finishes")

    p = sub.add_parser("trace", help="inspect the agent transcript linked to a node or run")
    p.add_argument("ref", metavar="NODE_OR_RUN", help="node id (n<k>) or run id (r<m>)")
    p.add_argument("-n", "--limit", type=int, default=None, metavar="N", help="show only the last N matching turns")
    p.add_argument("--grep", default=None, metavar="REGEX", help="filter turns matching regex")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("install", help="install skill and configure default compute pool")
    p.add_argument("-y", "--yes", action="store_true", help="non-interactive: accept detected defaults")
    p.add_argument("-p", "--project", action="store_true", help="install skill into ./.agents/skills/ur in current project")
    p.add_argument("--python", action="append", default=[], metavar="PYTHON", help="also install `import ur` into this Python interpreter")
    p.add_argument("--dir", action="append", default=[], help="explicit skills directory to link (repeatable)")
    p.add_argument("--dry-run", action="store_true", help="preview changes without modifying files")
    p.add_argument("--uninstall", action="store_true", help="remove installed ur skill, symlinks, and saved defaults")

    return parser


def _split_dash_argv(argv: list[str]) -> tuple[list[str], list[str] | None]:
    """Split argv cleanly around the first `--` for `submit`, `run`, and `diff`."""
    if "--" not in argv:
        return argv, None
    dash_idx = argv.index("--")
    i = 0
    subcmd: str | None = None
    while i < dash_idx:
        tok = argv[i]
        if tok == "-C":
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        subcmd = tok
        break
    if subcmd in ("submit", "run", "diff"):
        return argv[:dash_idx], argv[dash_idx + 1 :]
    return argv, None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parse_argv, extra_after_dash = _split_dash_argv(raw_argv)

    parser = build_parser()
    args = parser.parse_args(parse_argv)
    if not args.subcmd:
        parser.print_help()
        return 0

    try:
        if args.chdir:
            if not Path(args.chdir).is_dir():
                raise UrError(f"{args.chdir} is not a directory.")
            os.chdir(args.chdir)

        return _dispatch(args, extra_after_dash)
    except UrError as e:
        print(f"ur: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _dispatch(args: argparse.Namespace, extra_after_dash: list[str] | None) -> int:
    cmd = args.subcmd
    if cmd == "init":
        return cmd_init(args)
    if cmd == "fork":
        return cmd_fork(args)
    if cmd == "ws":
        return cmd_ws(args)
    if cmd == "save":
        return cmd_save(args)
    if cmd == "mark":
        return cmd_mark(args)
    if cmd == "diff":
        return cmd_diff(args, extra_after_dash)
    if cmd == "apply":
        return cmd_apply(args)
    if cmd == "reset":
        return cmd_reset(args)
    if cmd == "mount":
        return cmd_mount(args)
    if cmd == "export":
        return cmd_export(args)
    if cmd == "status":
        return cmd_status(args)
    if cmd in ("log", "nodes", "list"):
        return cmd_log(args)
    if cmd == "frontier":
        return cmd_frontier(args)
    if cmd == "pulse":
        return cmd_pulse(args)
    if cmd == "check":
        return cmd_check(args)
    if cmd == "gc":
        return cmd_gc(args)
    if cmd == "submit":
        tokens = extra_after_dash if extra_after_dash is not None else list(args.exec_cmd)
        return cmd_submit(args, tokens)
    if cmd == "run":
        tokens = extra_after_dash if extra_after_dash is not None else list(args.exec_cmd)
        return cmd_run(args, tokens)
    if cmd == "jobs":
        return cmd_jobs(args)
    if cmd == "wait":
        return cmd_wait(args)
    if cmd in ("kill", "cancel"):
        return cmd_kill(args)
    if cmd in ("output", "logs", "tail"):
        return cmd_output(args)
    if cmd == "trace":
        return cmd_trace(args)
    if cmd == "install":
        return install_cmd(
            args.dir,
            yes=args.yes,
            project=args.project,
            python_envs=args.python,
            dry_run=args.dry_run,
            uninstall=args.uninstall,
        )
    raise UrError(f"Unknown command: {cmd}")
