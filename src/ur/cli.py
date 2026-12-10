"""The `ur` CLI."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import sys
from pathlib import Path
from typing import Any

from . import __version__, api, execute, pool
from .api import NODE_STATUSES, Project, Run, Workspace
from .install import install_cmd
from .store import NODE_ID, RUN_ID
from .util import UrError, fmt_num, human_duration, parse_kv


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

_STATUS_BADGE = {
    "supported": "[+]",
    "not_supported": "[-]",
    "open": "[o]",
}


def _fmt_kv(d: dict[str, Any], *, max_items: int = 5) -> str:
    if not d:
        return ""
    items = list(d.items())[:max_items]
    s = " ".join(f"{k}={fmt_num(v)}" for k, v in items)
    if len(d) > max_items:
        s += f" (+{len(d) - max_items})"
    return s


def _fmt_diff_stat(stat: dict[str, int] | None) -> str:
    if not stat or not stat.get("files"):
        return ""
    return f"+{stat.get('insertions', 0)}/-{stat.get('deletions', 0)}"


def _fmt_run_line(r: Run) -> str:
    slot_txt = f"{r.resource}:{r.slot}" if r.slot is not None else r.resource
    prio = f"p={r.priority}" if r.priority else ""
    wall = human_duration(r.wall_s) if r.wall_s is not None else "-"
    metrics = _fmt_kv(r.metrics, max_items=4)
    coords = _fmt_kv(r.coords, max_items=3)
    cmd_short = r.cmd if len(r.cmd) <= 48 else r.cmd[:45] + "..."
    parts = [f"{r.id:<4}", f"{r.node:<4}", f"{r.status:<8}", f"{slot_txt:<8}"]
    if prio:
        parts.append(prio)
    parts.append(f"{wall:<7}")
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


def _resolve_node_ref(proj: Project, ws: Workspace | None, ref: str) -> str:
    if ws is not None and ref in ("head", "base"):
        return ws.resolve_ref(ref)
    proj.store.load_node(ref)
    return ref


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
    ws = proj.fork(ref=ref, name=args.name)
    print(ws.path)
    return 0


def cmd_save(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is None:
        raise UrError("`ur save` must be run inside a workspace (`ur fork` creates one).")
    pos = list(args.pos)
    status: str | None = None
    note = ""
    if len(pos) == 1:
        if pos[0] in NODE_STATUSES:
            status = pos[0]
        else:
            note = pos[0]
    elif len(pos) == 2:
        if pos[0] not in NODE_STATUSES:
            raise UrError(
                f"First argument {pos[0]!r} must be a status ({', '.join(NODE_STATUSES)}) when passing both status and note."
            )
        status, note = pos[0], pos[1]
    elif len(pos) > 2:
        raise UrError("Usage: ur save [<status>] [<note>] [--tag k=v ...]")

    tags = parse_kv(args.tag, cast=True, flag="--tag")
    node = ws.save(note=note, status=status, tags=tags or None)
    parents = ",".join(node.parents) if node.parents else "root"
    stat = _fmt_diff_stat(node.diff_stat)
    extra = f" {stat}" if stat else ""
    note_part = f"  {node.note}" if node.note else ""
    print(f"{node.id} {_STATUS_BADGE.get(node.status, '[o]')} {node.status} (<- {parents}{extra}){note_part}")
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    proj = ws.project if ws is not None else api.open_project(Path.cwd())
    nid = _resolve_node_ref(proj, ws, args.node)
    tags = parse_kv(args.tag, cast=True, flag="--tag")
    node = proj.mark(nid, args.status, note=args.note, tags=tags or None)
    note_part = f"  {node.note}" if node.note else ""
    print(f"{node.id} {_STATUS_BADGE.get(node.status, '[o]')} {node.status}{note_part}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is not None:
        out = ws.diff(args.a, args.b, stat=args.stat)
    else:
        proj = api.open_project(Path.cwd())
        out = proj.diff(args.a, args.b, stat=args.stat)
    print(out, end="")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    if ws is None:
        raise UrError("`ur apply` must be run inside a workspace.")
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
    ws = api.current_workspace(Path.cwd())
    proj = ws.project if ws is not None else api.open_project(Path.cwd())
    nid = _resolve_node_ref(proj, ws, args.node)
    dest = Path(args.dest) if args.dest else proj.root
    out = proj.export(nid, dest)
    print(f"Exported {nid} to {out}")
    return 0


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
                print(f"    {_fmt_run_line(Run.from_dict(r))}")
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
    if info["workspaces"]:
        print(f"  workspaces: {len(info['workspaces'])}")
        for w in info["workspaces"][-6:]:
            print(f"    {w['id']:<8} head={w['head']:<5} {w['path']}")
    else:
        print("  workspaces: none (`ur fork` creates one)")
    if info["active_runs"]:
        print(f"  active:     {len(info['active_runs'])} run(s)")
        for r in info["active_runs"][:6]:
            print(f"    {_fmt_run_line(Run.from_dict(r))}")
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    nodes = proj.nodes(status=args.status)
    if args.limit is not None and args.limit > 0:
        nodes = nodes[-args.limit :]
    runs_by_node: dict[str, list[Run]] = {}
    for r in proj.runs():
        runs_by_node.setdefault(r.node, []).append(r)

    if args.json:
        payload = []
        for n in nodes:
            d = n.to_dict()
            nruns = runs_by_node.get(n.id, [])
            if nruns:
                latest = nruns[-1]
                d["latest_run"] = {
                    "id": latest.id,
                    "status": latest.status,
                    "metrics": latest.metrics,
                    "wall_s": latest.wall_s,
                }
            payload.append(d)
        print(json.dumps(payload, indent=2))
        return 0

    for n in nodes:
        badge = _STATUS_BADGE.get(n.status, "[o]")
        parents = ",".join(n.parents) if n.parents else "root"
        nruns = runs_by_node.get(n.id, [])
        metrics_txt = ""
        if nruns:
            ok_runs = [r for r in nruns if r.status == "ok" and r.metrics]
            chosen = ok_runs[-1] if ok_runs else nruns[-1]
            if chosen.metrics:
                metrics_txt = _fmt_kv(chosen.metrics, max_items=6)
            else:
                metrics_txt = f"{chosen.id}:{chosen.status}"
        stat = _fmt_diff_stat(n.diff_stat)
        harness = str(n.agent.get("harness") or "")
        parts = [f"{n.id:<4}", f"{badge}", f"<-{parents:<9}"]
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


def _submit_from_args(args: argparse.Namespace, cmd_tokens: list[str]) -> tuple[Project, Run]:
    cmd_str = _join_cmd(cmd_tokens)
    coords = parse_kv(args.coord, cast=True, flag="--coord")
    mounts = parse_kv(args.mount, cast=False, flag="--mount")
    ws = api.current_workspace(Path.cwd())
    proj = ws.project if ws is not None else api.open_project(Path.cwd())

    if args.node:
        target: Any = _resolve_node_ref(proj, ws, args.node)
    elif ws is not None:
        target = ws
    else:
        raise UrError("Run `ur submit`/`ur run` inside a workspace, or specify `--node <nid>`.")

    run = proj.submit(
        target,
        cmd_str,
        resource=args.resource,
        priority=args.priority,
        timeout=args.timeout,
        coords=coords or None,
        mounts=mounts or None,
    )
    return proj, run


def cmd_submit(args: argparse.Namespace, cmd_tokens: list[str]) -> int:
    _, run = _submit_from_args(args, cmd_tokens)
    prio = f" p={run.priority}" if run.priority else ""
    print(f"{run.id}  {run.node}  [{run.resource}{prio}] queued")
    return 0


def cmd_run(args: argparse.Namespace, cmd_tokens: list[str]) -> int:
    proj, submitted = _submit_from_args(args, cmd_tokens)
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
    line = f"{finished.id}  {finished.node}  {finished.status}  {slot_txt}  {wall}"
    if metrics_txt:
        line += f"  {metrics_txt}"
    print(line)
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
    runs = proj.runs(resource=args.resource, status=args.status)
    if args.limit is not None and args.limit > 0:
        runs = runs[-args.limit :]
    if args.json:
        print(json.dumps([r.to_dict() for r in runs], indent=2))
        return 0
    if not runs:
        print("No runs.")
        return 0
    for r in runs:
        print(_fmt_run_line(r))
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    ws = api.current_workspace(Path.cwd())
    proj = ws.project if ws is not None else api.open_project(Path.cwd())
    if args.rids:
        target_rids = list(args.rids)
    elif ws is not None:
        target_rids = [r.id for r in ws.runs() if r.status in pool.ACTIVE_STATUSES]
    else:
        target_rids = [r.id for r in proj.runs() if r.status in pool.ACTIVE_STATUSES]

    try:
        done = proj.wait(target_rids, any_one=args.any, timeout=args.timeout)
    except TimeoutError as e:
        print(f"ur: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps([r.to_dict() for r in done], indent=2))
        return 0
    if not done:
        print("No active runs.")
        return 0
    for r in done:
        print(_fmt_run_line(r))
    return 0


def cmd_kill(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    for rid in args.rids:
        r = proj.kill(rid)
        print(f"{r.id}  {r.status}")
    return 0


def cmd_output(args: argparse.Namespace) -> int:
    proj = api.open_project(Path.cwd())
    r = proj.run_info(args.rid)
    log_path = proj.store.run_log(r.id)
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
    ws = api.current_workspace(Path.cwd())
    proj = ws.project if ws is not None else api.open_project(Path.cwd())
    ref = args.ref
    if ws is not None and ref in ("head", "base"):
        ref = ws.resolve_ref(ref)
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
    p.add_argument("--coord", action="append", default=[], metavar="K=V", help="scaling coordinate (repeatable)")
    p.add_argument("--mount", action="append", default=[], metavar="PATH=RUN", help="extra artifact mount (repeatable)")
    p.add_argument("--node", default=None, help="node id to run against (default: current workspace)")
    p.add_argument("exec_cmd", nargs=argparse.REMAINDER, metavar="CMD", help="command to execute (use `-- <cmd>`)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ur",
        description="Git for experiments and shared compute.",
    )
    parser.add_argument("-C", dest="chdir", metavar="DIR", help="run as if started in DIR")
    parser.add_argument("--version", action="version", version=f"ur {__version__}")
    sub = parser.add_subparsers(dest="subcmd", metavar="<command>")

    sub.add_parser("init", help="detect hardware, write .ur/config.toml, and snapshot n0")

    p = sub.add_parser("fork", help="materialize a node into an isolated workspace")
    p.add_argument("node", nargs="?", default=None, help="node id (default: head in workspace, else latest supported or n0)")
    p.add_argument("--name", default=None, help="custom workspace name")

    p = sub.add_parser("save", help="snapshot workspace into a new node or update head status/note")
    p.add_argument("pos", nargs="*", metavar="[<status>] [<note>]", help="optional status (open|supported|not_supported) and/or note")
    p.add_argument("--tag", action="append", default=[], metavar="K=V", help="attach metadata tag (repeatable)")

    p = sub.add_parser("mark", help="update any node's status, note, or tags")
    p.add_argument("node", help="node id")
    p.add_argument("status", choices=NODE_STATUSES, help="node status")
    p.add_argument("note", nargs="?", default=None, help="optional note")
    p.add_argument("--tag", action="append", default=[], metavar="K=V", help="attach metadata tag (repeatable)")

    p = sub.add_parser("diff", help="show git diff between nodes or workspace")
    p.add_argument("a", nargs="?", default=None, help="first node (default: head in workspace)")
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

    p = sub.add_parser("status", help="context-aware workspace or project status")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("log", help="compact 1-line-per-node research graph history")
    p.add_argument("--status", choices=NODE_STATUSES, default=None, help="filter by node status")
    p.add_argument("--limit", type=int, default=None, help="show only the last N nodes")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("submit", help="queue a command on a resource pool and return immediately")
    _add_exec_flags(p)

    p = sub.add_parser("run", help="submit a command on a resource pool and wait for completion")
    _add_exec_flags(p)

    p = sub.add_parser("jobs", help="list queued, running, and completed runs")
    p.add_argument("--resource", default=None, help="filter by resource")
    p.add_argument("--status", default=None, help="filter by run status")
    p.add_argument("--limit", type=int, default=None, help="show only the last N runs")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("wait", help="wait for runs to finish")
    p.add_argument("rids", nargs="*", metavar="RUN", help="run ids (default: active runs)")
    p.add_argument("--any", action="store_true", help="return as soon as any watched run finishes")
    p.add_argument("--timeout", type=float, default=None, help="timeout in seconds (exit 1 if exceeded)")
    p.add_argument("--json", action="store_true", help="output JSON")

    p = sub.add_parser("kill", help="stop queued or running jobs cleanly")
    p.add_argument("rids", nargs="+", metavar="RUN", help="run ids to kill")

    p = sub.add_parser("output", help="print or tail a run's combined stdout/stderr log")
    p.add_argument("rid", metavar="RUN", help="run id")
    p.add_argument("--tail", type=int, default=None, metavar="N", help="show only the last N lines")

    p = sub.add_parser("trace", help="inspect the agent transcript linked to a node or run")
    p.add_argument("ref", metavar="NODE_OR_RUN", help="node id (n<k>) or run id (r<m>)")
    p.add_argument("--limit", type=int, default=None, metavar="N", help="show only the last N matching turns")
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


def _split_exec_argv(argv: list[str]) -> tuple[list[str], list[str] | None]:
    """Split argv cleanly around the first `--` when invoking `submit` or `run`."""
    if "--" not in argv:
        return argv, None
    dash_idx = argv.index("--")
    # Identify the subcommand before `--` (skipping `-C DIR`).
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
    if subcmd in ("submit", "run"):
        return argv[:dash_idx], argv[dash_idx + 1 :]
    return argv, None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parse_argv, explicit_cmd_tokens = _split_exec_argv(raw_argv)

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

        return _dispatch(args, explicit_cmd_tokens)
    except UrError as e:
        print(f"ur: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _dispatch(args: argparse.Namespace, explicit_cmd_tokens: list[str] | None) -> int:
    cmd = args.subcmd
    if cmd == "init":
        return cmd_init(args)
    if cmd == "fork":
        return cmd_fork(args)
    if cmd == "save":
        return cmd_save(args)
    if cmd == "mark":
        return cmd_mark(args)
    if cmd == "diff":
        return cmd_diff(args)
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
    if cmd == "log":
        return cmd_log(args)
    if cmd == "submit":
        tokens = explicit_cmd_tokens if explicit_cmd_tokens is not None else list(args.exec_cmd)
        return cmd_submit(args, tokens)
    if cmd == "run":
        tokens = explicit_cmd_tokens if explicit_cmd_tokens is not None else list(args.exec_cmd)
        return cmd_run(args, tokens)
    if cmd == "jobs":
        return cmd_jobs(args)
    if cmd == "wait":
        return cmd_wait(args)
    if cmd == "kill":
        return cmd_kill(args)
    if cmd == "output":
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
