"""First-class Python API and core operations for ur."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from . import diagnostics, frontier as frontier_mod, gc as gc_mod, invariants, pool, trace
from .config import Config, MARKER, find_project, find_workspace, git_common_root, load_config, render_config
from .diagnostics import HealthReport
from .frontier import FrontierReport
from .gc import GcReport
from .store import EMPTY_TREE, NODE_ID, RUN_ID, Store
from .util import (
    PathMatcher,
    UrError,
    make_writable,
    normalize_rel_path,
    now,
    remove_path,
    validate_workspace_name,
    write_json,
)

NODE_STATUSES = ("open", "supported", "not_supported")


@dataclass
class Node:
    id: str
    parents: list[str]
    commit: str
    tree: str
    status: str
    note: str
    tags: dict[str, Any]
    mounts: dict[str, str]
    files_changed: list[str]
    diff_stat: dict[str, int]
    agent: dict[str, Any]
    created_at: float
    checks: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        return cls(
            id=str(data["id"]),
            parents=list(data.get("parents") or []),
            commit=str(data["commit"]),
            tree=str(data["tree"]),
            status=str(data.get("status", "open")),
            note=str(data.get("note", "")),
            tags=dict(data.get("tags") or {}),
            mounts=dict(data.get("mounts") or {}),
            files_changed=list(data.get("files_changed") or []),
            diff_stat=dict(data.get("diff_stat") or {"files": 0, "insertions": 0, "deletions": 0}),
            agent=dict(data.get("agent") or {}),
            created_at=float(data.get("created_at", 0.0)),
            checks=dict(data["checks"]) if isinstance(data.get("checks"), dict) else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parents": list(self.parents),
            "commit": self.commit,
            "tree": self.tree,
            "status": self.status,
            "note": self.note,
            "tags": dict(self.tags),
            "mounts": dict(self.mounts),
            "files_changed": list(self.files_changed),
            "diff_stat": dict(self.diff_stat),
            "checks": dict(self.checks) if self.checks else None,
            "agent": dict(self.agent),
            "created_at": self.created_at,
        }


@dataclass
class Run:
    id: str
    node: str
    workspace: str | None
    cmd: str
    resource: str
    slot: int | None
    priority: int
    status: str
    exit: int | None
    wall_s: float | None
    coords: dict[str, Any]
    metrics: dict[str, Any]
    mounts: dict[str, str]
    runner: dict[str, Any] | None
    agent: dict[str, Any]
    created_at: float
    started_at: float | None
    finished_at: float | None
    timeout: float | None = None
    stall_timeout: float | None = None
    timeout_reason: str | None = None
    kind: str = "candidate"
    group: str | None = None
    peak_rss_mb: float | None = None
    invariants: dict[str, Any] | None = None
    escaped_snapshot: bool = False
    replaced: list[str] = field(default_factory=list)
    unit: str | None = None
    log_path: Path | None = None
    artifacts_dir: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, store: Store | None = None) -> Run:
        rid = str(data["id"])
        log_path = store.run_log(rid) if store is not None else None
        art = store.artifacts_dir(rid) if store is not None else None
        art_dir = art if (art is not None and art.is_dir()) else None
        return cls(
            id=rid,
            node=str(data["node"]),
            workspace=data.get("workspace"),
            cmd=str(data["cmd"]),
            resource=str(data["resource"]),
            slot=data.get("slot"),
            priority=int(data.get("priority", 0)),
            status=str(data.get("status", "queued")),
            exit=data.get("exit"),
            wall_s=data.get("wall_s"),
            coords=dict(data.get("coords") or {}),
            metrics=dict(data.get("metrics") or {}),
            mounts=dict(data.get("mounts") or {}),
            runner=dict(data["runner"]) if isinstance(data.get("runner"), dict) else None,
            agent=dict(data.get("agent") or {}),
            created_at=float(data.get("created_at", 0.0)),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            timeout=data.get("timeout"),
            stall_timeout=data.get("stall_timeout"),
            timeout_reason=data.get("timeout_reason"),
            kind=str(data.get("kind") or "candidate"),
            group=data.get("group"),
            peak_rss_mb=data.get("peak_rss_mb"),
            invariants=dict(data["invariants"]) if isinstance(data.get("invariants"), dict) else None,
            escaped_snapshot=bool(data.get("escaped_snapshot", False)),
            replaced=list(data.get("replaced") or []),
            unit=data.get("unit"),
            log_path=log_path,
            artifacts_dir=art_dir,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "node": self.node,
            "workspace": self.workspace,
            "cmd": self.cmd,
            "resource": self.resource,
            "slot": self.slot,
            "priority": self.priority,
            "kind": self.kind,
            "group": self.group,
            "status": self.status,
            "exit": self.exit,
            "wall_s": self.wall_s,
            "peak_rss_mb": self.peak_rss_mb,
            "coords": dict(self.coords),
            "metrics": dict(self.metrics),
            "invariants": dict(self.invariants) if self.invariants else None,
            "mounts": dict(self.mounts),
            "timeout": self.timeout,
            "stall_timeout": self.stall_timeout,
            "timeout_reason": self.timeout_reason,
            "escaped_snapshot": self.escaped_snapshot,
            "replaced": list(self.replaced),
            "runner": dict(self.runner) if self.runner else None,
            "unit": self.unit,
            "agent": dict(self.agent),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@dataclass
class ApplyResult:
    node: str
    applied: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    mounts_added: dict[str, str] = field(default_factory=dict)


def _is_binary(data: bytes | None) -> bool:
    return data is not None and b"\0" in data[:8192]


def _read_current(path: Path) -> bytes | None:
    if path.is_symlink():
        return os.readlink(path).encode("utf-8")
    if path.is_file():
        return path.read_bytes()
    return None


def _write_file_mode(path: Path, data: bytes, mode: str) -> None:
    if path.is_symlink() or path.exists():
        remove_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "120000":
        path.symlink_to(data.decode("utf-8"))
        return
    path.write_bytes(data)
    if mode == "100755":
        path.chmod(path.stat().st_mode | 0o111)


def _git_merge_file(store: Store, ours: bytes, base: bytes, theirs: bytes, label: str) -> tuple[bytes, int]:
    with tempfile.TemporaryDirectory(dir=store.tmp()) as d:
        paths: list[str] = []
        for name, content in (("ours", ours), ("base", base), ("theirs", theirs)):
            p = Path(d) / name
            p.write_bytes(content)
            paths.append(str(p))
        proc = subprocess.run(
            ["git", "merge-file", "-p", "-L", "ours", "-L", "base", "-L", label, *paths],
            capture_output=True,
        )
        if proc.returncode < 0 or proc.returncode > 127:
            raise UrError(f"git merge-file failed: {proc.stderr.decode(errors='replace').strip()}")
        return proc.stdout, proc.returncode


def _validate_status(status: str) -> str:
    if status not in NODE_STATUSES:
        raise UrError(f"Invalid status {status!r}. Choose one of: {', '.join(NODE_STATUSES)}.")
    return status


def _checkout_id_for_dir(project: Project, checkout_dir: Path) -> tuple[str, str]:
    """Return `(checkout_id, kind)` for a live project root or git worktree directory."""
    resolved = checkout_dir.resolve()
    canonical = project.store.project_path().resolve()
    if resolved == canonical:
        return "_root", "root"
    digest = hashlib.sha1(str(resolved).encode()).hexdigest()[:8]
    return f"wt-{digest}", "worktree"


class Checkout:
    """Unified mutable checkout (project root, git worktree, or isolated `ur fork` workspace)."""

    def __init__(self, project: Project, cid: str, path: Path, kind: str = "root"):
        self.project = project
        self.id = cid
        self.path = path.resolve()
        self.kind = kind  # "root" | "worktree" | "workspace"
        self._ensure_meta()

    def _ensure_meta(self) -> None:
        store = self.project.store
        if store.ws_meta_path(self.id).is_file():
            return
        if self.kind == "workspace":
            # Isolated workspaces must already exist.
            store.load_ws(self.id)
            return
        with store.ws_lock(self.id):
            if store.ws_meta_path(self.id).is_file():
                return
            t = now()
            head_id = "n0"
            if store.node_path("n0").is_file():
                # Match existing node tree if this checkout was already exported/synced.
                try:
                    cur_tree = self._snapshot_tree({})
                    matched = store.find_node_by_tree(cur_tree, {})
                    if matched is not None:
                        head_id = matched["id"]
                except UrError:
                    pass
            store.save_ws({
                "id": self.id,
                "name": self.path.name if self.kind == "worktree" else "root",
                "kind": self.kind,
                "path": str(self.path),
                "base": head_id,
                "head": head_id,
                "mounts": {},
                "pending_parents": [],
                "created_at": t,
                "updated_at": t,
            })

    def _meta(self) -> dict[str, Any]:
        return self.project.store.load_ws(self.id)

    @property
    def name(self) -> str:
        return str(self._meta().get("name", self.id))

    @property
    def base(self) -> str:
        return str(self._meta()["base"])

    @property
    def head(self) -> str:
        return str(self._meta()["head"])

    @property
    def mounts(self) -> dict[str, str]:
        return dict(self._meta().get("mounts") or {})

    @property
    def pending_parents(self) -> list[str]:
        return list(self._meta().get("pending_parents") or [])

    def resolve_ref(self, ref: str) -> str:
        meta = self._meta()
        nid = {"head": meta["head"], "base": meta["base"]}.get(ref, ref)
        self.project.store.load_node(nid)
        return nid

    def _snapshot_tree(self, mounts: dict[str, str] | None = None) -> str:
        m = self.project.snapshot_matcher(mounts if mounts is not None else self.mounts)
        ws_cfg = self.project.cfg.workspace
        return self.project.store.snapshot(self.path, m, ws_cfg.max_file_mb, ws_cfg.max_total_mb)

    def dirty_files(self) -> list[tuple[str, str]]:
        meta = self._meta()
        head_node = self.project.store.load_node(meta["head"])
        cur_tree = self._snapshot_tree(meta.get("mounts") or {})
        return self.project.store.changed(head_node["tree"], cur_tree)

    def _is_dirty(self, meta: dict[str, Any], cur_tree: str, head_node: dict[str, Any]) -> bool:
        if cur_tree != head_node["tree"]:
            return True
        if dict(meta.get("mounts") or {}) != dict(head_node.get("mounts") or {}):
            return True
        if meta.get("pending_parents"):
            return True
        return False

    def _run_on_save_checks(self) -> dict[str, Any] | None:
        on_save_checks = [c for c in self.project.cfg.invariants.checks if c.on_save]
        if not on_save_checks:
            return None
        return invariants.run_checks(self.path, on_save_checks)

    def _save_locked(
        self,
        *,
        note: str = "",
        status: str | None = None,
        tags: dict[str, Any] | None = None,
        dedupe_existing_tree: bool = False,
    ) -> Node:
        """Snapshot or update metadata under `ws_lock` (eliminating TOCTOU races)."""
        store = self.project.store
        meta = store.load_ws(self.id)
        head_id = meta["head"]
        head_node = store.load_node(head_id)
        ws_mounts = dict(meta.get("mounts") or {})
        cur_tree = self._snapshot_tree(ws_mounts)
        dirty = self._is_dirty(meta, cur_tree, head_node)

        # For auto-snapshotting live project/worktree checkouts, reuse an identical existing node if clean-exported.
        if dirty and dedupe_existing_tree and not meta.get("pending_parents"):
            matched = store.find_node_by_tree(cur_tree, ws_mounts)
            if matched is not None:
                meta["head"] = matched["id"]
                meta["updated_at"] = now()
                store.save_ws(meta)
                return Node.from_dict(matched)

        if dirty or head_id == "n0":
            if not dirty and head_id == "n0" and status is None and not note and not tags:
                return Node.from_dict(head_node)
            nid = store.new_id("n")
            pending = [p for p in (meta.get("pending_parents") or []) if p != head_id]
            parent_ids = [head_id] + list(dict.fromkeys(pending))
            parent_commits = [store.load_node(pid)["commit"] for pid in parent_ids]
            commit = store.commit(cur_tree, parent_commits, note or f"{self.id}: {nid}")
            store.keep(nid, commit)
            files_changed = [p for _, p in store.changed(head_node["commit"], commit)]
            diff_stat = store.diff_stat(head_node["commit"], commit)
            checks_res = self._run_on_save_checks() if (note or status is not None) else None
            node_dict: dict[str, Any] = {
                "id": nid,
                "parents": parent_ids,
                "commit": commit,
                "tree": cur_tree,
                "status": status or "open",
                "note": note,
                "tags": dict(tags or {}),
                "mounts": ws_mounts,
                "files_changed": files_changed,
                "diff_stat": diff_stat,
                "checks": checks_res,
                "agent": trace.detect_agent(self.path),
                "created_at": now(),
            }
            store.save_node(node_dict)
            meta["head"] = nid
            meta["pending_parents"] = []
            meta["updated_at"] = now()
            store.save_ws(meta)
            return Node.from_dict(node_dict)

        # Unchanged non-root node: update metadata in place.
        if status is not None:
            head_node["status"] = status
        if note:
            head_node["note"] = note
        if tags:
            merged_tags = dict(head_node.get("tags") or {})
            merged_tags.update(tags)
            head_node["tags"] = merged_tags
        checks_res = self._run_on_save_checks()
        if checks_res is not None:
            head_node["checks"] = checks_res
        store.save_node(head_node)
        meta["updated_at"] = now()
        store.save_ws(meta)
        return Node.from_dict(head_node)

    def save(
        self,
        note: str = "",
        status: str | None = None,
        tags: dict[str, Any] | None = None,
    ) -> Node:
        """Snapshot checkout changes into a new node, or update head metadata if unchanged."""
        if status is not None:
            _validate_status(status)
        with self.project.store.ws_lock(self.id):
            return self._save_locked(note=note, status=status, tags=tags, dedupe_existing_tree=False)

    def ensure_snapshot(self) -> str:
        """Atomically snapshot dirty checkout changes into an immutable open node and return head id."""
        store = self.project.store
        with store.ws_lock(self.id):
            meta = store.load_ws(self.id)
            head_id = meta["head"]
            head_node = store.load_node(head_id)
            ws_mounts = dict(meta.get("mounts") or {})
            cur_tree = self._snapshot_tree(ws_mounts)
            if not self._is_dirty(meta, cur_tree, head_node):
                return head_id
            node = self._save_locked(
                note="",
                status="open",
                tags=None,
                dedupe_existing_tree=(self.kind != "workspace"),
            )
            return node.id

    def submit(
        self,
        cmd: str,
        *,
        resource: str | None = None,
        priority: int = 0,
        timeout: float | None = None,
        stall_timeout: float | None = None,
        coords: dict[str, Any] | None = None,
        mounts: dict[str, str] | None = None,
        kind: str = "candidate",
        group: str | None = None,
        replace: bool = False,
        allow_duplicate: bool = False,
    ) -> Run:
        return self.project.submit(
            self,
            cmd,
            resource=resource,
            priority=priority,
            timeout=timeout,
            stall_timeout=stall_timeout,
            coords=coords,
            mounts=mounts,
            kind=kind,
            group=group,
            replace=replace,
            allow_duplicate=allow_duplicate,
        )

    def run(
        self,
        cmd: str,
        *,
        resource: str | None = None,
        priority: int = 0,
        timeout: float | None = None,
        stall_timeout: float | None = None,
        coords: dict[str, Any] | None = None,
        mounts: dict[str, str] | None = None,
        kind: str = "candidate",
        group: str | None = None,
        replace: bool = False,
        allow_duplicate: bool = False,
    ) -> Run:
        return self.project.run(
            self,
            cmd,
            resource=resource,
            priority=priority,
            timeout=timeout,
            stall_timeout=stall_timeout,
            coords=coords,
            mounts=mounts,
            kind=kind,
            group=group,
            replace=replace,
            allow_duplicate=allow_duplicate,
        )

    def diff(
        self,
        a: str | Node | None = None,
        b: str | Node | None = None,
        stat: bool = False,
        paths: list[str] | None = None,
    ) -> str:
        store = self.project.store
        left_ref = a.id if isinstance(a, Node) else (a or "head")
        left_commit = store.load_node(self.resolve_ref(left_ref))["commit"]
        if b is not None:
            right_ref = b.id if isinstance(b, Node) else b
            right_treeish = store.load_node(self.resolve_ref(right_ref))["commit"]
        else:
            right_treeish = self._snapshot_tree()
        return store.diff(left_commit, right_treeish, stat=stat, paths=paths)

    def check(self) -> dict[str, Any]:
        """Run configured `[invariants].checks` against this checkout's live working tree."""
        return invariants.run_checks(self.path, self.project.cfg.invariants.checks)

    def runs(self, *, status: str | None = None, resource: str | None = None) -> list[Run]:
        return self.project.runs(workspace=self.id, status=status, resource=resource)

    def status(self) -> dict[str, Any]:
        meta = self._meta()
        head_node = self.project.node(meta["head"])
        dirty = [p for _, p in self.dirty_files()]
        active_runs = [r.to_dict() for r in self.project.active_runs(workspace=self)]
        recent_runs = [r.to_dict() for r in self.project.runs(workspace=self, limit=5)]
        return {
            "scope": "workspace" if self.kind == "workspace" else self.kind,
            "workspace": self.id,
            "name": meta.get("name", self.id),
            "kind": self.kind,
            "path": str(self.path),
            "project": str(self.project.root),
            "base": meta["base"],
            "head": head_node.id,
            "head_status": head_node.status,
            "head_note": head_node.note,
            "dirty_files": dirty,
            "mounts": dict(meta.get("mounts") or {}),
            "pending_parents": list(meta.get("pending_parents") or []),
            "active_runs": active_runs,
            "recent_runs": recent_runs,
        }


class Workspace(Checkout):
    """An isolated working checkout materialized from a research node via `ur fork`."""

    def __init__(self, project: Project, wid: str):
        super().__init__(project, wid, project.store.ws_path(wid), kind="workspace")

    def mount(self, run_id: str, rel_path: str) -> Path:
        """Symlink a run's read-only artifacts directory at `rel_path` inside this workspace."""
        norm_rel = normalize_rel_path(rel_path, label="mount path")
        store = self.project.store
        store.load_run(run_id)
        art = store.artifacts_dir(run_id)
        if not art.is_dir():
            raise UrError(f"Run {run_id} has no artifacts directory to mount.")
        with store.ws_lock(self.id):
            meta = store.load_ws(self.id)
            target = self.path / norm_rel
            if target.is_symlink():
                target.unlink()
            elif target.exists():
                if target.is_dir() and any(target.iterdir()):
                    raise UrError(
                        f"Mount target {norm_rel!r} already exists as a non-empty directory. Remove it or choose another path."
                    )
                remove_path(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(art)
            mounts = dict(meta.get("mounts") or {})
            mounts[norm_rel] = run_id
            meta["mounts"] = mounts
            meta["updated_at"] = now()
            store.save_ws(meta)
        return self.path / norm_rel

    def apply(self, node_ref: str | Node) -> ApplyResult:
        """Three-way merge `node_ref`'s changes into this workspace and record merge lineage."""
        nid = node_ref.id if isinstance(node_ref, Node) else self.resolve_ref(node_ref)
        store = self.project.store
        with store.ws_lock(self.id), store.blob_reader() as read_blob:
            meta = store.load_ws(self.id)
            head_node = store.load_node(meta["head"])
            their_node = store.load_node(nid)

            base_commit = store.merge_base(head_node["commit"], their_node["commit"])
            if base_commit is None:
                parents = their_node.get("parents") or []
                base_commit = store.load_node(parents[0])["commit"] if parents else EMPTY_TREE

            their_commit = their_node["commit"]
            base_files = store.files(base_commit)
            their_files = store.files(their_commit)

            applied: list[str] = []
            conflicts: list[str] = []
            mounts_added: dict[str, str] = {}
            ws_mounts = dict(meta.get("mounts") or {})

            for _, rel in store.changed(base_commit, their_commit):
                if rel in ws_mounts:
                    continue
                target = self.path / rel
                cur = _read_current(target)
                old = read_blob(base_files[rel][1]) if rel in base_files else None

                if rel not in their_files:
                    if cur is None:
                        continue
                    if cur == old:
                        target.unlink()
                        applied.append(f"{rel} (deleted)")
                    else:
                        conflicts.append(f"{rel}: deleted in {nid} but modified here; kept ours")
                    continue

                mode, sha = their_files[rel]
                new = read_blob(sha)
                if cur == new:
                    continue
                if cur is None:
                    if old is None:
                        _write_file_mode(target, new, mode)
                        applied.append(f"{rel} (added)")
                    else:
                        conflicts.append(f"{rel}: modified in {nid} but deleted here; kept deleted")
                    continue
                if cur == old:
                    _write_file_mode(target, new, mode)
                    applied.append(rel)
                    continue
                if mode == "120000" or target.is_symlink() or _is_binary(cur) or _is_binary(new) or _is_binary(old):
                    conflicts.append(f"{rel}: binary or symlink modified on both sides; kept ours")
                    continue

                merged, n_conflicts = _git_merge_file(store, cur, old or b"", new, nid)
                target.write_bytes(merged)
                if n_conflicts:
                    conflicts.append(
                        f"{rel}: {n_conflicts} conflict{'s' if n_conflicts != 1 else ''} "
                        f"(<<<<<<< ours ... >>>>>>> {nid})"
                    )
                else:
                    applied.append(f"{rel} (merged)")

            for rel, mount_rid in (their_node.get("mounts") or {}).items():
                if rel in ws_mounts:
                    continue
                art = store.artifacts_dir(mount_rid)
                if not art.is_dir():
                    continue
                dst = self.path / rel
                if dst.is_symlink() or dst.exists():
                    remove_path(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(art)
                ws_mounts[rel] = mount_rid
                mounts_added[rel] = mount_rid

            meta["mounts"] = ws_mounts
            if nid != meta["head"] and (applied or conflicts or mounts_added):
                pending = list(meta.get("pending_parents") or [])
                if nid not in pending:
                    pending.append(nid)
                meta["pending_parents"] = pending
            meta["updated_at"] = now()
            store.save_ws(meta)

        return ApplyResult(node=nid, applied=applied, conflicts=conflicts, mounts_added=mounts_added)

    def reset(self, node_ref: str | Node | None = None) -> Node:
        """Restore workspace files & mounts to `node_ref` (default head) and clear pending merges."""
        store = self.project.store
        with store.ws_lock(self.id):
            meta = store.load_ws(self.id)
            if node_ref is None:
                nid = meta["head"]
            elif isinstance(node_ref, Node):
                nid = node_ref.id
            else:
                nid = {"head": meta["head"], "base": meta["base"]}.get(node_ref, node_ref)
            target_node = store.load_node(nid)

            old_mounts = dict(meta.get("mounts") or {})
            for rel in old_mounts:
                p = self.path / rel
                if p.is_symlink():
                    p.unlink()

            target_mounts = dict(target_node.get("mounts") or {})
            matcher = self.project.snapshot_matcher(target_mounts)
            store.restore(self.path, target_node["commit"], matcher)

            self.project._link_shared(self.path)
            for rel, rid in target_mounts.items():
                art = store.artifacts_dir(rid)
                if art.is_dir():
                    dst = self.path / rel
                    if dst.is_symlink() or dst.exists():
                        remove_path(dst)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.symlink_to(art)

            meta["head"] = nid
            meta["mounts"] = target_mounts
            meta["pending_parents"] = []
            meta["updated_at"] = now()
            store.save_ws(meta)
        return Node.from_dict(target_node)

    def fork(self, name: str | None = None) -> Workspace:
        return self.project.fork(self.head, name=name)

    def remove(self, *, force: bool = False) -> None:
        self.project.remove_workspace(self.id, force=force)


class Project:
    """Handle to an initialized `ur` research project and its external store."""

    def __init__(self, root: Path, *, store_root: Path | None = None):
        self.root = root.resolve()
        self.cfg: Config = load_config(self.root, store_root_override=store_root)
        self.store: Store = Store(self.cfg.store_root)
        if not self.store.exists():
            raise UrError(f"Store at {self.store.root} is not initialized. Run `ur init`.")

    def snapshot_matcher(self, mounts: dict[str, str] | None = None) -> PathMatcher:
        patterns = [".ur/", ".git/", f"/{MARKER}"]
        patterns.extend(self.cfg.workspace.exclude)
        for rel in self.cfg.workspace.shared:
            norm = rel.strip("/")
            if norm:
                patterns.append(f"/{norm}")
                patterns.append(f"/{norm}/")
        for rel in (mounts or {}):
            norm = rel.strip("/")
            if norm:
                patterns.append(f"/{norm}")
                patterns.append(f"/{norm}/")
        return PathMatcher(patterns)

    def _link_shared(self, dest: Path) -> None:
        canonical = self.store.project_path().resolve()
        for rel in self.cfg.workspace.shared:
            src = self.root / rel
            if not src.exists() and canonical != self.root:
                src = canonical / rel
            if not src.exists():
                continue
            dst = dest / rel
            if dst.is_symlink() or dst.exists():
                remove_path(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)

    def _default_fork_node(self) -> str:
        nodes = self.nodes()
        supported = [n for n in nodes if n.status == "supported"]
        if supported:
            return supported[-1].id
        return "n0"

    def checkout(self, path: str | Path | None = None) -> Checkout:
        """Return the Checkout for `path` (an isolated Workspace, a git worktree, or project root)."""
        target = self.root if path is None else Path(path).expanduser().resolve()
        ws_found = find_workspace(target)
        if ws_found is not None:
            _, marker = ws_found
            if Path(marker["root"]).resolve() == self.store.root:
                return Workspace(self, str(marker["id"]))
        # Determine whether target is project root or a git worktree checkout.
        wt_proj = find_project(target) or self.root
        cid, kind = _checkout_id_for_dir(self, wt_proj)
        return Checkout(self, cid, wt_proj, kind=kind)

    def fork(self, ref: str | Node | None = None, name: str | None = None) -> Workspace:
        if ref is None:
            nid = self._default_fork_node()
        elif isinstance(ref, Node):
            nid = ref.id
        else:
            nid = ref
        node_data = self.store.load_node(nid)

        if name is not None:
            wid = validate_workspace_name(name)
            if wid.startswith(("_root", "wt-")):
                raise UrError(f"Workspace name {wid!r} uses a reserved prefix.")
            if self.store.ws_meta_path(wid).exists() or self.store.ws_path(wid).exists():
                raise UrError(f"Workspace {wid!r} already exists.")
        else:
            wid = self.store.new_id("w")

        ws_dir = self.store.ws_path(wid)
        self.store.materialize(node_data["commit"], ws_dir)
        self._link_shared(ws_dir)

        mounts = dict(node_data.get("mounts") or {})
        for rel, rid in mounts.items():
            art = self.store.artifacts_dir(rid)
            if art.is_dir():
                dst = ws_dir / rel
                if dst.is_symlink() or dst.exists():
                    remove_path(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(art)

        write_json(ws_dir / MARKER, {"root": str(self.store.root), "id": wid})
        t = now()
        self.store.save_ws({
            "id": wid,
            "name": name or wid,
            "kind": "workspace",
            "base": nid,
            "head": nid,
            "mounts": mounts,
            "pending_parents": [],
            "created_at": t,
            "updated_at": t,
        })
        return Workspace(self, wid)

    def workspace(self, wid: str) -> Workspace:
        return Workspace(self, wid)

    def workspaces(self) -> list[Workspace]:
        return [Workspace(self, m["id"]) for m in self.store.all_ws()]

    def remove_workspace(self, wid: str, *, force: bool = False) -> None:
        ws = Workspace(self, wid)
        active = [r for r in self.active_runs() if r.workspace == wid]
        if active and not force:
            rids = ", ".join(r.id for r in active[:4])
            raise UrError(f"Workspace {wid!r} has active run(s): {rids}. Pass --force or kill them first.")
        if not force and ws.dirty_files():
            raise UrError(f"Workspace {wid!r} has uncommitted changes. Save them (`ur save`) or pass --force.")
        self.store.remove_ws(wid)

    def node(self, nid: str) -> Node:
        return Node.from_dict(self.store.load_node(nid))

    def nodes(self, status: str | None = None) -> list[Node]:
        if status is not None:
            _validate_status(status)
        out = [Node.from_dict(d) for d in self.store.all_nodes()]
        if status is not None:
            out = [n for n in out if n.status == status]
        return out

    def mark(
        self,
        node: str | Node,
        status: str,
        note: str | None = None,
        tags: dict[str, Any] | None = None,
    ) -> Node:
        _validate_status(status)
        nid = node.id if isinstance(node, Node) else node
        data = self.store.load_node(nid)
        data["status"] = status
        if note is not None:
            data["note"] = note
        if tags:
            merged = dict(data.get("tags") or {})
            merged.update(tags)
            data["tags"] = merged
        self.store.save_node(data)
        return Node.from_dict(data)

    def _normalize_run_mounts(self, mounts: dict[str, str] | None) -> dict[str, str]:
        out: dict[str, str] = {}
        for raw_path, rid in (mounts or {}).items():
            norm = normalize_rel_path(raw_path, label="mount path")
            self.store.load_run(rid)
            if not self.store.artifacts_dir(rid).is_dir():
                raise UrError(f"Run {rid} has no artifacts directory to mount.")
            out[norm] = rid
        return out

    def _collect_submit_warnings(self, run: Run) -> list[str]:
        warnings: list[str] = []
        if run.escaped_snapshot:
            warnings.append(
                f"command references mutable project root ({self.root}); `ur` already snapshots your live working tree—"
                "drop `cd <project>` and stale `--node` to preserve reproducibility."
            )
        # Warn if submitting a candidate against a superseded ancestor node.
        if run.kind == "candidate" and run.node != "n0":
            nodes = self.store.all_nodes()
            stale = frontier_mod.find_stale_nodes(nodes)
            if run.node in stale:
                warnings.append(
                    f"submitting candidate run against superseded ancestor {run.node}; "
                    "pass `--kind control` if intentional or switch to a frontier/supported node."
                )
        # Surface high-severity session health alerts concisely (max 1 ambient nudge per submit).
        sess_id = str((run.agent or {}).get("session_id") or "")
        if sess_id:
            health = diagnostics.analyze_health(self.store, self.cfg, session_id=sess_id)
            for alert in health.alerts:
                if alert.code in ("snapshot_escape", "stale_node_runs"):
                    continue
                if alert.severity == "high":
                    warnings.append(f"[{alert.code}] {alert.summary} ({alert.action})")
                    break
        return warnings

    def submit(
        self,
        target: Checkout | Workspace | Node | str | None,
        cmd: str,
        *,
        resource: str | None = None,
        priority: int = 0,
        timeout: float | None = None,
        stall_timeout: float | None = None,
        coords: dict[str, Any] | None = None,
        mounts: dict[str, str] | None = None,
        kind: str = "candidate",
        group: str | None = None,
        replace: bool = False,
        allow_duplicate: bool = False,
    ) -> Run:
        wid: str | None = None
        if target is None:
            co = self.checkout(self.root)
            wid = co.id
            nid = co.ensure_snapshot()
            agent_cwd = co.path
        elif isinstance(target, Checkout):
            wid = target.id
            nid = target.ensure_snapshot()
            agent_cwd = target.path
        elif isinstance(target, Node):
            nid = target.id
            agent_cwd = self.root
        elif isinstance(target, str):
            if NODE_ID.match(target):
                self.store.load_node(target)
                nid = target
                agent_cwd = self.root
            elif self.store.ws_meta_path(target).is_file():
                meta = self.store.load_ws(target)
                if meta.get("kind") in ("root", "worktree"):
                    co = Checkout(self, target, Path(meta["path"]), kind=meta["kind"])
                else:
                    co = Workspace(self, target)
                wid = co.id
                nid = co.ensure_snapshot()
                agent_cwd = co.path
            else:
                raise UrError(f"{target!r} is neither a valid node id nor an existing workspace id.")
        else:
            raise UrError(f"Unsupported submit target: {target!r}.")

        res_name = resource or self.cfg.default_resource()
        norm_mounts = self._normalize_run_mounts(mounts)

        anc_nodes: set[str] | None = None
        if replace and not group:
            anc_nodes = frontier_mod.ancestors(self.store.all_nodes(), [nid])

        rec = pool.submit(
            self.store,
            self.cfg,
            node=nid,
            workspace=wid,
            cmd=cmd,
            resource=res_name,
            priority=priority,
            timeout=timeout,
            stall_timeout=stall_timeout,
            coords=coords,
            mounts=norm_mounts,
            agent=trace.detect_agent(agent_cwd),
            kind=kind,
            group=group,
            replace=replace,
            allow_duplicate=allow_duplicate,
            ancestor_nodes=anc_nodes,
        )
        run_obj = Run.from_dict(rec, store=self.store)
        run_obj.warnings = self._collect_submit_warnings(run_obj)
        return run_obj

    def run(
        self,
        target: Checkout | Workspace | Node | str | None,
        cmd: str,
        *,
        resource: str | None = None,
        priority: int = 0,
        timeout: float | None = None,
        stall_timeout: float | None = None,
        coords: dict[str, Any] | None = None,
        mounts: dict[str, str] | None = None,
        kind: str = "candidate",
        group: str | None = None,
        replace: bool = False,
        allow_duplicate: bool = False,
    ) -> Run:
        submitted = self.submit(
            target,
            cmd,
            resource=resource,
            priority=priority,
            timeout=timeout,
            stall_timeout=stall_timeout,
            coords=coords,
            mounts=mounts,
            kind=kind,
            group=group,
            replace=replace,
            allow_duplicate=allow_duplicate,
        )
        done = self.wait([submitted.id])[0]
        done.warnings = submitted.warnings
        return done

    def run_info(self, rid: str) -> Run:
        rec = pool.reconcile_run(self.store, self.store.load_run(rid))
        return Run.from_dict(rec, store=self.store)

    def active_runs(
        self,
        *,
        resource: str | None = None,
        workspace: str | Checkout | None = None,
        group: str | None = None,
    ) -> list[Run]:
        """Fast O(active) query for currently queued or running runs."""
        wid = workspace.id if isinstance(workspace, Checkout) else workspace
        entries = pool.reconcile_active(self.store, resource=resource)
        out: list[Run] = []
        for entry in entries:
            if wid is not None and entry.get("workspace") != wid:
                continue
            if group is not None and entry.get("group") != group:
                continue
            out.append(Run.from_dict(self.store.load_run(entry["id"]), store=self.store))
        return out

    def runs(
        self,
        *,
        node: str | Node | None = None,
        resource: str | None = None,
        status: str | None = None,
        workspace: str | Checkout | None = None,
        group: str | None = None,
        kind: str | None = None,
        session_id: str | None = None,
        active_only: bool = False,
        limit: int | None = None,
    ) -> list[Run]:
        """Runs matching every filter, oldest first; `limit` keeps the newest N."""
        nid = node.id if isinstance(node, Node) else node
        wid = workspace.id if isinstance(workspace, Checkout) else workspace
        if active_only:
            recs = [self.store.load_run(e["id"]) for e in pool.reconcile_active(self.store, resource=resource)]
        else:
            recs = pool.reconcile_history(self.store)
        rids: list[str] = []
        for rec in recs:
            if resource is not None and rec.get("resource") != resource:
                continue
            if nid is not None and rec.get("node") != nid:
                continue
            if status is not None and rec.get("status") != status:
                continue
            if wid is not None and rec.get("workspace") != wid:
                continue
            if group is not None and rec.get("group") != group:
                continue
            if kind is not None and rec.get("kind", "candidate") != kind:
                continue
            if session_id is not None and str((rec.get("agent") or {}).get("session_id") or "") != session_id:
                continue
            rids.append(rec["id"])
        if limit is not None and limit > 0:
            rids = rids[-limit:]
        return [Run.from_dict(self.store.load_run(rid), store=self.store) for rid in rids]

    def wait(
        self,
        runs: Run | str | Iterable[Run | str] | None = None,
        *,
        any_one: bool = False,
        fail_fast: bool = False,
        timeout: float | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        progress_interval: float = 15.0,
    ) -> list[Run]:
        if runs is None:
            rids = [r.id for r in self.active_runs()]
        elif isinstance(runs, (Run, str)):
            rids = [runs.id if isinstance(runs, Run) else runs]
        else:
            rids = [r.id if isinstance(r, Run) else r for r in runs]
        if not rids:
            return []
        recs = pool.wait_runs(
            self.store,
            rids,
            any_one=any_one,
            fail_fast=fail_fast,
            timeout=timeout,
            on_event=on_event,
            progress_interval=progress_interval,
        )
        return [Run.from_dict(r, store=self.store) for r in recs]

    def kill(self, run: Run | str) -> Run:
        return self.kill_all([run])[0]

    def kill_all(self, runs: Iterable[Run | str]) -> list[Run]:
        """Kill `runs` together and return their final records; finished runs are left as they are."""
        rids = [r.id if isinstance(r, Run) else r for r in runs]
        for rid in rids:
            self.store.load_run(rid)  # Reject a bad id before anything is killed.
        pool.kill_runs(self.store, rids)
        return [Run.from_dict(self.store.load_run(rid), store=self.store) for rid in rids]

    def kill_matching(
        self,
        *,
        queued_only: bool = True,
        resource: str | None = None,
        group: str | None = None,
        node: str | Node | None = None,
        workspace: str | Checkout | None = None,
        session_id: str | None = None,
        stale: bool = False,
    ) -> list[Run]:
        nid = node.id if isinstance(node, Node) else node
        wid = workspace.id if isinstance(workspace, Checkout) else workspace
        nodes_in: set[str] | None = None
        if stale:
            all_nodes = self.store.all_nodes()
            fr = frontier_mod.compute_frontier(
                all_nodes, self.store.run_history(self.cfg.objective.metrics), self.cfg
            )
            nodes_in = frontier_mod.find_stale_nodes(all_nodes, frontier_ids={e.node_id for e in fr.frontier})
            if not nodes_in:
                return []
        recs = pool.kill_matching(
            self.store,
            queued_only=queued_only,
            resource=resource,
            group=group,
            node=nid,
            workspace=wid,
            session_id=session_id,
            nodes_in=nodes_in,
        )
        return [Run.from_dict(r, store=self.store) for r in recs]

    def diff(
        self,
        a: str | Node | None = None,
        b: str | Node | None = None,
        stat: bool = False,
        paths: list[str] | None = None,
    ) -> str:
        if a is None:
            raise UrError("Specify a node (diffed against its first parent) or two nodes.")
        a_id = a.id if isinstance(a, Node) else a
        node_a = self.store.load_node(a_id)
        if b is None:
            parents = node_a.get("parents") or []
            left = self.store.load_node(parents[0])["commit"] if parents else EMPTY_TREE
            right = node_a["commit"]
        else:
            b_id = b.id if isinstance(b, Node) else b
            left = node_a["commit"]
            right = self.store.load_node(b_id)["commit"]
        return self.store.diff(left, right, stat=stat, paths=paths)

    def frontier(self, *, metrics_override: dict[str, str] | None = None) -> FrontierReport:
        """Compute Pareto frontier, baseline deltas, plateau stats, and scaling/control inversions."""
        return frontier_mod.compute_frontier(
            self.store.all_nodes(),
            self.store.run_history(metrics_override or self.cfg.objective.metrics),
            self.cfg,
            directions_override=metrics_override,
        )

    def pulse(self, *, session_id: str | None = None, include_gc: bool = False) -> HealthReport:
        """Compute the 1:100 compressed health, progress, and anti-spiral telemetry report."""
        reclaimable: int | None = None
        if include_gc:
            reclaimable = self.gc(dry_run=True).reclaimed_bytes
        return diagnostics.analyze_health(
            self.store,
            self.cfg,
            session_id=session_id,
            reclaimable_bytes=reclaimable,
        )

    def check(self, ref: str | Node | Checkout | None = None) -> dict[str, Any]:
        """Run configured `[invariants].checks` on a checkout or materialized node and record verdict."""
        if not self.cfg.invariants.checks:
            return {"ok": True, "passed": [], "failed": [], "skipped": []}
        if isinstance(ref, Checkout):
            res = ref.check()
            # Stamp head node if checkout is clean.
            if not ref.dirty_files():
                data = self.store.load_node(ref.head)
                data["checks"] = res
                self.store.save_node(data)
            return res
        if ref is None:
            return self.checkout(self.root).check()
        nid = ref.id if isinstance(ref, Node) else ref
        node_data = self.store.load_node(nid)
        with tempfile.TemporaryDirectory(dir=self.store.tmp()) as d:
            tmp_dir = Path(d)
            self.store.materialize(node_data["commit"], tmp_dir)
            self._link_shared(tmp_dir)
            res = invariants.run_checks(tmp_dir, self.cfg.invariants.checks)
        node_data["checks"] = res
        self.store.save_node(node_data)
        return res

    def gc(
        self,
        *,
        dry_run: bool = True,
        keep_days: float = 7.0,
        prune_killed: bool = True,
        prune_failed: bool = True,
        prune_unmounted_open: bool = False,
    ) -> GcReport:
        """Preview or execute lineage-safe artifact & tmp cleanup."""
        return gc_mod.collect_garbage(
            self.store,
            self.cfg,
            dry_run=dry_run,
            keep_days=keep_days,
            prune_killed=prune_killed,
            prune_failed=prune_failed,
            prune_unmounted_open=prune_unmounted_open,
        )

    def trace(
        self,
        ref: str | Node | Run,
        *,
        grep: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if isinstance(ref, Node):
            agent = ref.agent
            cutoff: float | None = ref.created_at
        elif isinstance(ref, Run):
            agent = ref.agent
            cutoff = ref.finished_at or ref.started_at or ref.created_at
        elif isinstance(ref, str):
            if NODE_ID.match(ref):
                n = self.node(ref)
                agent = n.agent
                cutoff = n.created_at
            elif RUN_ID.match(ref):
                r = self.run_info(ref)
                agent = r.agent
                cutoff = r.finished_at or r.started_at or r.created_at
            else:
                raise UrError(f"{ref!r} is not a node id (n<k>) or run id (r<m>).")
        else:
            raise UrError(f"Unsupported trace reference: {ref!r}.")
        return trace.read_trace(agent, cutoff=cutoff, grep=grep, limit=limit)

    def export(self, node: str | Node, dest: str | Path | None = None) -> Path:
        nid = node.id if isinstance(node, Node) else node
        node_data = self.store.load_node(nid)
        out = self.root if dest is None else Path(dest).expanduser().resolve()
        if out.exists() and not out.is_dir():
            raise UrError(f"{out} exists and is not a directory.")
        self.store.materialize(node_data["commit"], out)
        for rel, rid in (node_data.get("mounts") or {}).items():
            art = self.store.artifacts_dir(rid)
            if not art.is_dir():
                continue
            dst = out / rel
            if dst.is_symlink() or dst.exists():
                remove_path(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(art, dst)
            make_writable(dst)
        # Keep the root checkout head synchronized when exporting back to project root.
        if out == self.root and self.store.ws_meta_path("_root").is_file():
            with self.store.ws_lock("_root"):
                meta = self.store.load_ws("_root")
                meta["head"] = nid
                meta["updated_at"] = now()
                self.store.save_ws(meta)
        return out

    def status(self) -> dict[str, Any]:
        nodes = self.nodes()
        counts = {s: 0 for s in NODE_STATUSES}
        for n in nodes:
            counts[n.status] = counts.get(n.status, 0) + 1
        resources = pool.resource_occupancy(self.store, self.cfg)
        workspaces = [
            {
                "id": m["id"],
                "name": m.get("name", m["id"]),
                "head": m["head"],
                "base": m["base"],
                "path": str(self.store.ws_path(m["id"])),
            }
            for m in self.store.all_ws()
        ]
        active = [r.to_dict() for r in self.active_runs()]
        health = diagnostics.analyze_health(self.store, self.cfg)
        return {
            "scope": "project",
            "project": str(self.root),
            "store": str(self.store.root),
            "nodes": {"total": len(nodes), **counts},
            "resources": resources,
            "active_runs": active,
            "workspaces": workspaces,
            "frontier": health.frontier.to_dict(),
            "alerts": [a.to_dict() for a in health.alerts],
        }


# ---------------------------------------------------------------------------
# Top-level entry points
# ---------------------------------------------------------------------------


def init(path: str | Path = ".", *, store_root: str | Path | None = None) -> Project:
    """Initialize a project with `.ur/config.toml`, external store, and root snapshot `n0`."""
    project = Path(path).expanduser().resolve()
    if find_workspace(project) is not None:
        raise UrError("Cannot run `ur init` inside a workspace.")
    project.mkdir(parents=True, exist_ok=True)

    cfg_path = project / ".ur" / "config.toml"
    cfg_store_str = str(Path(store_root).expanduser().resolve()) if store_root is not None else None
    if cfg_path.is_file():
        existing_cfg = load_config(
            project,
            store_root_override=Path(store_root).expanduser().resolve() if store_root is not None else None,
        )
        if (existing_cfg.store_root / "nodes" / "n0.json").is_file():
            raise UrError(f"Already initialized at {cfg_path}.")
    else:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(render_config(project, store_root=cfg_store_str), encoding="utf-8")

    cfg = load_config(
        project,
        store_root_override=Path(store_root).expanduser().resolve() if store_root is not None else None,
    )
    store = Store(cfg.store_root)
    store.ensure(git_common_root(project))

    if not store.node_path("n0").is_file():
        patterns = [".ur/", ".git/", f"/{MARKER}"] + list(cfg.workspace.exclude)
        for rel in cfg.workspace.shared:
            norm = rel.strip("/")
            if norm:
                patterns.extend([f"/{norm}", f"/{norm}/"])
        matcher = PathMatcher(patterns)
        tree = store.snapshot(project, matcher, cfg.workspace.max_file_mb, cfg.workspace.max_total_mb)
        commit = store.commit(tree, [], "n0: initial snapshot")
        store.keep("n0", commit)
        store.save_node({
            "id": "n0",
            "parents": [],
            "commit": commit,
            "tree": tree,
            "status": "open",
            "note": "initial snapshot",
            "tags": {},
            "mounts": {},
            "files_changed": [],
            "diff_stat": {"files": 0, "insertions": 0, "deletions": 0},
            "checks": None,
            "agent": trace.detect_agent(project),
            "created_at": now(),
        })

    return Project(project, store_root=cfg.store_root)


def open_project(path: str | Path = ".") -> Project:
    """Open the `ur` Project from the project root, any subdirectory, git worktree, or workspace."""
    start = Path(path).expanduser().resolve()
    ws_found = find_workspace(start)
    if ws_found is not None:
        _, marker = ws_found
        store_root = Path(marker["root"]).resolve()
        store = Store(store_root)
        return Project(store.project_path(), store_root=store_root)
    proj = find_project(start)
    if proj is not None:
        return Project(proj)
    raise UrError("No ur project found here. Run `ur init` to initialize one.")


def current_workspace(path: str | Path = ".") -> Workspace | None:
    """Return the active isolated `ur fork` Workspace if `path` is inside one, else None."""
    start = Path(path).expanduser().resolve()
    ws_found = find_workspace(start)
    if ws_found is None:
        return None
    _, marker = ws_found
    store_root = Path(marker["root"]).resolve()
    store = Store(store_root)
    proj = Project(store.project_path(), store_root=store_root)
    return Workspace(proj, str(marker["id"]))


def current_checkout(path: str | Path = ".") -> Checkout:
    """Return the active Checkout for `path` (an isolated Workspace, git worktree, or project root)."""
    start = Path(path).expanduser().resolve()
    ws = current_workspace(start)
    if ws is not None:
        return ws
    proj = open_project(start)
    return proj.checkout(start)
