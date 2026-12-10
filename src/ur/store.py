"""External store & bare git repository plumbing for ur v2.

External store layout (lock-free across parallel workers):
    project                     path back to the project root
    counter + lock              atomic integer sequences for n1.., r1.., w1..
    code.git/                   bare git repo; every node pinned at refs/ur/<nid>
    nodes/<nid>.json            atomic JSON per research node
    runs/<rid>/
        run.json                atomic JSON per run
        run.lock                per-run lock (runner <-> kill/reconcile)
        run.log                 combined stdout/stderr log
        artifacts/              output artifacts (read-only after run completes)
    slots/<resource>/<idx>.lock kernel fcntl.flock slot files
    ws/<wid>/                   workspace checkouts (contain .ur-workspace)
    meta/<wid>.json             workspace metadata
    meta/<wid>.lock             per-workspace lock
    tmp/<rid>/                  ephemeral run checkouts
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from .util import PathMatcher, UrError, id_sort_key, list_files, locked, read_json, write_json

NODE_ID = re.compile(r"^n\d+$")
RUN_ID = re.compile(r"^r\d+$")

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "ur",
    "GIT_AUTHOR_EMAIL": "ur@localhost",
    "GIT_COMMITTER_NAME": "ur",
    "GIT_COMMITTER_EMAIL": "ur@localhost",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
}


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.git_dir = self.root / "code.git"

    # Layout paths.

    def project_file(self) -> Path:
        return self.root / "project"

    def nodes_dir(self) -> Path:
        return self.root / "nodes"

    def node_path(self, nid: str) -> Path:
        return self.nodes_dir() / f"{nid}.json"

    def runs_dir(self) -> Path:
        return self.root / "runs"

    def run_dir(self, rid: str) -> Path:
        return self.runs_dir() / rid

    def run_json(self, rid: str) -> Path:
        return self.run_dir(rid) / "run.json"

    def run_log(self, rid: str) -> Path:
        return self.run_dir(rid) / "run.log"

    def run_lock(self, rid: str) -> AbstractContextManager[None]:
        return locked(self.run_dir(rid) / "run.lock")

    def artifacts_dir(self, rid: str) -> Path:
        return self.run_dir(rid) / "artifacts"

    def slot_lock_path(self, resource: str, idx: int) -> Path:
        return self.root / "slots" / resource / f"{idx}.lock"

    def ws_path(self, wid: str) -> Path:
        return self.root / "ws" / wid

    def ws_meta_path(self, wid: str) -> Path:
        return self.root / "meta" / f"{wid}.json"

    def ws_lock(self, wid: str) -> AbstractContextManager[None]:
        return locked(self.root / "meta" / f"{wid}.lock")

    def tmp(self) -> Path:
        path = self.root / "tmp"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run_tmp_dir(self, rid: str) -> Path:
        return self.tmp() / rid

    def exists(self) -> bool:
        return (self.git_dir / "HEAD").exists()

    def ensure(self, project: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("nodes", "runs", "slots", "ws", "meta", "tmp"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        if not self.exists():
            subprocess.run(
                ["git", "init", "--bare", "--quiet", str(self.git_dir)],
                check=True,
                env=self._env(),
                capture_output=True,
            )
            self.git("config", "gc.auto", "0")
        self.project_file().write_text(f"{project.resolve()}\n", encoding="utf-8")

    def project_path(self) -> Path:
        try:
            text = self.project_file().read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            raise UrError(f"Store at {self.root} is missing its project pointer.") from None
        return Path(text)

    # Counters.

    def new_id(self, prefix: str) -> str:
        """Atomically mint the next sequential id for prefix (`n`, `r`, or `w`)."""
        with locked(self.root / "lock"):
            path = self.root / "counter"
            counts = read_json(path, default=None)
            if not isinstance(counts, dict):
                counts = {}
            val = int(counts.get(prefix, 0)) + 1
            counts[prefix] = val
            write_json(path, counts)
        return f"{prefix}{val}"

    # Git plumbing.

    def _env(self, index: Path | None = None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(_GIT_ENV)
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        return env

    def git(
        self,
        *args: str,
        work_tree: Path | None = None,
        index: Path | None = None,
        input: str | bytes | None = None,
        text: bool = True,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        cmd = ["git", f"--git-dir={self.git_dir}"]
        if work_tree is not None:
            cmd.append(f"--work-tree={work_tree}")
        cmd += args
        proc = subprocess.run(
            cmd,
            cwd=work_tree or self.root,
            env=self._env(index),
            input=input,
            capture_output=True,
            text=text,
        )
        if check and proc.returncode != 0:
            err = proc.stderr if text else proc.stderr.decode(errors="replace")
            raise UrError(f"git {args[0]} failed: {err.strip()}")
        return proc

    def snapshot(self, src: Path, matcher: PathMatcher, max_file_mb: float, max_total_mb: float) -> str:
        """Store src's files (minus excluded/shared/mounted) and return the git tree sha."""
        files = list_files(src, matcher)
        too_big: list[str] = []
        total = 0
        for rel in files:
            path = src / rel
            if path.is_symlink():
                continue
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            total += size
            if size > max_file_mb * 1e6:
                too_big.append(f"{rel} ({size / 1e6:.1f} MB)")
        if too_big:
            raise UrError(
                f"Files exceed workspace.max_file_mb ({max_file_mb:g} MB). "
                "Add them to workspace.exclude/workspace.shared or store via $UR_ARTIFACTS:\n  "
                + "\n  ".join(too_big)
            )
        if total > max_total_mb * 1e6:
            raise UrError(
                f"Snapshot is {total / 1e6:.1f} MB, over workspace.max_total_mb ({max_total_mb:g} MB). "
                "Exclude or share large data directories in .ur/config.toml."
            )
        with tempfile.TemporaryDirectory(dir=self.tmp()) as d:
            index = Path(d) / "index"
            if files:
                self.git(
                    "update-index",
                    "--add",
                    "-z",
                    "--stdin",
                    work_tree=src,
                    index=index,
                    input="\0".join(files) + "\0",
                )
            return self.git("write-tree", work_tree=src, index=index).stdout.strip()

    def commit(self, tree: str, parents: list[str] | None, message: str) -> str:
        args = ["commit-tree", tree, "-m", message]
        for p in parents or []:
            args += ["-p", p]
        return self.git(*args).stdout.strip()

    def keep(self, nid: str, commit: str) -> None:
        self.git("update-ref", f"refs/ur/{nid}", commit)

    def materialize(self, commit: str, dest: Path) -> None:
        """Write commit's files into dest."""
        dest.mkdir(parents=True, exist_ok=True)
        if not self.files(commit):
            return
        with tempfile.TemporaryDirectory(dir=self.tmp()) as d:
            index = Path(d) / "index"
            self.git("read-tree", commit, work_tree=dest, index=index)
            self.git("checkout-index", "-a", "-f", work_tree=dest, index=index)

    def restore(self, dest: Path, commit: str, matcher: PathMatcher) -> None:
        """Make dest's tracked files match commit: remove extras, write the rest."""
        wanted = self.files(commit)
        for rel in list_files(dest, matcher):
            if rel not in wanted:
                target = dest / rel
                if target.is_symlink() or target.is_file():
                    target.unlink()
        for dirpath, _, _ in os.walk(dest, topdown=False):
            path = Path(dirpath)
            if path != dest and not any(path.iterdir()):
                rel = path.relative_to(dest).as_posix()
                if not matcher.match_path(rel):
                    path.rmdir()
        self.materialize(commit, dest)

    def files(self, treeish: str) -> dict[str, tuple[str, str]]:
        """{path: (mode, blob id)} for every file in a commit or tree."""
        out = self.git("ls-tree", "-r", "-z", "--full-tree", treeish).stdout
        result: dict[str, tuple[str, str]] = {}
        for entry in out.split("\0"):
            if not entry:
                continue
            meta, path = entry.split("\t", 1)
            mode, kind, sha = meta.split()
            if kind == "blob":
                result[path] = (mode, sha)
        return result

    def blob(self, sha: str) -> bytes:
        return self.git("cat-file", "blob", sha, text=False).stdout

    def diff(self, a: str, b: str, stat: bool = False) -> str:
        args = ["diff", "--no-color", "--no-ext-diff"]
        if stat:
            args.append("--stat")
        return self.git(*args, a, b).stdout

    def changed(self, a: str, b: str) -> list[tuple[str, str]]:
        """[(status letter, path)] between two commits or trees."""
        out = self.git("diff", "--name-status", "-z", "--no-renames", a, b).stdout
        parts = [p for p in out.split("\0") if p]
        return list(zip(parts[0::2], parts[1::2]))

    def diff_stat(self, a: str, b: str) -> dict[str, int]:
        """Return {files, insertions, deletions} between two commits or trees."""
        out = self.git("diff", "--numstat", "-z", "--no-renames", a, b).stdout
        files = 0
        insertions = 0
        deletions = 0
        for entry in out.split("\0"):
            if not entry:
                continue
            parts = entry.split("\t", 2)
            if len(parts) < 3:
                continue
            files += 1
            if parts[0].isdigit():
                insertions += int(parts[0])
            if parts[1].isdigit():
                deletions += int(parts[1])
        return {"files": files, "insertions": insertions, "deletions": deletions}

    def merge_base(self, a: str, b: str) -> str | None:
        proc = self.git("merge-base", a, b, check=False)
        if proc.returncode != 0:
            return None
        sha = proc.stdout.strip()
        return sha or None

    # Node records.

    def load_node(self, nid: str) -> dict[str, Any]:
        if not NODE_ID.match(nid or ""):
            raise UrError(f"{nid!r} is not a valid node id (expected n0, n1, ...).")
        data = read_json(self.node_path(nid))
        if not isinstance(data, dict):
            raise UrError(f"No node {nid}.")
        return data

    def save_node(self, node: dict[str, Any]) -> None:
        write_json(self.node_path(node["id"]), node)

    def all_nodes(self) -> list[dict[str, Any]]:
        d = self.nodes_dir()
        if not d.is_dir():
            return []
        nodes: list[dict[str, Any]] = []
        for p in d.glob("n*.json"):
            data = read_json(p)
            if isinstance(data, dict) and data.get("id"):
                nodes.append(data)
        nodes.sort(key=lambda n: id_sort_key(n["id"]))
        return nodes

    # Run records.

    def load_run(self, rid: str) -> dict[str, Any]:
        if not RUN_ID.match(rid or ""):
            raise UrError(f"{rid!r} is not a valid run id (expected r1, r2, ...).")
        data = read_json(self.run_json(rid))
        if not isinstance(data, dict):
            raise UrError(f"No run {rid}.")
        return data

    def save_run(self, run: dict[str, Any]) -> None:
        write_json(self.run_json(run["id"]), run)

    def all_runs(self) -> list[dict[str, Any]]:
        d = self.runs_dir()
        if not d.is_dir():
            return []
        runs: list[dict[str, Any]] = []
        for p in d.glob("r*/run.json"):
            data = read_json(p)
            if isinstance(data, dict) and data.get("id"):
                runs.append(data)
        runs.sort(key=lambda r: id_sort_key(r["id"]))
        return runs

    # Workspace records.

    def load_ws(self, wid: str) -> dict[str, Any]:
        data = read_json(self.ws_meta_path(wid))
        if not isinstance(data, dict):
            raise UrError(f"No workspace {wid}.")
        return data

    def save_ws(self, ws: dict[str, Any]) -> None:
        write_json(self.ws_meta_path(ws["id"]), ws)

    def all_ws(self) -> list[dict[str, Any]]:
        meta = self.root / "meta"
        if not meta.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(meta.glob("*.json")):
            data = read_json(p)
            if isinstance(data, dict) and data.get("id"):
                out.append(data)
        out.sort(key=lambda w: (w.get("created_at", 0.0), id_sort_key(w["id"])))
        return out
