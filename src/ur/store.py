"""External store & bare git repository plumbing for ur.

External store layout (lock-free across parallel workers):
    project                     path back to the project root
    counter + lock              atomic integer sequences for n1.., r1.., w1..
    code.git/                   bare git repo; every node pinned at refs/ur/<nid>
    nodes/<nid>.json            atomic JSON per research node
    active/<rid>.json           O(active) index for queued & running runs
    runs/<rid>/
        run.json                atomic JSON per run
        run.lock                per-run lock (runner <-> kill/reconcile)
        run.log                 combined stdout/stderr log
        heartbeat.json          live execution heartbeat (ts, rss_mb, log_bytes, last_line)
        artifacts/              output artifacts (read-only after run completes)
    history.json                light records of finished runs (cache, safe to delete)
    slots/<resource>/<idx>.lock kernel fcntl.flock slot files
    slots/<resource>/notify     lightweight mtime wakeup hint on slot release
    ws/<wid>/                   isolated workspace checkouts (contain .ur-workspace)
    meta/<cid>.json             checkout metadata (`_root`, `wt-<hash>`, or `<wid>`)
    meta/<cid>.lock             per-checkout lock
    tmp/<rid>/                  ephemeral run checkouts
"""

from __future__ import annotations

import contextlib
import os
import re
import stat
import subprocess
import tempfile
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable, Iterator

from .metrics import lookup_metric
from .util import PathMatcher, UrError, force_rmtree, id_sort_key, list_files, locked, read_json, write_json

NODE_ID = re.compile(r"^n\d+$")
RUN_ID = re.compile(r"^r\d+$")

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

# Paths safe for `git hash-object --stdin-paths`, which reads one per line and unescapes quoted ones.
# A worktree's `.git` file is left for `git update-index` to skip.
_HASHABLE = re.compile(r'(?!")(?!(?:.*/)?\.git$)[^\x00-\x1f\x7f]+')
_HASH_WORKERS = 16

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "ur",
    "GIT_AUTHOR_EMAIL": "ur@localhost",
    "GIT_COMMITTER_NAME": "ur",
    "GIT_COMMITTER_EMAIL": "ur@localhost",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
    # Every run writes a full checkout while it holds its slot. Git still writes small trees with one process.
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "checkout.workers",
    "GIT_CONFIG_VALUE_0": "8",
}

# What filtering, `ur pulse`, the frontier and gc read from a run. Full records can hold megabytes of metrics.
_HISTORY_FIELDS = (
    "id",
    "node",
    "workspace",
    "resource",
    "status",
    "kind",
    "group",
    "coords",
    "invariants",
    "mounts",
    "wall_s",
    "created_at",
    "started_at",
    "finished_at",
    "escaped_snapshot",
)
# Finished runs read one by one before the cache is rewritten.
_HISTORY_BATCH = 32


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

    def heartbeat_path(self, rid: str) -> Path:
        return self.run_dir(rid) / "heartbeat.json"

    def artifacts_dir(self, rid: str) -> Path:
        return self.run_dir(rid) / "artifacts"

    def active_dir(self) -> Path:
        return self.root / "active"

    def active_path(self, rid: str) -> Path:
        return self.active_dir() / f"{rid}.json"

    def slot_lock_path(self, resource: str, idx: int) -> Path:
        return self.root / "slots" / resource / f"{idx}.lock"

    def slot_notify_path(self, resource: str) -> Path:
        return self.root / "slots" / resource / "notify"

    def touch_slot_notify(self, resource: str) -> None:
        p = self.slot_notify_path(resource)
        p.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            p.write_text(f"{os.getpid()}\n", encoding="utf-8")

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

    def run_env_file(self, rid: str) -> Path:
        return self.tmp() / f".env-{rid}.json"

    def exists(self) -> bool:
        return (self.git_dir / "HEAD").exists()

    def ensure(self, project: Path) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("nodes", "runs", "active", "slots", "ws", "meta", "tmp"):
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
        plain: list[str] = []
        for rel in files:
            try:
                st = os.lstat(f"{src}/{rel}")
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            total += st.st_size
            if st.st_size > max_file_mb * 1e6:
                too_big.append(f"{rel} ({st.st_size / 1e6:.1f} MB)")
            if stat.S_ISREG(st.st_mode) and not st.st_mode & 0o111 and _HASHABLE.fullmatch(rel):
                plain.append(rel)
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
        workers = min(_HASH_WORKERS, os.cpu_count() or 1, 1 + len(plain) // 200 + total // 8_000_000)
        if workers > 1:
            # If git refuses any path here, the one-process route below handles it or reports why.
            with contextlib.suppress(UrError):
                return self._write_tree(src, files, self._hash_files(src, plain, workers))
        return self._write_tree(src, files, {})

    def _hash_files(self, src: Path, files: list[str], workers: int) -> dict[str, str]:
        """Store the contents of regular files using several git processes; return each one's blob id."""
        from concurrent.futures import ThreadPoolExecutor  # Slow to import, and most snapshots are too small.

        def store_chunk(chunk: list[str]) -> list[tuple[str, str]]:
            out = self.git("hash-object", "-w", "--stdin-paths", work_tree=src, input="\n".join(chunk) + "\n").stdout
            return list(zip(chunk, out.split(), strict=True))

        chunks = [files[i::workers] for i in range(workers) if files[i::workers]]
        with ThreadPoolExecutor(workers) as threads:
            return {rel: blob for pairs in threads.map(store_chunk, chunks) for rel, blob in pairs}

    def _write_tree(self, src: Path, files: list[str], hashed: dict[str, str]) -> str:
        """Write a git tree of `files`, taking the blobs of non-executable ones in `hashed` as already stored."""
        with tempfile.TemporaryDirectory(dir=self.tmp()) as d:
            index = Path(d) / "index"
            rest = [rel for rel in files if rel not in hashed]
            if rest:
                self.git(
                    "update-index",
                    "--add",
                    "-z",
                    "--stdin",
                    work_tree=src,
                    index=index,
                    input="\0".join(rest) + "\0",
                )
            if hashed:
                entries = "".join(f"100644 {blob}\t{rel}\0" for rel, blob in hashed.items())
                self.git("update-index", "-z", "--index-info", index=index, input=entries)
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

    @contextlib.contextmanager
    def blob_reader(self) -> Iterator[Callable[[str], bytes]]:
        """Yield a function that reads blobs by sha through one long-lived git process."""
        proc = subprocess.Popen(
            ["git", f"--git-dir={self.git_dir}", "cat-file", "--batch"],
            cwd=self.root,
            env=self._env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None
        stdin, stdout = proc.stdin, proc.stdout

        def read(sha: str) -> bytes:
            stdin.write(f"{sha}\n".encode())
            stdin.flush()
            header = stdout.readline().decode().split()  # "<sha> blob <size>", or "<sha> missing"
            if len(header) != 3:
                raise UrError(f"git cat-file failed: {' '.join(header) or 'no reply'}")
            data = stdout.read(int(header[2]))
            stdout.read(1)  # the newline git adds after each object
            return data

        with proc:
            yield read

    def diff(self, a: str, b: str, stat: bool = False, paths: list[str] | None = None) -> str:
        args = ["diff", "--no-color", "--no-ext-diff"]
        if stat:
            args.append("--stat")
        args += [a, b]
        if paths:
            args.append("--")
            args.extend(paths)
        return self.git(*args).stdout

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

    def find_node_by_tree(self, tree: str, mounts: dict[str, str]) -> dict[str, Any] | None:
        """Return the newest existing node matching `(tree, mounts)`, if any."""
        target_mounts = dict(mounts or {})
        for node in reversed(self.all_nodes()):
            if node.get("tree") == tree and dict(node.get("mounts") or {}) == target_mounts:
                return node
        return None

    # Run records & O(active) index.

    def load_run(self, rid: str) -> dict[str, Any]:
        if not RUN_ID.match(rid or ""):
            raise UrError(f"{rid!r} is not a valid run id (expected r1, r2, ...).")
        data = read_json(self.run_json(rid))
        if not isinstance(data, dict):
            raise UrError(f"No run {rid}.")
        return data

    def save_run(self, run: dict[str, Any]) -> None:
        write_json(self.run_json(run["id"]), run)
        status = run.get("status")
        if status in ("queued", "running"):
            self.set_active(run)
        else:
            self.clear_active(run["id"])

    def set_active(self, run: dict[str, Any]) -> None:
        """Maintain the O(active) index entry for a queued or running run."""
        agent = run.get("agent") or {}
        entry = {
            "id": run["id"],
            "node": run.get("node"),
            "workspace": run.get("workspace"),
            "resource": run.get("resource"),
            "slot": run.get("slot"),
            "priority": int(run.get("priority", 0)),
            "status": run.get("status"),
            "kind": run.get("kind", "candidate"),
            "group": run.get("group"),
            "cmd": run.get("cmd", ""),
            "mounts": dict(run.get("mounts") or {}),
            "session_id": agent.get("session_id"),
            "runner": run.get("runner"),
            "unit": run.get("unit"),
            "created_at": float(run.get("created_at", 0.0)),
            "started_at": run.get("started_at"),
        }
        write_json(self.active_path(run["id"]), entry)

    def clear_active(self, rid: str) -> None:
        with contextlib.suppress(FileNotFoundError, OSError):
            self.active_path(rid).unlink()

    def active_runs(self, *, resource: str | None = None) -> list[dict[str, Any]]:
        """Read ONLY currently active (queued/running) runs in O(active) time.

        Lazily bootstraps the index if opened against a pre-existing store without `active/`.
        """
        ad = self.active_dir()
        if not ad.is_dir():
            # Read-only or legacy store: scan once without mutating if unwritable.
            out: list[dict[str, Any]] = []
            for r in self.all_runs():
                if r.get("status") not in ("queued", "running"):
                    continue
                if resource is not None and r.get("resource") != resource:
                    continue
                out.append(r)
            return out
        entries: list[dict[str, Any]] = []
        for p in ad.glob("r*.json"):
            data = read_json(p)
            if not isinstance(data, dict) or not data.get("id"):
                continue
            if resource is not None and data.get("resource") != resource:
                continue
            entries.append(data)
        entries.sort(key=lambda r: id_sort_key(r["id"]))
        return entries

    def write_heartbeat(self, rid: str, data: dict[str, Any]) -> None:
        write_json(self.heartbeat_path(rid), data)

    def read_heartbeat(self, rid: str) -> dict[str, Any] | None:
        data = read_json(self.heartbeat_path(rid))
        return data if isinstance(data, dict) else None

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

    def run_history(self, metric_keys: dict[str, str] | None = None) -> list[dict[str, Any]]:
        """A light record of every run, in id order: `_HISTORY_FIELDS`, who ran it, and the numeric `metric_keys`."""
        d = self.runs_dir()
        if not d.is_dir():
            return []
        path = self.root / "history.json"
        cache = read_json(path, default={})
        keys = set(metric_keys or ())
        cached: dict[str, dict[str, Any]] = {}
        if cache.get("fields") == list(_HISTORY_FIELDS):
            if keys <= set(cache["metric_keys"]):
                cached = cache["runs"]
            keys |= set(cache["metric_keys"])
        finished: dict[str, dict[str, Any]] = {}
        out: list[dict[str, Any]] = []
        parsed = 0
        for rid in os.listdir(d):
            if not RUN_ID.match(rid):
                continue
            try:
                st = os.stat(f"{d}/{rid}/run.json")
            except OSError:
                continue
            # run.json is only ever replaced, so every version has its own inode.
            sig = [st.st_mtime_ns, st.st_size, st.st_ino]
            hit = cached.get(rid)
            if hit is None or hit["sig"] != sig:
                rec = read_json(self.run_json(rid))
                if not isinstance(rec, dict) or not rec.get("id"):
                    continue
                run = {k: rec[k] for k in _HISTORY_FIELDS if k in rec}
                metrics = rec.get("metrics") or {}
                agent = rec.get("agent") or {}
                found = {k: lookup_metric(metrics, k)[1] for k in keys}
                run["metrics"] = {
                    k: v for k, v in found.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                run["has_metrics"] = bool(metrics)
                run["agent"] = {k: agent.get(k) for k in ("harness", "session_id", "model")}
                hit = {"sig": sig, "run": run}
                parsed += 1
            if hit["run"].get("status") not in ("queued", "running"):
                finished[rid] = hit
            out.append(hit["run"])
        if parsed > _HISTORY_BATCH:
            with contextlib.suppress(OSError):  # The store may be read-only.
                write_json(
                    path, {"fields": _HISTORY_FIELDS, "metric_keys": sorted(keys), "runs": finished}, indent=None
                )
        out.sort(key=lambda r: id_sort_key(r["id"]))
        return out

    # Checkout & workspace records.

    def load_ws(self, wid: str) -> dict[str, Any]:
        data = read_json(self.ws_meta_path(wid))
        if not isinstance(data, dict):
            raise UrError(f"No workspace {wid}.")
        return data

    def save_ws(self, ws: dict[str, Any]) -> None:
        write_json(self.ws_meta_path(ws["id"]), ws)

    def remove_ws(self, wid: str) -> None:
        ws_dir = self.ws_path(wid)
        if ws_dir.exists() or ws_dir.is_symlink():
            force_rmtree(ws_dir)
        with contextlib.suppress(FileNotFoundError, OSError):
            self.ws_meta_path(wid).unlink()
        with contextlib.suppress(FileNotFoundError, OSError):
            (self.root / "meta" / f"{wid}.lock").unlink()

    def all_ws(self) -> list[dict[str, Any]]:
        """Return metadata for isolated `ur fork` workspaces (excludes live project/worktree checkouts)."""
        meta = self.root / "meta"
        if not meta.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for p in sorted(meta.glob("*.json")):
            data = read_json(p)
            if not isinstance(data, dict) or not data.get("id"):
                continue
            if data.get("kind") in ("root", "worktree") or str(data["id"]).startswith(("_root", "wt-")):
                continue
            out.append(data)
        out.sort(key=lambda w: (w.get("created_at", 0.0), id_sort_key(w["id"])))
        return out
