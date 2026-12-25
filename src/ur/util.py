"""Small helpers shared across ur."""

from __future__ import annotations

import contextlib
import datetime as _dt
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Iterator


class UrError(Exception):
    """An error whose message is meant for whoever ran ur."""


def now() -> float:
    return time.time()


def clock(ts: float) -> str:
    """Local wall-clock time, like 14:20."""
    return _dt.datetime.fromtimestamp(ts).strftime("%H:%M")


def human_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 0:
        seconds = 0.0
    if seconds < 10:
        return f"{seconds:.2f}s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    whole = int(round(seconds))
    minutes, secs = divmod(whole, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s" if minutes < 10 else f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def human_bytes(nbytes: int | float | None) -> str:
    if nbytes is None:
        return "0 B"
    val = float(max(0, nbytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(val)} B"
            return f"{val:.1f} {unit}" if val < 100 else f"{val:.0f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TB"


def dir_size(path: Path) -> int:
    """Compute disk bytes under `path` (does not follow symlinks)."""
    if path.is_symlink() or not path.exists():
        return 0
    if path.is_file():
        with contextlib.suppress(OSError):
            return path.stat().st_size
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                with contextlib.suppress(OSError):
                    total += os.lstat(p).st_size
    return total


def fmt_num(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


_INT_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")


def auto_cast(raw: str) -> Any:
    """Cast CLI string values to bool, int, float, or str."""
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.match(raw):
        return int(raw)
    try:
        val = float(raw)
    except ValueError:
        return raw
    if math.isfinite(val):
        return val
    return raw


def parse_kv(items: Iterable[str], *, cast: bool = True, flag: str = "option") -> dict[str, Any]:
    """Parse repeatable `k=v` CLI arguments."""
    out: dict[str, Any] = {}
    for raw in items:
        if "=" not in raw:
            raise UrError(f"{flag} expects KEY=VALUE, got {raw!r}.")
        key, val = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise UrError(f"{flag} key cannot be empty in {raw!r}.")
        out[key] = auto_cast(val) if cast else val
    return out


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any, *, indent: int | None = 2) -> None:
    """Write JSON atomically, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=indent, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """An exclusive advisory lock on path, held for the with-block."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        force_rmtree(path)


def make_read_only(path: Path) -> None:
    """Drop write permission on everything under path (links are left alone)."""
    if path.is_symlink() or not path.exists():
        return
    if path.is_file():
        path.chmod(path.stat().st_mode & ~0o222)
        return
    for dirpath, _, filenames in os.walk(path, topdown=False):
        for name in filenames:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o222)
        os.chmod(dirpath, os.stat(dirpath).st_mode & ~0o222)


def make_writable(path: Path) -> None:
    if path.is_symlink() or not path.exists():
        return
    if path.is_file():
        path.chmod(path.stat().st_mode | 0o200)
        return
    for dirpath, _, filenames in os.walk(path):
        os.chmod(dirpath, os.stat(dirpath).st_mode | 0o700)
        for name in filenames:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode | 0o200)


def force_rmtree(path: Path) -> None:
    """rmtree that also removes read-only trees."""
    if path.is_symlink():
        path.unlink()
        return
    if not path.exists():
        return
    for dirpath, _, _ in os.walk(path):
        with contextlib.suppress(OSError):
            os.chmod(dirpath, os.stat(dirpath).st_mode | 0o700)
    shutil.rmtree(path, ignore_errors=True)


def wrap_command(wrap: str, cmd: str) -> str:
    """Put cmd inside a shell wrapper template: {cmd} raw, {qcmd} shell-quoted."""
    if not wrap:
        return cmd
    if "{cmd}" not in wrap and "{qcmd}" not in wrap:
        return f"{wrap} {cmd}"
    return wrap.replace("{qcmd}", shlex.quote(cmd)).replace("{cmd}", cmd)


def normalize_rel_path(raw: str, *, label: str = "path") -> str:
    """Normalize and validate a relative path inside a workspace/project."""
    s = raw.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    if not s or s == ".":
        raise UrError(f"{label} cannot be empty.")
    p = Path(s)
    if p.is_absolute() or ".." in p.parts:
        raise UrError(f"{label} ({raw!r}) must be a relative path inside the workspace.")
    if p.parts[0] in (".ur", ".git", ".ur-workspace"):
        raise UrError(f"{label} ({raw!r}) cannot target reserved path {p.parts[0]!r}.")
    return p.as_posix()


_WS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_workspace_name(name: str) -> str:
    if not _WS_NAME_RE.match(name) or name in (".", ".."):
        raise UrError(
            f"Invalid workspace name {name!r}: use letters, digits, '.', '_' or '-' (starting with a letter or digit)."
        )
    return name


_ID_PARTS_RE = re.compile(r"^([a-zA-Z]+)(\d+)$")


def id_sort_key(item_id: str) -> tuple[str, int, str]:
    m = _ID_PARTS_RE.match(item_id)
    if m:
        return (m.group(1), int(m.group(2)), item_id)
    return ("~", 0, item_id)


def _glob_regex(pattern: str) -> str:
    out: list[str] = []
    i, n = 0, len(pattern)
    while i < n:
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("/**", i) and i + 3 == n:
            out.append("(?:/.*)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        elif pattern[i] == "[" and "]" in pattern[i + 1 :]:
            j = pattern.index("]", i + 1)
            body = pattern[i + 1 : j]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = j + 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "".join(out)


class PathMatcher:
    """Paths matched by .gitignore-style patterns.

    A pattern without a slash matches a name at any depth; a leading or inner slash
    anchors it to the root; a trailing slash matches directories only. `**` crosses
    directories. Negations (`!`) aren't supported and are ignored.
    """

    def __init__(self, patterns: Iterable[str]):
        self.rules: list[tuple[re.Pattern[str], bool, bool]] = []
        for raw in patterns:
            pattern = raw.strip()
            if not pattern or pattern.startswith(("#", "!")):
                continue
            dir_only = pattern.endswith("/")
            pattern = pattern.rstrip("/")
            anchored = pattern.startswith("/") or "/" in pattern
            pattern = pattern.lstrip("/")
            if pattern:
                self.rules.append((re.compile(_glob_regex(pattern) + r"\Z"), anchored, dir_only))

    def match(self, rel: str, is_dir: bool) -> bool:
        name = rel.rsplit("/", 1)[-1]
        for regex, anchored, dir_only in self.rules:
            if dir_only and not is_dir:
                continue
            if regex.match(rel if anchored else name):
                return True
        return False

    def match_path(self, rel: str) -> bool:
        """Whether a file path, or any directory above it, matches."""
        parts = rel.split("/")
        for i in range(1, len(parts)):
            if self.match("/".join(parts[:i]), True):
                return True
        return self.match(rel, False)


def list_files(root: Path, matcher: PathMatcher) -> list[str]:
    """Relative paths of the files and symlinks under root that matcher doesn't exclude."""
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        prefix = "" if rel_dir == "." else rel_dir + "/"
        keep = []
        for name in dirnames:
            rel = prefix + name
            if matcher.match(rel, True):
                continue
            if (Path(dirpath) / name).is_symlink():
                out.append(rel)
                continue
            keep.append(name)
        dirnames[:] = sorted(keep)
        for name in filenames:
            rel = prefix + name
            if not matcher.match(rel, False):
                out.append(rel)
    return sorted(out)
