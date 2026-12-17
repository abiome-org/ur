"""Rich, domain-free metric extraction, flattening, and lookup for ur runs."""

from __future__ import annotations

import contextlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .util import auto_cast

_SCALAR_TYPES = (int, float, str, bool, type(None))
_METRIC_LINE_RE = re.compile(r"^\s*UR_METRIC:\s*(.+?)\s*$")
_KV_TOKEN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.\-/]*)=([^\s,]+)")


def is_valid_metrics_obj(obj: Any, *, max_depth: int = 4) -> bool:
    """Return True if `obj` is a non-empty JSON object of scalars or bounded nested dicts."""
    if not isinstance(obj, dict) or not obj:
        return False
    return _valid_mapping(obj, depth=0, max_depth=max_depth)


def _valid_mapping(obj: dict[Any, Any], *, depth: int, max_depth: int) -> bool:
    if depth > max_depth:
        return False
    for k, v in obj.items():
        if not isinstance(k, str) or not k:
            return False
        if isinstance(v, _SCALAR_TYPES):
            continue
        if isinstance(v, dict):
            if not _valid_mapping(v, depth=depth + 1, max_depth=max_depth):
                return False
            continue
        return False
    return True


def flatten_metrics(metrics: dict[str, Any], *, prefix: str = "") -> dict[str, Any]:
    """Flatten nested metric dicts using dot notation while preserving scalar entries."""
    out: dict[str, Any] = {}
    for k, v in metrics.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_metrics(v, prefix=key))
        elif isinstance(v, _SCALAR_TYPES):
            out[key] = v
    return out


def lookup_metric(metrics: dict[str, Any], key: str) -> tuple[bool, Any]:
    """Look up a metric by exact key, dotted path, or flattened key."""
    if key in metrics and not isinstance(metrics[key], dict):
        return True, metrics[key]
    if "." in key:
        cur: Any = metrics
        found = True
        for part in key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                found = False
                break
        if found and not isinstance(cur, dict):
            return True, cur
    flat = flatten_metrics(metrics)
    if key in flat:
        return True, flat[key]
    return False, None


def _parse_metric_lines(text: str) -> dict[str, Any]:
    """Parse explicit `UR_METRIC: {...}` or `UR_METRIC: k=v ...` lines from stdout."""
    out: dict[str, Any] = {}
    for line in text.splitlines():
        m = _METRIC_LINE_RE.match(line)
        if not m:
            continue
        body = m.group(1).strip()
        if body.startswith("{") and body.endswith("}"):
            with contextlib.suppress(Exception):
                parsed = json.loads(body)
                if is_valid_metrics_obj(parsed):
                    out.update(parsed)
                    continue
        for k, v in _KV_TOKEN_RE.findall(body):
            out[k] = auto_cast(v)
    return out


def _parse_trailing_stdout_json(tail: str) -> dict[str, Any]:
    """Capture a trailing JSON object near the end of stdout (single or multi-line).

    Tolerates up to 5 non-JSON trailing lines (e.g. shell cleanup messages or timing footers).
    """
    lines = [ln for ln in tail.splitlines() if ln.strip() and not ln.startswith("$ ")]
    if not lines:
        return {}

    # Scan backwards over the final few lines to tolerate trailing cleanup output.
    max_back = min(6, len(lines))
    for end_idx in range(len(lines) - 1, len(lines) - 1 - max_back, -1):
        last = lines[end_idx].strip()
        if last.startswith("{") and last.endswith("}"):
            with contextlib.suppress(Exception):
                parsed = json.loads(last)
                if is_valid_metrics_obj(parsed):
                    return parsed
        if last == "}":
            joined = "\n".join(lines[: end_idx + 1])
            start_idx = joined.rfind("\n{")
            candidate = (
                joined[start_idx + 1 :]
                if start_idx != -1
                else (joined if joined.lstrip().startswith("{") else "")
            )
            if candidate:
                with contextlib.suppress(Exception):
                    parsed = json.loads(candidate)
                    if is_valid_metrics_obj(parsed):
                        return parsed
    return {}


def _read_log_tail(log_path: Path, max_bytes: int = 65536) -> str:
    if not log_path.is_file():
        return ""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def extract_metrics(metrics_path: Path, log_path: Path) -> dict[str, Any]:
    """Extract structured metrics from `$UR_METRICS`, `UR_METRIC:` lines, or trailing stdout JSON."""
    if metrics_path.is_file():
        try:
            raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as e:
            with open(log_path, "ab") as f:
                f.write(f"\n[ur] Warning: could not parse $UR_METRICS JSON: {e}\n".encode())
            return {}
        if not isinstance(raw, dict):
            with open(log_path, "ab") as f:
                f.write(b"\n[ur] Warning: $UR_METRICS must contain a JSON object; ignoring.\n")
            return {}
        return raw

    tail = _read_log_tail(log_path)
    if not tail:
        return {}
    explicit = _parse_metric_lines(tail)
    if explicit:
        return explicit
    return _parse_trailing_stdout_json(tail)
