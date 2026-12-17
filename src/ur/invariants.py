"""Domain-free, non-gatekeeping invariant evaluation (metric bounds + fast shell checks).

Invariants never block exploration or lock files. Instead they stamp structured
pass/fail verdicts onto runs and nodes and filter violating candidates out of
the valid Pareto frontier so shortcuts cannot masquerade as progress.
"""

from __future__ import annotations

import operator
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .metrics import lookup_metric
from .util import UrError, auto_cast

_BOUND_RE = re.compile(
    r"^\s*(?:(require)\s+)?([A-Za-z_][A-Za-z0-9_.\-/]*)\s*(==|!=|<=|>=|<|>)\s*(.+?)\s*$"
)

_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@dataclass(frozen=True)
class BoundRule:
    raw: str
    key: str
    op: str
    target: Any
    required: bool = False


@dataclass(frozen=True)
class CheckSpec:
    name: str
    cmd: str
    timeout: float = 15.0
    on_save: bool = False


def _parse_literal(raw: str) -> Any:
    s = raw.strip()
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        return s[1:-1]
    if s.lower() in ("null", "none"):
        return None
    return auto_cast(s)


def parse_bound(expr: str) -> BoundRule:
    """Parse a safe metric bound like `'eval_ms <= 500'` or `'require head_params == 0'`."""
    m = _BOUND_RE.match(expr)
    if not m:
        raise UrError(
            f"Invalid invariant bound {expr!r}. Expected '[require] <metric> <op> <value>' "
            "(ops: ==, !=, <, <=, >, >=)."
        )
    req_tok, key, op, val_raw = m.groups()
    return BoundRule(
        raw=expr.strip(),
        key=key,
        op=op,
        target=_parse_literal(val_raw),
        required=bool(req_tok),
    )


def _compare(actual: Any, op: str, target: Any) -> bool:
    if op in ("==", "!="):
        if isinstance(actual, bool) != isinstance(target, bool):
            return op == "!="
        if isinstance(actual, (int, float)) and isinstance(target, (int, float)):
            return _OPS[op](float(actual), float(target))
        return _OPS[op](actual, target)
    if isinstance(actual, bool) or isinstance(target, bool):
        return False
    if isinstance(actual, (int, float)) and isinstance(target, (int, float)):
        return _OPS[op](float(actual), float(target))
    if isinstance(actual, str) and isinstance(target, str):
        return _OPS[op](actual, target)
    return False


def evaluate_bounds(
    metrics: dict[str, Any],
    bounds: list[BoundRule],
    *,
    enforce_required: bool = True,
) -> dict[str, Any]:
    """Evaluate all configured bound rules against a run's metrics."""
    passed: list[str] = []
    failed: list[dict[str, Any]] = []
    skipped: list[str] = []

    for rule in bounds:
        found, actual = lookup_metric(metrics, rule.key)
        if not found:
            if rule.required and enforce_required:
                failed.append({
                    "rule": rule.raw,
                    "reason": f"missing required metric {rule.key!r}",
                })
            else:
                skipped.append(rule.raw)
            continue
        if _compare(actual, rule.op, rule.target):
            passed.append(rule.raw)
        else:
            failed.append({
                "rule": rule.raw,
                "actual": actual,
                "reason": f"{rule.key}={actual!r} failed {rule.op} {rule.target!r}",
            })

    return {
        "ok": not failed,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
    }


def run_checks(
    work_dir: Path,
    checks: list[CheckSpec],
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run configured fast shell checks in `work_dir` and return structured verdicts."""
    passed: list[str] = []
    failed: list[dict[str, Any]] = []
    run_env = dict(env) if env is not None else None

    for chk in checks:
        try:
            proc = subprocess.run(
                chk.cmd,
                shell=True,
                cwd=str(work_dir),
                env=run_env,
                capture_output=True,
                text=True,
                timeout=chk.timeout,
            )
            if proc.returncode == 0:
                passed.append(chk.name)
            else:
                combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
                lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
                detail = lines[-1][:200] if lines else f"exit {proc.returncode}"
                failed.append({
                    "rule": chk.name,
                    "exit": proc.returncode,
                    "reason": detail,
                })
        except subprocess.TimeoutExpired:
            failed.append({
                "rule": chk.name,
                "exit": None,
                "reason": f"timed out after {chk.timeout:g}s",
            })
        except OSError as e:
            failed.append({
                "rule": chk.name,
                "exit": None,
                "reason": str(e),
            })

    return {
        "ok": not failed,
        "passed": passed,
        "failed": failed,
        "skipped": [],
    }


def invariants_ok(verdict: dict[str, Any] | None) -> bool:
    """Return True if an invariant verdict has zero failures (or none was recorded)."""
    if not verdict:
        return True
    if "ok" in verdict:
        return bool(verdict["ok"])
    return not bool(verdict.get("failed"))
