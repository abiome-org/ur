"""Project configuration (.ur/config.toml), hardware detection, and discovery."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .invariants import BoundRule, CheckSpec, parse_bound
from .util import UrError, normalize_rel_path, read_json

MARKER = ".ur-workspace"
DEFAULT_EXCLUDES = ("__pycache__/", "*.pyc", ".venv/")


@dataclass
class WorkspaceConfig:
    exclude: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    shared: list[str] = field(default_factory=list)
    protect_venv: bool = True
    max_file_mb: float = 50.0
    max_total_mb: float = 500.0


@dataclass
class ResourceConfig:
    name: str
    slots: list[dict[str, Any]]
    wrap: str = ""
    max_queued: int | None = None
    max_queued_per_session: int | None = None
    fair_share: bool = True
    default_timeout: float | None = None
    stall_timeout: float | None = None

    @property
    def count(self) -> int:
        return len(self.slots)

    @property
    def effective_max_queued(self) -> int:
        if self.max_queued is not None:
            return self.max_queued
        return max(32, self.count * 16)

    @property
    def effective_max_queued_per_session(self) -> int:
        if self.max_queued_per_session is not None:
            return self.max_queued_per_session
        return max(24, self.count * 12)


@dataclass
class ObjectiveConfig:
    metrics: dict[str, str] = field(default_factory=dict)  # key -> "max" | "min"
    primary: str | None = None
    scale_coord: str | None = None
    scale_order: list[str] = field(default_factory=list)

    @property
    def primary_metric(self) -> str | None:
        if self.primary:
            return self.primary
        if self.metrics:
            return next(iter(self.metrics))
        return None


@dataclass
class InvariantsConfig:
    bounds: list[BoundRule] = field(default_factory=list)
    checks: list[CheckSpec] = field(default_factory=list)


@dataclass
class TelemetryConfig:
    plateau_runs: int = 15
    plateau_nodes: int = 12
    open_node_warn: int = 15
    kill_churn_ratio: float = 0.35
    kill_churn_min: int = 6
    diagnostic_spin_runs: int = 12
    stall_warn_s: float = 900.0
    store_bloat_gb: float = 5.0


@dataclass
class Config:
    project: Path
    store_root: Path
    workspace: WorkspaceConfig
    resources: dict[str, ResourceConfig]
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    invariants: InvariantsConfig = field(default_factory=InvariantsConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    def default_resource(self) -> str:
        if "cpu" in self.resources:
            return "cpu"
        return next(iter(self.resources))


def git_common_root(project: Path) -> Path:
    """If `project` is a git worktree (`.git` is a file), return the main repository root."""
    resolved = project.resolve()
    dot_git = resolved / ".git"
    if not dot_git.is_file():
        return resolved
    try:
        text = dot_git.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return resolved
    if not text.startswith("gitdir:"):
        return resolved
    raw_dir = text.split(":", 1)[1].strip()
    gitdir = Path(raw_dir)
    if not gitdir.is_absolute():
        gitdir = (resolved / gitdir).resolve()
    else:
        gitdir = gitdir.resolve()
    # A worktree gitdir lives at `<main_repo>/.git/worktrees/<name>` and has a `commondir` file.
    commondir_file = gitdir / "commondir"
    if commondir_file.is_file():
        try:
            common_raw = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            common_git = Path(common_raw)
            if not common_git.is_absolute():
                common_git = (gitdir / common_git).resolve()
            else:
                common_git = common_git.resolve()
            if common_git.name == ".git" and common_git.parent.is_dir():
                return common_git.parent
        except OSError:
            pass
    return resolved


def default_store_root(project: Path) -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share").expanduser() / "ur"
    canon = git_common_root(project)
    digest = hashlib.sha1(str(canon).encode()).hexdigest()[:8]
    return base / f"{canon.name}-{digest}"


def _resolve_path(project: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else project / path).resolve()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_env_dict(raw: Any, label: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise UrError(f"{label} must be a table of KEY = VALUE pairs.")
    return {str(k): str(v) for k, v in raw.items()}


def _parse_resource(name: str, raw: Any) -> ResourceConfig:
    if not isinstance(raw, dict):
        raise UrError(f".ur/config.toml: [resources.{name}] must be a table.")
    allowed_keys = {
        "slots",
        "env",
        "wrap",
        "max_queued",
        "max_queued_per_session",
        "fair_share",
        "default_timeout",
        "stall_timeout",
    }
    unknown = sorted(set(raw) - allowed_keys)
    if unknown:
        raise UrError(f".ur/config.toml: [resources.{name}] has unknown keys: {', '.join(unknown)}.")
    base_env = _parse_env_dict(raw.get("env"), f"[resources.{name}].env")
    wrap = raw.get("wrap", "")
    if not isinstance(wrap, str):
        raise UrError(f".ur/config.toml: [resources.{name}].wrap must be a string.")
    slots_raw = raw.get("slots")
    if isinstance(slots_raw, int) and not isinstance(slots_raw, bool):
        if slots_raw < 1:
            raise UrError(f".ur/config.toml: [resources.{name}].slots must be >= 1.")
        slots = [{"env": dict(base_env)} for _ in range(slots_raw)]
    elif isinstance(slots_raw, list):
        if not slots_raw:
            raise UrError(f".ur/config.toml: [resources.{name}].slots cannot be empty.")
        slots = []
        for idx, entry in enumerate(slots_raw):
            if not isinstance(entry, dict):
                raise UrError(f".ur/config.toml: [resources.{name}].slots[{idx}] must be a table.")
            extra_keys = sorted(set(entry) - {"env"})
            if extra_keys:
                raise UrError(
                    f".ur/config.toml: [resources.{name}].slots[{idx}] has unknown keys: {', '.join(extra_keys)}."
                )
            slot_env = dict(base_env)
            slot_env.update(_parse_env_dict(entry.get("env"), f"[resources.{name}].slots[{idx}].env"))
            slots.append({"env": slot_env})
    else:
        raise UrError(
            f".ur/config.toml: [resources.{name}].slots must be a positive integer or a list of slot tables."
        )

    max_queued = raw.get("max_queued")
    if max_queued is not None:
        if not isinstance(max_queued, int) or isinstance(max_queued, bool) or max_queued < 0:
            raise UrError(f".ur/config.toml: [resources.{name}].max_queued must be a non-negative integer.")
    max_q_sess = raw.get("max_queued_per_session")
    if max_q_sess is not None:
        if not isinstance(max_q_sess, int) or isinstance(max_q_sess, bool) or max_q_sess < 0:
            raise UrError(
                f".ur/config.toml: [resources.{name}].max_queued_per_session must be a non-negative integer."
            )
    fair_share = raw.get("fair_share", True)
    if not isinstance(fair_share, bool):
        raise UrError(f".ur/config.toml: [resources.{name}].fair_share must be a boolean.")
    default_timeout = raw.get("default_timeout")
    if default_timeout is not None:
        if not _is_number(default_timeout) or default_timeout <= 0:
            raise UrError(f".ur/config.toml: [resources.{name}].default_timeout must be a positive number.")
        default_timeout = float(default_timeout)
    stall_timeout = raw.get("stall_timeout")
    if stall_timeout is not None:
        if not _is_number(stall_timeout) or stall_timeout <= 0:
            raise UrError(f".ur/config.toml: [resources.{name}].stall_timeout must be a positive number.")
        stall_timeout = float(stall_timeout)

    return ResourceConfig(
        name=name,
        slots=slots,
        wrap=wrap,
        max_queued=max_queued,
        max_queued_per_session=max_q_sess,
        fair_share=fair_share,
        default_timeout=default_timeout,
        stall_timeout=stall_timeout,
    )


def _parse_objective(raw: Any, path: Path) -> ObjectiveConfig:
    if raw is None:
        return ObjectiveConfig()
    if not isinstance(raw, dict):
        raise UrError(f"{path}: [objective] must be a table.")
    unknown = sorted(set(raw) - {"metrics", "primary", "scale_coord", "scale_order"})
    if unknown:
        raise UrError(f"{path}: [objective] has unknown keys: {', '.join(unknown)}.")
    metrics_raw = raw.get("metrics", {})
    if not isinstance(metrics_raw, dict):
        raise UrError(f"{path}: [objective].metrics must be a table of metric = 'max' | 'min'.")
    metrics: dict[str, str] = {}
    for k, v in metrics_raw.items():
        if not isinstance(k, str) or not k.strip():
            raise UrError(f"{path}: [objective].metrics keys must be non-empty strings.")
        if v not in ("max", "min"):
            raise UrError(f"{path}: [objective].metrics.{k} must be 'max' or 'min', got {v!r}.")
        metrics[k.strip()] = v
    primary = raw.get("primary")
    if primary is not None:
        if not isinstance(primary, str) or not primary.strip():
            raise UrError(f"{path}: [objective].primary must be a non-empty string.")
        if metrics and primary not in metrics:
            raise UrError(f"{path}: [objective].primary ({primary!r}) must appear in [objective].metrics.")
    scale_coord = raw.get("scale_coord")
    if scale_coord is not None and (not isinstance(scale_coord, str) or not scale_coord.strip()):
        raise UrError(f"{path}: [objective].scale_coord must be a non-empty string.")
    scale_order = raw.get("scale_order", [])
    if not isinstance(scale_order, list) or not all(isinstance(x, str) for x in scale_order):
        raise UrError(f"{path}: [objective].scale_order must be a list of strings.")
    return ObjectiveConfig(
        metrics=metrics,
        primary=primary,
        scale_coord=scale_coord,
        scale_order=list(scale_order),
    )


def _parse_invariants(raw: Any, path: Path) -> InvariantsConfig:
    if raw is None:
        return InvariantsConfig()
    if not isinstance(raw, dict):
        raise UrError(f"{path}: [invariants] must be a table.")
    unknown = sorted(set(raw) - {"bounds", "checks"})
    if unknown:
        raise UrError(f"{path}: [invariants] has unknown keys: {', '.join(unknown)}.")
    bounds_raw = raw.get("bounds", [])
    if not isinstance(bounds_raw, list) or not all(isinstance(x, str) for x in bounds_raw):
        raise UrError(f"{path}: [invariants].bounds must be a list of strings.")
    bounds = [parse_bound(expr) for expr in bounds_raw]

    checks_raw = raw.get("checks", [])
    if not isinstance(checks_raw, list):
        raise UrError(f"{path}: [invariants].checks must be a list of tables.")
    checks: list[CheckSpec] = []
    for idx, entry in enumerate(checks_raw):
        if not isinstance(entry, dict):
            raise UrError(f"{path}: [invariants].checks[{idx}] must be a table.")
        unk = sorted(set(entry) - {"name", "cmd", "timeout", "on_save"})
        if unk:
            raise UrError(f"{path}: [invariants].checks[{idx}] has unknown keys: {', '.join(unk)}.")
        cname = entry.get("name")
        ccmd = entry.get("cmd")
        if not isinstance(cname, str) or not cname.strip():
            raise UrError(f"{path}: [invariants].checks[{idx}].name must be a non-empty string.")
        if not isinstance(ccmd, str) or not ccmd.strip():
            raise UrError(f"{path}: [invariants].checks[{idx}].cmd must be a non-empty string.")
        ctimeout = entry.get("timeout", 15.0)
        if not _is_number(ctimeout) or ctimeout <= 0:
            raise UrError(f"{path}: [invariants].checks[{idx}].timeout must be a positive number.")
        on_save = entry.get("on_save", False)
        if not isinstance(on_save, bool):
            raise UrError(f"{path}: [invariants].checks[{idx}].on_save must be a boolean.")
        checks.append(CheckSpec(name=cname.strip(), cmd=ccmd.strip(), timeout=float(ctimeout), on_save=on_save))
    return InvariantsConfig(bounds=bounds, checks=checks)


def _parse_telemetry(raw: Any, path: Path) -> TelemetryConfig:
    if raw is None:
        return TelemetryConfig()
    if not isinstance(raw, dict):
        raise UrError(f"{path}: [telemetry] must be a table.")
    allowed = {
        "plateau_runs",
        "plateau_nodes",
        "open_node_warn",
        "kill_churn_ratio",
        "kill_churn_min",
        "diagnostic_spin_runs",
        "stall_warn_s",
        "store_bloat_gb",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise UrError(f"{path}: [telemetry] has unknown keys: {', '.join(unknown)}.")
    defaults = TelemetryConfig()
    return TelemetryConfig(
        plateau_runs=int(raw.get("plateau_runs", defaults.plateau_runs)),
        plateau_nodes=int(raw.get("plateau_nodes", defaults.plateau_nodes)),
        open_node_warn=int(raw.get("open_node_warn", defaults.open_node_warn)),
        kill_churn_ratio=float(raw.get("kill_churn_ratio", defaults.kill_churn_ratio)),
        kill_churn_min=int(raw.get("kill_churn_min", defaults.kill_churn_min)),
        diagnostic_spin_runs=int(raw.get("diagnostic_spin_runs", defaults.diagnostic_spin_runs)),
        stall_warn_s=float(raw.get("stall_warn_s", defaults.stall_warn_s)),
        store_bloat_gb=float(raw.get("store_bloat_gb", defaults.store_bloat_gb)),
    )


def load_config(project: Path, *, store_root_override: Path | None = None) -> Config:
    project = project.resolve()
    path = project / ".ur" / "config.toml"
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise UrError(f"No {path}. Run `ur init` first.") from None
    except tomllib.TOMLDecodeError as e:
        raise UrError(f"{path}: {e}") from None

    unknown_top = sorted(set(data) - {"workspace", "resources", "store", "objective", "invariants", "telemetry"})
    if unknown_top:
        raise UrError(f"{path}: unknown top-level section(s): {', '.join(unknown_top)}.")

    # Workspace section.
    ws_raw = data.get("workspace", {})
    if not isinstance(ws_raw, dict):
        raise UrError(f"{path}: [workspace] must be a table.")
    unknown_ws = sorted(set(ws_raw) - {"exclude", "shared", "protect_venv", "max_file_mb", "max_total_mb"})
    if unknown_ws:
        raise UrError(f"{path}: [workspace] has unknown keys: {', '.join(unknown_ws)}.")

    exclude = ws_raw.get("exclude", list(DEFAULT_EXCLUDES))
    shared_raw = ws_raw.get("shared", [])
    protect_venv = ws_raw.get("protect_venv", True)
    max_file_mb = ws_raw.get("max_file_mb", 50.0)
    max_total_mb = ws_raw.get("max_total_mb", 500.0)

    if not isinstance(exclude, list) or not all(isinstance(x, str) for x in exclude):
        raise UrError(f"{path}: workspace.exclude must be a list of strings.")
    if not isinstance(shared_raw, list) or not all(isinstance(x, str) for x in shared_raw):
        raise UrError(f"{path}: workspace.shared must be a list of strings.")
    if not isinstance(protect_venv, bool):
        raise UrError(f"{path}: workspace.protect_venv must be a boolean.")
    shared = [normalize_rel_path(rel, label="workspace.shared") for rel in shared_raw]
    if not _is_number(max_file_mb) or max_file_mb <= 0:
        raise UrError(f"{path}: workspace.max_file_mb must be a positive number.")
    if not _is_number(max_total_mb) or max_total_mb <= 0:
        raise UrError(f"{path}: workspace.max_total_mb must be a positive number.")

    ws_cfg = WorkspaceConfig(
        exclude=list(exclude),
        shared=shared,
        protect_venv=protect_venv,
        max_file_mb=float(max_file_mb),
        max_total_mb=float(max_total_mb),
    )

    # Resources section.
    res_raw = data.get("resources")
    resources: dict[str, ResourceConfig] = {}
    if res_raw is None:
        resources["cpu"] = ResourceConfig(
            name="cpu",
            slots=[{"env": {}} for _ in range(os.cpu_count() or 1)],
        )
    else:
        if not isinstance(res_raw, dict) or not res_raw:
            raise UrError(f"{path}: [resources] must define at least one resource table.")
        for rname, rcfg in res_raw.items():
            resources[rname] = _parse_resource(rname, rcfg)

    # Store section + UR_STORE override.
    store_raw = data.get("store", {})
    if not isinstance(store_raw, dict):
        raise UrError(f"{path}: [store] must be a table.")
    unknown_store = sorted(set(store_raw) - {"root"})
    if unknown_store:
        raise UrError(f"{path}: [store] has unknown keys: {', '.join(unknown_store)}.")

    if store_root_override is not None:
        store_root = store_root_override.resolve()
    elif os.environ.get("UR_STORE"):
        store_root = _resolve_path(project, os.environ["UR_STORE"])
    elif store_raw.get("root"):
        if not isinstance(store_raw["root"], str):
            raise UrError(f"{path}: store.root must be a string.")
        store_root = _resolve_path(project, store_raw["root"])
    else:
        store_root = default_store_root(project).resolve()

    if _inside(store_root, project):
        raise UrError(f"Store root ({store_root}) cannot live inside the project ({project}).")

    objective = _parse_objective(data.get("objective"), path)
    invariants = _parse_invariants(data.get("invariants"), path)
    telemetry = _parse_telemetry(data.get("telemetry"), path)

    return Config(
        project=project,
        store_root=store_root,
        workspace=ws_cfg,
        resources=resources,
        objective=objective,
        invariants=invariants,
        telemetry=telemetry,
    )


# Hardware & .gitignore detection.


@dataclass
class GpuDevice:
    id: str                  # e.g. "cuda:0" or "rocm:0"
    kind: str                # "cuda" | "rocm"
    index: str               # "0", "1", ...
    name: str                # e.g. "GeForce RTX 3090"
    vram_gb: int | None      # e.g. 24, 32, or None
    env: dict[str, str]      # env vars isolating this accelerator slot

    @property
    def label(self) -> str:
        tag = f"{self.kind.upper()} {self.index}"
        detail = self.name
        if self.vram_gb:
            detail = f"{detail} · {self.vram_gb} GB" if detail else f"{self.vram_gb} GB"
        return f"{tag:<8} {detail}".rstrip()


def _lspci_names() -> dict[str, str]:
    """Map short PCI bus id (e.g. '2d:00.0') to concise GPU model name from lspci."""
    try:
        proc = subprocess.run(["lspci"], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if proc.returncode != 0:
        return {}
    out: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if not any(k in line for k in ("VGA", "3D controller", "Display controller")):
            continue
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        bdf = parts[0].strip().lower()
        # Normalize 0000:2d:00.0 -> 2d:00.0
        if bdf.count(":") == 2 and bdf.startswith("0000:"):
            bdf = bdf[5:]
        desc = parts[1]
        # Prefer bracketed marketing name like [GeForce RTX 3090] or [Radeon AI PRO R9700].
        brackets = [b.strip() for b in re.findall(r"\[([^\]]+)\]", desc) if b.strip() and b.strip() != "AMD/ATI"]
        if brackets:
            out[bdf] = brackets[-1]
        else:
            out[bdf] = desc.split(":", 1)[-1].strip()
    return out


def _norm_bdf(raw: str) -> str:
    b = raw.strip().lower()
    return b[5:] if b.count(":") == 2 and b.startswith("0000:") else b


def detect_nvidia_gpus(
    *,
    proc_nvidia: Path = Path("/proc/driver/nvidia/gpus"),
    drm_root: Path = Path("/sys/class/drm"),
    pci_names: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    # 1. Try nvidia-smi for index + name + exact VRAM MiB.
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpus: list[dict[str, Any]] = []
            for line in proc.stdout.splitlines():
                cols = [c.strip() for c in line.split(",")]
                if not cols or not cols[0]:
                    continue
                idx = cols[0]
                name = cols[1] if len(cols) > 1 else "NVIDIA GPU"
                name = re.sub(r"^NVIDIA\s+", "", name).strip()
                vram_gb: int | None = None
                if len(cols) > 2:
                    try:
                        vram_gb = max(1, round(float(cols[2]) / 1024.0))
                    except ValueError:
                        vram_gb = None
                gpus.append({"index": idx, "name": name, "vram_gb": vram_gb})
            if gpus:
                return gpus
    except (OSError, subprocess.TimeoutExpired):
        pass

    names = _lspci_names() if pci_names is None else pci_names

    # 2. Fallback when NVML has a driver/library version mismatch: /proc/driver/nvidia/gpus/*/information.
    if proc_nvidia.is_dir():
        found: list[tuple[int, str, int | None]] = []
        for entry in sorted(proc_nvidia.iterdir()):
            info_file = entry / "information"
            if not info_file.is_file():
                continue
            try:
                txt = info_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            kv: dict[str, str] = {}
            for ln in txt.splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    kv[k.strip().lower()] = v.strip()
            minor_str = kv.get("device minor")
            minor = int(minor_str) if (minor_str and minor_str.isdigit()) else len(found)
            model = re.sub(r"^NVIDIA\s+", "", kv.get("model", "")).strip()
            if not model and kv.get("bus location"):
                model = names.get(_norm_bdf(kv["bus location"]), "NVIDIA GPU")
            found.append((minor, model or "NVIDIA GPU", None))
        if found:
            found.sort(key=lambda t: t[0])
            return [{"index": str(i), "name": name, "vram_gb": vram} for i, (_, name, vram) in enumerate(found)]

    # 3. Last-resort sysfs DRM vendor 0x10de check.
    if drm_root.is_dir():
        cards: list[tuple[int, str]] = []
        for entry in sorted(drm_root.iterdir()):
            m = re.fullmatch(r"card(\d+)", entry.name)
            if not m:
                continue
            try:
                if (entry / "device" / "vendor").read_text(encoding="utf-8").strip().lower() != "0x10de":
                    continue
            except OSError:
                continue
            bdf = ""
            try:
                bdf = _norm_bdf((entry / "device").resolve().name)
            except OSError:
                pass
            cards.append((int(m.group(1)), names.get(bdf, "NVIDIA GPU")))
        if cards:
            cards.sort(key=lambda t: t[0])
            return [{"index": str(i), "name": name, "vram_gb": None} for i, (_, name) in enumerate(cards)]

    return []


def detect_amd_gpus(
    *,
    drm_root: Path = Path("/sys/class/drm"),
    pci_names: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    names = _lspci_names() if pci_names is None else pci_names
    if drm_root.is_dir():
        raw_cards: list[tuple[int, str, int | None]] = []
        for entry in sorted(drm_root.iterdir()):
            m = re.fullmatch(r"card(\d+)", entry.name)
            if not m:
                continue
            dev = entry / "device"
            try:
                if (dev / "vendor").read_text(encoding="utf-8").strip().lower() != "0x1002":
                    continue
            except OSError:
                continue
            vram_gb: int | None = None
            try:
                vram_bytes = int((dev / "mem_info_vram_total").read_text(encoding="utf-8").strip())
                # Skip tiny display-only carveouts (< 1.5 GB) if they are integrated graphics.
                if vram_bytes < 1_500_000_000:
                    continue
                vram_gb = max(1, round(vram_bytes / (1024 ** 3)))
            except (OSError, ValueError):
                pass
            product = ""
            try:
                product = (dev / "product_name").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                product = ""
            if not product:
                try:
                    bdf = _norm_bdf(dev.resolve().name)
                    product = names.get(bdf, "")
                except OSError:
                    product = ""
            raw_cards.append((int(m.group(1)), product or "AMD GPU", vram_gb))
        if raw_cards:
            raw_cards.sort(key=lambda t: t[0])
            return [{"index": str(i), "name": name, "vram_gb": vram} for i, (_, name, vram) in enumerate(raw_cards)]

    try:
        proc = subprocess.run(["rocm-smi", "--showid", "--csv"], capture_output=True, text=True, timeout=4)
        if proc.returncode == 0:
            ids: list[str] = []
            for line in proc.stdout.splitlines():
                m = re.match(r"^card(\d+)\s*,", line.strip())
                if m:
                    ids.append(m.group(1))
            if ids:
                return [{"index": str(i), "name": "AMD GPU", "vram_gb": None} for i in range(len(ids))]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return []


def detect_gpus(
    *,
    proc_nvidia: Path = Path("/proc/driver/nvidia/gpus"),
    drm_root: Path = Path("/sys/class/drm"),
    pci_names: dict[str, str] | None = None,
) -> list[GpuDevice]:
    """Detect all discrete NVIDIA and AMD GPUs on the machine simultaneously."""
    names = _lspci_names() if pci_names is None else pci_names
    nv = detect_nvidia_gpus(proc_nvidia=proc_nvidia, drm_root=drm_root, pci_names=names)
    amd = detect_amd_gpus(drm_root=drm_root, pci_names=names)
    both = bool(nv and amd)
    devices: list[GpuDevice] = []
    for g in nv:
        idx = g["index"]
        env = {"CUDA_VISIBLE_DEVICES": idx}
        if both:
            env["HIP_VISIBLE_DEVICES"] = ""
            env["ROCR_VISIBLE_DEVICES"] = ""
        devices.append(
            GpuDevice(
                id=f"cuda:{idx}",
                kind="cuda",
                index=idx,
                name=g["name"],
                vram_gb=g["vram_gb"],
                env=env,
            )
        )
    for g in amd:
        idx = g["index"]
        env = {"HIP_VISIBLE_DEVICES": idx}
        if both:
            env["CUDA_VISIBLE_DEVICES"] = ""
        devices.append(
            GpuDevice(
                id=f"rocm:{idx}",
                kind="rocm",
                index=idx,
                name=g["name"],
                vram_gb=g["vram_gb"],
                env=env,
            )
        )
    return devices


def gitignore_excludes(project: Path) -> list[str]:
    patterns: list[str] = []
    gitignore = project / ".gitignore"
    if gitignore.is_file():
        for raw in gitignore.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if line and not line.startswith(("#", "!")):
                if line not in patterns:
                    patterns.append(line)
    for item in DEFAULT_EXCLUDES:
        if item not in patterns:
            patterns.append(item)
    return patterns


def defaults_path(home: Path | None = None) -> Path:
    override = os.environ.get("UR_CONFIG_HOME")
    if override:
        return Path(override).expanduser() / "defaults.toml"
    h = Path.home() if home is None else home
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg and home is None:
        return Path(xdg).expanduser() / "ur" / "defaults.toml"
    return h / ".config" / "ur" / "defaults.toml"


def load_defaults(home: Path | None = None) -> dict[str, Any] | None:
    path = defaults_path(home)
    if not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_defaults(
    *,
    cpu_slots: int,
    selected_gpu_ids: list[str],
    all_gpus: list[GpuDevice],
    home: Path | None = None,
) -> Path:
    path = defaults_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    selected_set = set(selected_gpu_ids)
    disabled = [g.id for g in all_gpus if g.id not in selected_set]
    gpu_slots = [g.env for g in all_gpus if g.id in selected_set]
    lines = [
        "# Machine-level default resource pool written by `ur install`.",
        "# `ur init` uses these defaults when creating new project configs.",
        "",
        f"cpu_slots = {max(0, int(cpu_slots))}",
        f"disabled_gpus = {json.dumps(disabled)}",
        "",
    ]
    if gpu_slots:
        lines.append("gpu_slots = [")
        for env in gpu_slots:
            pairs = ", ".join(f"{k} = {_toml_str(v)}" for k, v in env.items())
            lines.append(f"  {{ env = {{ {pairs} }} }},")
        lines.append("]")
        lines.append("")
    else:
        lines.append("gpu_slots = []")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def detect_hardware(home: Path | None = None) -> dict[str, Any]:
    saved = load_defaults(home)
    gpus = detect_gpus()
    if saved is not None:
        raw_cpu = saved.get("cpu_slots")
        cpu_slots = int(raw_cpu) if isinstance(raw_cpu, int) and not isinstance(raw_cpu, bool) else (os.cpu_count() or 1)
        if "gpu_slots" in saved and isinstance(saved["gpu_slots"], list):
            gpu_slots = [
                {"env": _parse_env_dict(s.get("env", {}), "defaults.gpu_slots")}
                for s in saved["gpu_slots"]
                if isinstance(s, dict)
            ]
        else:
            disabled = set(saved.get("disabled_gpus") or [])
            gpu_slots = [{"env": dict(g.env)} for g in gpus if g.id not in disabled]
        return {"cpu_slots": cpu_slots, "gpu_slots": gpu_slots, "gpus": gpus}

    cpu_slots = os.cpu_count() or 1
    gpu_slots = [{"env": dict(g.env)} for g in gpus]
    return {
        "cpu_slots": cpu_slots,
        "gpu_slots": gpu_slots,
        "gpus": gpus,
    }


def _toml_str(s: str) -> str:
    return json.dumps(s)


def render_config(project: Path, *, store_root: str | None = None, home: Path | None = None) -> str:
    hw = detect_hardware(home=home)
    excludes = gitignore_excludes(project)
    cpu_slots = max(1, int(hw["cpu_slots"])) if not hw["gpu_slots"] else int(hw["cpu_slots"])
    lines = [
        "[workspace]",
        f"exclude = {json.dumps(excludes)}",
        "shared = []",
        "max_file_mb = 50",
        "max_total_mb = 500",
    ]
    if cpu_slots > 0:
        lines += [
            "",
            "[resources.cpu]",
            f"slots = {cpu_slots}",
        ]
    if hw["gpu_slots"]:
        lines.append("")
        lines.append("[resources.gpu]")
        lines.append("slots = [")
        for slot in hw["gpu_slots"]:
            env_pairs = ", ".join(f"{k} = {_toml_str(v)}" for k, v in slot["env"].items())
            lines.append(f"  {{ env = {{ {env_pairs} }} }},")
        lines.append("]")
    if store_root:
        lines.append("")
        lines.append("[store]")
        lines.append(f"root = {_toml_str(store_root)}")
    lines.append("")
    return "\n".join(lines)


# Discovery.


def find_workspace(start: Path) -> tuple[Path, dict[str, Any]] | None:
    """Walk upward from start looking for a `.ur-workspace` marker."""
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        marker = parent / MARKER
        if marker.is_file():
            data = read_json(marker)
            if isinstance(data, dict) and data.get("root") and data.get("id"):
                return parent, data
    return None


def find_project(start: Path) -> Path | None:
    """Walk upward from start looking for `.ur/config.toml`."""
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        if (parent / ".ur" / "config.toml").is_file():
            return parent
    return None
