"""`ur install`: Sandstone interactive & non-interactive installer.

- Installs the canonical `ur` skill (`~/.config/agents/skills/ur` or `--project ./.agents/skills/ur`)
  and symlinks detected coding-agent harness skill directories.
- Configures machine-level default compute pool (`~/.config/ur/defaults.toml`: CPU slots
  and which detected GPUs belong in `ur init` pools).
"""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import sys
import termios
import tty
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TextIO

from . import __version__
from .config import GpuDevice, defaults_path, detect_gpus, load_defaults, save_defaults
from .util import UrError

SKIP = frozenset({".cache", ".local", ".npm", ".cargo", ".rustup", ".git"})

# Sandstone / Cuneiform-Clay truecolor palette (RGB).
_SAND_SUN = (232, 202, 158)      # #E8CA9E sunlit sandstone
_SAND_WARM = (216, 176, 126)     # #D8B07E warm sandstone
_SAND_OCHRE = (198, 151, 96)     # #C69760 carved ochre
_SAND_UMBER = (142, 95, 52)      # #8E5F34 burnt umber
_STONE_DIM = (125, 110, 96)      # #7D6E60 dim stone
_CHALK = (243, 231, 211)         # #F3E7D3 pale limestone
_TERRACOTTA = (200, 109, 77)     # #C86D4D clay warning

_WORDMARK = (
    ("██   ██  ██▄██▀", _SAND_SUN, f"ur  v{__version__}"),
    ("██   ██  ██▀   ", _SAND_WARM, ""),
    ("██   ██  ██    ", _SAND_OCHRE, ""),
    ("▀█████▀  ██    ", _SAND_UMBER, ""),
)

_RESET = "\033[0m"


@dataclass
class SkillTarget:
    label: str
    skills_dir: Path
    selected: bool = True

    @property
    def link_path(self) -> Path:
        return self.skills_dir / "ur"


@dataclass
class ComputeState:
    max_cpus: int
    cpu_slots: int
    cpu_enabled: bool
    gpus: list[GpuDevice]
    gpu_selected: list[bool]


def _use_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _fg(rgb: tuple[int, int, int], text: str, color: bool, *, bold: bool = False) -> str:
    if not color:
        return text
    r, g, b = rgb
    prefix = f"\033[1;38;2;{r};{g};{b}m" if bold else f"\033[38;2;{r};{g};{b}m"
    return f"{prefix}{text}{_RESET}"


def _tilde(path: Path, home: Path) -> str:
    try:
        rel = path.relative_to(home)
        return f"~/{rel.as_posix()}"
    except ValueError:
        return str(path)


def render_banner(color: bool) -> str:
    lines: list[str] = [""]
    for art, rgb, subtitle in _WORDMARK:
        piece = f"  {_fg(rgb, art, color)}"
        if subtitle:
            piece += f"   {_fg(_STONE_DIM, subtitle, color)}"
        lines.append(piece)
    lines.append("")
    return "\n".join(lines)


def skill_source() -> Path:
    return Path(str(resources.files("ur") / "skill"))


def skills_home(home: Path | None = None) -> Path:
    h = Path.home() if home is None else home
    override = os.environ.get("UR_SKILLS_HOME")
    if override:
        return Path(override).expanduser()
    return h / ".config" / "agents" / "skills"


def _known_harnesses(home: Path) -> list[tuple[str, Path, Path]]:
    prime_dir = Path(os.environ["PRIME_AGENT_CODING_AGENT_DIR"]).expanduser() if (
        os.environ.get("PRIME_AGENT_CODING_AGENT_DIR") and home == Path.home()
    ) else (home / ".prime" / "agent")
    return [
        ("Claude Code", home / ".claude", home / ".claude" / "skills"),
        ("Codex", home / ".codex", home / ".codex" / "skills"),
        ("Prime Agent", prime_dir, prime_dir / "skills"),
        ("Antigravity", home / ".gemini" / "antigravity", home / ".gemini" / "antigravity" / "skills"),
        ("Agents", home / ".agents", home / ".agents" / "skills"),
        ("Cursor", home / ".cursor", home / ".cursor" / "skills"),
        ("OpenCode", home / ".config" / "opencode", home / ".config" / "opencode" / "skills"),
    ]


def _resolve_dir(p: Path) -> Path:
    if p.exists() or p.is_symlink():
        return p.resolve()
    return p.parent.resolve() / p.name


def detect_targets(home: Path | None = None, canonical_home: Path | None = None) -> list[SkillTarget]:
    """Auto-discover coding-agent skill directories on the machine."""
    h = Path.home() if home is None else home
    canon = _resolve_dir(skills_home(h) if canonical_home is None else canonical_home)
    seen: set[Path] = {canon}
    targets: list[SkillTarget] = []

    for label, parent_dir, sk_dir in _known_harnesses(h):
        if not parent_dir.is_dir():
            continue
        resolved = _resolve_dir(sk_dir)
        if resolved in seen:
            continue
        seen.add(resolved)
        targets.append(SkillTarget(label=label, skills_dir=sk_dir, selected=True))

    for pattern in (".*/skills", ".config/*/skills"):
        for path in sorted(h.glob(pattern)):
            try:
                rel_parts = path.relative_to(h).parts
            except ValueError:
                continue
            if not rel_parts or rel_parts[0] in SKIP:
                continue
            if not path.is_dir():
                continue
            resolved = _resolve_dir(path)
            if resolved in seen:
                continue
            seen.add(resolved)
            name = rel_parts[-2].lstrip(".").replace("-", " ").title()
            targets.append(SkillTarget(label=name, skills_dir=path, selected=True))

    return targets


def _init_compute_state(home: Path, gpus: list[GpuDevice] | None = None) -> ComputeState:
    max_cpus = max(1, os.cpu_count() or 1)
    detected_gpus = detect_gpus() if gpus is None else list(gpus)
    saved = load_defaults(home)
    if saved is not None:
        raw_cpu = saved.get("cpu_slots")
        if isinstance(raw_cpu, int) and not isinstance(raw_cpu, bool):
            cpu_enabled = raw_cpu > 0
            cpu_slots = max(1, min(max_cpus * 2, raw_cpu)) if raw_cpu > 0 else max_cpus
        else:
            cpu_enabled = True
            cpu_slots = max_cpus
        disabled = set(saved.get("disabled_gpus") or [])
        gpu_selected = [g.id not in disabled for g in detected_gpus]
    else:
        cpu_enabled = True
        cpu_slots = max_cpus
        gpu_selected = [True for _ in detected_gpus]
    return ComputeState(
        max_cpus=max_cpus,
        cpu_slots=cpu_slots,
        cpu_enabled=cpu_enabled,
        gpus=detected_gpus,
        gpu_selected=gpu_selected,
    )


def _is_ours(path: Path) -> bool:
    skill = path / "SKILL.md"
    try:
        head = skill.read_text(encoding="utf-8", errors="replace")[:300]
    except OSError:
        return False
    return "\nname: ur\n" in head or head.startswith("---\nname: ur\n")


# ---------------------------------------------------------------------------
# Interactive raw-mode TUI selector
# ---------------------------------------------------------------------------


def _read_key(fd: int) -> str:
    ch = os.read(fd, 1)
    if not ch:
        return "eof"
    if ch == b"\x03":
        return "ctrl-c"
    if ch in (b"\r", b"\n"):
        return "enter"
    if ch == b" ":
        return "space"
    if ch in (b"q", b"Q"):
        return "quit"
    if ch in (b"a", b"A"):
        return "all"
    if ch == b"k":
        return "up"
    if ch == b"j":
        return "down"
    if ch in (b"h", b"-", b"["):
        return "left"
    if ch in (b"l", b"+", b"=", b"]"):
        return "right"
    if ch == b"\x1b":
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            return "esc"
        nxt = os.read(fd, 1)
        if nxt in (b"[", b"O"):
            ready2, _, _ = select.select([fd], [], [], 0.05)
            if ready2:
                code = os.read(fd, 1)
                if code == b"A":
                    return "up"
                if code == b"B":
                    return "down"
                if code == b"C":
                    return "right"
                if code == b"D":
                    return "left"
        return "other"
    return "other"


def _step_cpu(val: int, delta: int, max_cpus: int) -> int:
    step = 1 if val < 8 else (2 if val < 16 else 4)
    if delta < 0:
        step = 1 if val <= 8 else (2 if val <= 16 else 4)
        return max(1, val - step)
    return min(max(max_cpus * 2, 64), val + step)


def _render_menu_lines(
    targets: list[SkillTarget],
    compute: ComputeState,
    cursor: int,
    home: Path,
    color: bool,
) -> list[str]:
    label_w = max([len(t.label) for t in targets] + [12], default=12) + 2
    lines: list[str] = [
        "  " + _fg(_STONE_DIM, "↑/↓ move · Space toggle · ←/→ adjust · a all · Enter confirm · q cancel", color),
        "",
    ]

    idx = 0
    if targets:
        lines.append("  " + _fg(_CHALK, "Agent skills", color, bold=True))
        for t in targets:
            active = idx == cursor
            ptr = _fg(_SAND_SUN, "❯", color, bold=True) if active else " "
            mark = _fg(_SAND_SUN, "◆", color, bold=True) if t.selected else _fg(_STONE_DIM, "◇", color)
            lbl = _fg(_CHALK if active else _SAND_WARM, f"{t.label:<{label_w}}", color, bold=active)
            loc = _fg(_SAND_OCHRE if t.selected else _STONE_DIM, _tilde(t.link_path, home), color)
            lines.append(f"  {ptr} {mark} {lbl} {loc}")
            idx += 1
        lines.append("")

    cfg_hint = _tilde(defaults_path(home), home)
    lines.append(
        "  "
        + _fg(_CHALK, "Default compute pool", color, bold=True)
        + "  "
        + _fg(_STONE_DIM, f"({cfg_hint})", color)
    )

    # Row: CPU slots
    cpu_active = idx == cursor
    ptr = _fg(_SAND_SUN, "❯", color, bold=True) if cpu_active else " "
    mark = _fg(_SAND_SUN, "◆", color, bold=True) if compute.cpu_enabled else _fg(_STONE_DIM, "◇", color)
    lbl = _fg(_CHALK if cpu_active else _SAND_WARM, f"{'CPU slots':<{label_w}}", color, bold=cpu_active)
    if compute.cpu_enabled:
        knob = f"◂ {compute.cpu_slots} ▸  ({compute.max_cpus} logical cores)"
        loc = _fg(_SAND_SUN if cpu_active else _SAND_OCHRE, knob, color)
    else:
        loc = _fg(_STONE_DIM, "disabled", color)
    lines.append(f"  {ptr} {mark} {lbl} {loc}")
    idx += 1

    # Rows: Detected GPUs
    for g_i, g in enumerate(compute.gpus):
        g_active = idx == cursor
        g_on = compute.gpu_selected[g_i]
        ptr = _fg(_SAND_SUN, "❯", color, bold=True) if g_active else " "
        mark = _fg(_SAND_SUN, "◆", color, bold=True) if g_on else _fg(_STONE_DIM, "◇", color)
        tag = f"GPU · {g.kind.upper()} {g.index}"
        lbl = _fg(_CHALK if g_active else _SAND_WARM, f"{tag:<{label_w}}", color, bold=g_active)
        detail = g.name + (f" · {g.vram_gb} GB" if g.vram_gb else "")
        if not g_on:
            detail += " (reserved / excluded)"
        loc = _fg(_SAND_OCHRE if g_on else _STONE_DIM, detail, color)
        lines.append(f"  {ptr} {mark} {lbl} {loc}")
        idx += 1

    lines.append("")
    sel_skills = sum(1 for t in targets if t.selected)
    sel_gpus = sum(1 for on in compute.gpu_selected if on)
    summary = f"{sel_skills}/{len(targets)} harnesses"
    if compute.gpus:
        summary += f" · {sel_gpus}/{len(compute.gpus)} GPUs"
    summary += f" · {compute.cpu_slots if compute.cpu_enabled else 0} CPU slots selected"
    lines.append("  " + _fg(_SAND_OCHRE, summary, color))
    return lines


def _prompt_interactive(
    targets: list[SkillTarget],
    compute: ComputeState,
    home: Path,
    stream: TextIO,
    color: bool,
) -> tuple[bool, int]:
    """Run raw-mode multi-select TUI. Returns (confirmed, exit_code)."""
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    cursor = 0
    rendered_lines = 0
    n_skills = len(targets)
    total_rows = n_skills + 1 + len(compute.gpus)

    def draw() -> None:
        nonlocal rendered_lines
        lines = _render_menu_lines(targets, compute, cursor, home, color)
        buf: list[str] = []
        if rendered_lines > 0:
            buf.append(f"\033[{rendered_lines}A\r")
        for line in lines:
            buf.append(f"{line}\033[K\r\n")
        stream.write("".join(buf))
        stream.flush()
        rendered_lines = len(lines)

    try:
        stream.write("\033[?25l")
        stream.flush()
        tty.setraw(fd)
        draw()
        while True:
            key = _read_key(fd)
            if key == "up":
                cursor = (cursor - 1) % total_rows
                draw()
            elif key == "down":
                cursor = (cursor + 1) % total_rows
                draw()
            elif key == "space":
                if cursor < n_skills:
                    targets[cursor].selected = not targets[cursor].selected
                elif cursor == n_skills:
                    if compute.gpus:
                        compute.cpu_enabled = not compute.cpu_enabled
                else:
                    gi = cursor - n_skills - 1
                    compute.gpu_selected[gi] = not compute.gpu_selected[gi]
                    if not any(compute.gpu_selected) and not compute.cpu_enabled:
                        compute.cpu_enabled = True
                draw()
            elif key in ("left", "right"):
                if cursor == n_skills and compute.cpu_enabled:
                    compute.cpu_slots = _step_cpu(
                        compute.cpu_slots,
                        -1 if key == "left" else 1,
                        compute.max_cpus,
                    )
                    draw()
            elif key == "all":
                if cursor < n_skills and targets:
                    all_on = all(t.selected for t in targets)
                    for t in targets:
                        t.selected = not all_on
                else:
                    all_g = all(compute.gpu_selected) if compute.gpus else True
                    compute.gpu_selected = [not all_g for _ in compute.gpus]
                    compute.cpu_enabled = True
                draw()
            elif key == "enter":
                return True, 0
            elif key in ("quit", "esc", "eof"):
                return False, 0
            elif key == "ctrl-c":
                return False, 130
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        stream.write("\033[?25h")
        stream.flush()


# ---------------------------------------------------------------------------
# Public command
# ---------------------------------------------------------------------------


def _install_into_python(python_exe: str, out: TextIO, color: bool, dry_run: bool) -> None:
    src_root = skill_source().parent.parent.parent
    pkg_spec = str(src_root) if (src_root / "pyproject.toml").is_file() else "ur"
    ok_mark = _fg(_SAND_SUN, "✓", color, bold=True)
    if dry_run:
        out.write(f"  {ok_mark} Would install `ur` package into {_fg(_CHALK, python_exe, color)}\n")
        return
    uv = shutil.which("uv")
    cmd = [uv, "pip", "install", "--quiet", "--python", python_exe, pkg_spec] if uv else [
        python_exe, "-m", "pip", "install", "--quiet", "--upgrade", pkg_spec
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise UrError(f"Failed installing ur into {python_exe}: {(res.stderr or res.stdout).strip()}")
    out.write(f"  {ok_mark} Installed `import ur` into {_fg(_CHALK, python_exe, color)}\n")


def install_cmd(
    dirs: list[str] | None = None,
    *,
    yes: bool = False,
    project: bool = False,
    python_envs: list[str] | None = None,
    dry_run: bool = False,
    uninstall: bool = False,
    detected_gpus: list[GpuDevice] | None = None,
) -> int:
    home = Path.home()
    out = sys.stdout
    color = _use_color(out)
    ok_mark = _fg(_SAND_SUN, "✓", color, bold=True)

    out.write(render_banner(color))
    out.flush()

    # Project-local mode (`ur install --project`): vendor `.agents/skills/ur` in cwd.
    if project:
        proj_skill = Path.cwd().resolve() / ".agents" / "skills" / "ur"
        if uninstall:
            if proj_skill.exists() and _is_ours(proj_skill):
                if not dry_run:
                    shutil.rmtree(proj_skill)
                verb = "Would remove" if dry_run else "Removed"
                out.write(f"  {ok_mark} {verb} {proj_skill}\n\n")
            else:
                out.write("  " + _fg(_STONE_DIM, "Nothing to remove in project.", color) + "\n\n")
            return 0
        if proj_skill.exists() and not _is_ours(proj_skill):
            raise UrError(f"{proj_skill} exists and is not the ur skill; refusing to overwrite.")
        if not dry_run:
            if proj_skill.is_symlink():
                proj_skill.unlink()
            elif proj_skill.exists():
                shutil.rmtree(proj_skill)
            proj_skill.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(skill_source(), proj_skill, ignore=shutil.ignore_patterns("__pycache__"))
        verb = "Would install" if dry_run else "Installed"
        out.write(f"  {ok_mark} {verb} project skill at {_fg(_CHALK, str(proj_skill), color)}\n\n")
        return 0

    canon_home = skills_home(home)
    target = canon_home / "ur"
    explicit_dirs = dirs or []

    if explicit_dirs:
        seen = {_resolve_dir(canon_home)}
        targets: list[SkillTarget] = []
        for raw in explicit_dirs:
            d = Path(raw).expanduser()
            rd = _resolve_dir(d)
            if rd in seen:
                continue
            seen.add(rd)
            targets.append(SkillTarget(label=d.parent.name or d.name, skills_dir=d, selected=True))
    else:
        targets = detect_targets(home, canon_home)

    if uninstall:
        removed_any = False
        for t in targets:
            link = t.link_path
            if link.is_symlink() and _resolve_dir(link) == _resolve_dir(target):
                if not dry_run:
                    link.unlink()
                verb = "Would unlink" if dry_run else "Unlinked"
                mark = _fg(_SAND_OCHRE, "✓", color)
                out.write(f"  {mark} {verb} {_tilde(link, home)}\n")
                removed_any = True
        if target.exists() and _is_ours(target):
            if not dry_run:
                shutil.rmtree(target)
            verb = "Would remove" if dry_run else "Removed"
            mark = _fg(_SAND_OCHRE, "✓", color)
            out.write(f"  {mark} {verb} {_tilde(target, home)}\n")
            removed_any = True
        cfg_file = defaults_path(home)
        if cfg_file.is_file():
            if not dry_run:
                cfg_file.unlink()
            verb = "Would remove" if dry_run else "Removed"
            mark = _fg(_SAND_OCHRE, "✓", color)
            out.write(f"  {mark} {verb} {_tilde(cfg_file, home)}\n")
            removed_any = True
        if not removed_any:
            out.write("  " + _fg(_STONE_DIM, "Nothing to remove.", color) + "\n")
        return 0

    compute = _init_compute_state(home, gpus=detected_gpus)

    interactive = (
        not yes
        and not dry_run
        and not explicit_dirs
        and sys.stdin.isatty()
        and out.isatty()
    )
    if interactive:
        confirmed, code = _prompt_interactive(targets, compute, home, out, color)
        if not confirmed:
            out.write("  " + _fg(_TERRACOTTA, "Cancelled.", color) + "\n")
            return code

    if target.exists() and not target.is_symlink() and not _is_ours(target):
        raise UrError(f"{target} exists and is not the ur skill; refusing to overwrite.")

    if not dry_run:
        if target.is_symlink():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(skill_source(), target, ignore=shutil.ignore_patterns("__pycache__"))

    verb_inst = "Would install" if dry_run else "Installed"
    out.write(f"  {ok_mark} {verb_inst} canonical skill at {_fg(_CHALK, _tilde(target, home), color)}\n")

    selected = [t for t in targets if t.selected]
    for t in selected:
        link = t.link_path
        if link.is_symlink():
            if _resolve_dir(link) == _resolve_dir(target):
                out.write(
                    f"  {ok_mark} {'Kept':<10} {t.label:<14} {_fg(_STONE_DIM, _tilde(link, home) + ' (already linked)', color)}\n"
                )
                continue
            if not dry_run:
                link.unlink()
        elif link.exists():
            if not _is_ours(link):
                warn_mark = _fg(_TERRACOTTA, "!", color, bold=True)
                out.write(
                    f"  {warn_mark} {'Skipped':<10} {t.label:<14} {_fg(_TERRACOTTA, _tilde(link, home) + ' exists (not ur)', color)}\n"
                )
                continue
            if not dry_run:
                shutil.rmtree(link)
        if not dry_run:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
        verb_link = "Would link" if dry_run else "Linked"
        out.write(f"  {ok_mark} {verb_link:<10} {t.label:<14} {_fg(_SAND_WARM, _tilde(link, home), color)}\n")

    # Save machine default compute pool when running interactive, or initialize once if absent.
    if not explicit_dirs:
        cfg_file = defaults_path(home)
        effective_cpu = compute.cpu_slots if compute.cpu_enabled else 0
        sel_gpu_ids = [g.id for g, on in zip(compute.gpus, compute.gpu_selected) if on]
        should_write_cfg = interactive or not cfg_file.exists()
        if should_write_cfg:
            if not dry_run:
                save_defaults(
                    cpu_slots=effective_cpu,
                    selected_gpu_ids=sel_gpu_ids,
                    all_gpus=compute.gpus,
                    home=home,
                )
            verb_cfg = "Would save" if dry_run else "Saved"
        else:
            verb_cfg = "Kept"
        pool_desc = f"{effective_cpu} CPU"
        if compute.gpus:
            pool_desc += f" + {len(sel_gpu_ids)}/{len(compute.gpus)} GPU"
        out.write(
            f"  {ok_mark} {verb_cfg:<10} {'Compute pool':<14} "
            f"{_fg(_SAND_WARM, pool_desc, color)} {_fg(_STONE_DIM, '(' + _tilde(cfg_file, home) + ')', color)}\n"
        )

    for py_exe in python_envs or []:
        _install_into_python(py_exe, out, color, dry_run)

    out.write("\n")
    out.flush()
    return 0
