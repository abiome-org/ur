"""Tests for the Sandstone interactive & non-interactive skill installer (`ur install`)."""

from __future__ import annotations

import os
import pty
import select
import subprocess
import sys
import time
from pathlib import Path

from conftest import run_cli


def _setup_fake_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    # Claude Code & Codex have existing skills/ dirs.
    (home / ".claude" / "skills").mkdir(parents=True)
    (home / ".codex" / "skills").mkdir(parents=True)
    # Prime Agent exists WITHOUT a skills/ subfolder yet — must still be detected!
    (home / ".prime" / "agent").mkdir(parents=True)
    # Antigravity parent exists without skills/ subfolder.
    (home / ".gemini" / "antigravity").mkdir(parents=True)
    # Canonical skills home + ~/.agents/skills symlink pointing to it (must deduplicate!).
    canon = home / ".config" / "agents" / "skills"
    canon.mkdir(parents=True)
    (home / ".agents").mkdir(parents=True)
    (home / ".agents" / "skills").symlink_to(canon)
    return home


def test_install_dry_run_yes_idempotent_and_uninstall(tmp_path: Path) -> None:
    home = _setup_fake_home(tmp_path)
    env = {"HOME": str(home), "NO_COLOR": "1"}

    # Dry run changes nothing and emits zero ANSI escapes under NO_COLOR=1.
    dry = run_cli(["install", "--dry-run"], cwd=tmp_path, env=env, check=True)
    assert "\x1b[" not in dry.stdout
    assert "Would install" in dry.stdout
    assert "Prime Agent" in dry.stdout
    assert not (home / ".config" / "agents" / "skills" / "ur").exists()
    assert not (home / ".claude" / "skills" / "ur").exists()

    # Non-interactive --yes installs canonical skill and links all detected harnesses.
    yes = run_cli(["install", "--yes"], cwd=tmp_path, env=env, check=True)
    assert "Installed" in yes.stdout
    canon_ur = home / ".config" / "agents" / "skills" / "ur"
    assert (canon_ur / "SKILL.md").is_file()
    for harness_link in (
        home / ".claude" / "skills" / "ur",
        home / ".codex" / "skills" / "ur",
        home / ".prime" / "agent" / "skills" / "ur",
        home / ".gemini" / "antigravity" / "skills" / "ur",
    ):
        assert harness_link.is_symlink(), f"Missing symlink: {harness_link}"
        assert harness_link.resolve() == canon_ur.resolve()

    # Re-running --yes is idempotent ("already linked").
    again = run_cli(["install", "--yes"], cwd=tmp_path, env=env, check=True)
    assert "already linked" in again.stdout

    # Uninstall removes symlinks and canonical skill cleanly.
    un = run_cli(["install", "--uninstall"], cwd=tmp_path, env=env, check=True)
    assert "Unlinked" in un.stdout
    assert "Removed" in un.stdout
    assert not canon_ur.exists()
    assert not (home / ".claude" / "skills" / "ur").exists()
    assert not (home / ".prime" / "agent" / "skills" / "ur").exists()


def _read_pty_until(master_fd: int, marker: bytes, timeout: float = 5.0) -> bytes:
    buf = bytearray()
    deadline = time.time() + timeout
    while time.time() < deadline:
        rem = max(0.01, deadline - time.time())
        r, _, _ = select.select([master_fd], [], [], min(0.1, rem))
        if not r:
            if marker in buf:
                break
            continue
        try:
            chunk = os.read(master_fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        if marker in buf:
            break
    return bytes(buf)


def _drain_pty(master_fd: int, proc: subprocess.Popen, timeout: float = 5.0) -> bytes:
    buf = bytearray()
    deadline = time.time() + timeout
    while time.time() < deadline:
        r, _, _ = select.select([master_fd], [], [], 0.05)
        if r:
            try:
                chunk = os.read(master_fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
        elif proc.poll() is not None:
            # Drain any last buffered bytes.
            r2, _, _ = select.select([master_fd], [], [], 0.05)
            if not r2:
                break
    return bytes(buf)


def _run_installer_tui(tmp_path: Path, home: Path, keys: list[bytes]) -> tuple[int, str]:
    """Drive `ur install` on a real PTY, sending `keys` once the menu is up."""
    master_fd, slave_fd = pty.openpty()
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["TERM"] = "xterm-256color"
    env.pop("NO_COLOR", None)
    env.pop("UR_SKILLS_HOME", None)

    proc = subprocess.Popen(
        [sys.executable, "-m", "ur", "install"],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        cwd=str(tmp_path),
        env=env,
        close_fds=True,
    )
    os.close(slave_fd)
    try:
        out = _read_pty_until(master_fd, b"selected", timeout=15.0)
        assert b"Claude Code" in out, f"menu did not render: {out!r}"
        for key in keys:
            os.write(master_fd, key)
            time.sleep(0.08)
        out += _drain_pty(master_fd, proc, timeout=15.0)
        return proc.wait(timeout=5.0), out.decode("utf-8", errors="replace")
    finally:
        os.close(master_fd)


def test_install_interactive_pty_links_only_checked_harnesses(tmp_path: Path) -> None:
    home = _setup_fake_home(tmp_path)
    # Move down to item 2 (Codex), toggle it off, confirm.
    rc, out = _run_installer_tui(tmp_path, home, [b"\x1b[B", b" ", b"\r"])

    assert rc == 0, f"PTY installer failed (rc={rc}):\n{out}"
    assert "◇" in out  # the menu redrew with Codex unchecked
    assert (home / ".config" / "agents" / "skills" / "ur" / "SKILL.md").is_file()
    assert (home / ".claude" / "skills" / "ur").is_symlink()
    assert (home / ".prime" / "agent" / "skills" / "ur").is_symlink()
    assert not (home / ".codex" / "skills" / "ur").exists()


def test_install_interactive_pty_cancel_restores_terminal(tmp_path: Path) -> None:
    home = _setup_fake_home(tmp_path)
    rc, out = _run_installer_tui(tmp_path, home, [b"q"])

    assert rc == 0
    assert "\x1b[?25h" in out
    assert "Cancelled" in out
    assert not (home / ".config" / "agents" / "skills" / "ur").exists()


def test_mixed_gpu_detection_and_saved_defaults_feed_ur_init(tmp_path: Path) -> None:
    from ur.config import GpuDevice, detect_gpus, load_config, save_defaults

    drm = tmp_path / "drm"
    pci_amd = tmp_path / "pci" / "0000:9b:00.0"
    pci_amd.mkdir(parents=True)
    (pci_amd / "vendor").write_text("0x1002\n")
    (pci_amd / "mem_info_vram_total").write_text(str(32 * 1024 ** 3) + "\n")
    card1 = drm / "card1"
    card1.mkdir(parents=True)
    (card1 / "device").symlink_to(pci_amd)

    # Tiny 512 MB integrated graphics card should be skipped automatically.
    pci_igpu = tmp_path / "pci" / "0000:c5:00.0"
    pci_igpu.mkdir(parents=True)
    (pci_igpu / "vendor").write_text("0x1002\n")
    (pci_igpu / "mem_info_vram_total").write_text(str(512 * 1024 ** 2) + "\n")
    card0 = drm / "card0"
    card0.mkdir(parents=True)
    (card0 / "device").symlink_to(pci_igpu)

    gpus = detect_gpus(drm_root=drm, pci_names={"9b:00.0": "Radeon AI PRO R9700"})
    # NVIDIA entries come from the host's live nvidia-smi, so only the AMD side is deterministic here.
    assert [(g.name, g.vram_gb) for g in gpus if g.kind == "rocm"] == [("Radeon AI PRO R9700", 32)]

    # Save defaults reserving rocm:0 (e.g. for inference) and keeping only cuda:0 + 8 CPU slots.
    home = tmp_path / "home"
    home.mkdir()
    synth_gpus = [
        GpuDevice("cuda:0", "cuda", "0", "GeForce RTX 3090", 24, {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": ""}),
        GpuDevice("rocm:0", "rocm", "0", "Radeon AI PRO R9700", 32, {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": ""}),
    ]
    save_defaults(cpu_slots=8, selected_gpu_ids=["cuda:0"], all_gpus=synth_gpus, home=home)

    # Now `ur init` in a fresh project under this HOME must inherit 8 CPU slots + only cuda:0!
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "hello.py").write_text("print('hi')\n")
    env = {"HOME": str(home), "UR_STORE": str(tmp_path / "store")}
    run_cli(["init"], cwd=proj, env=env, check=True)

    loaded = load_config(proj)
    assert loaded.resources["cpu"].count == 8
    assert loaded.resources["gpu"].count == 1
    assert loaded.resources["gpu"].slots[0]["env"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_install_project_mode(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    env = {"HOME": str(tmp_path), "NO_COLOR": "1"}
    res = run_cli(["install", "--project"], cwd=proj, env=env, check=True)
    assert "Installed project skill" in res.stdout
    assert (proj / ".agents" / "skills" / "ur" / "SKILL.md").is_file()

    un = run_cli(["install", "--project", "--uninstall"], cwd=proj, env=env, check=True)
    assert "Removed" in un.stdout
    assert not (proj / ".agents" / "skills" / "ur").exists()
