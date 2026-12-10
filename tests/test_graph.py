"""Tests for Primitive 1: Branching research DAG, workspaces, 3-way apply, reset, export."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import ur
from ur import UrError

from conftest import run_cli, write_custom_config


def test_init_and_store_layout(sample_project: Path, isolated_store: Path) -> None:
    res = run_cli(["init"], cwd=sample_project, check=True)
    assert "n0" in res.stdout

    cfg_path = sample_project / ".ur" / "config.toml"
    assert cfg_path.is_file()
    cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "[workspace]" in cfg_text
    assert "*.tmp" in cfg_text
    assert "build/" in cfg_text
    assert "[resources.cpu]" in cfg_text

    # Store layout checks.
    assert (isolated_store / "code.git" / "HEAD").is_file()
    assert (isolated_store / "project").read_text(encoding="utf-8").strip() == str(sample_project.resolve())
    n0_data = json.loads((isolated_store / "nodes" / "n0.json").read_text(encoding="utf-8"))
    assert n0_data["id"] == "n0"
    assert n0_data["parents"] == []
    assert n0_data["status"] == "open"
    assert n0_data["note"] == "initial snapshot"
    assert n0_data["agent"]["harness"]
    assert n0_data["agent"]["session_id"]

    # Double init fails cleanly.
    res2 = run_cli(["init"], cwd=sample_project)
    assert res2.returncode == 1
    assert "Already initialized" in res2.stderr


def test_fork_save_mark_diff_and_open_from_anywhere(sample_project: Path) -> None:
    proj = ur.init(sample_project)
    assert ur.current_workspace(sample_project) is None

    # Fork default -> n0.
    ws1 = proj.fork()
    assert ws1.head == "n0"
    assert ws1.base == "n0"
    assert (ws1.path / "app.py").is_file()

    # Open works from project root, nested subdir, and inside workspace.
    sub = ws1.path / "nested"
    sub.mkdir()
    assert ur.open(sample_project).root == proj.root
    assert ur.open(sub).root == proj.root
    cur = ur.current_workspace(sub)
    assert cur is not None and cur.id == ws1.id

    # Edit and save supported via CLI.
    (ws1.path / "app.py").write_text(
        "def alpha():\n    return 10\n\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
    )
    res = run_cli(
        ["save", "supported", "alpha returns 10", "--tag", "kind=refactor", "--tag", "rev=2"],
        cwd=ws1.path,
        check=True,
    )
    assert "n1" in res.stdout
    assert "supported" in res.stdout

    n1 = proj.node("n1")
    assert n1.parents == ["n0"]
    assert n1.status == "supported"
    assert n1.note == "alpha returns 10"
    assert n1.tags == {"kind": "refactor", "rev": 2}
    assert n1.files_changed == ["app.py"]
    assert n1.diff_stat["files"] == 1
    assert n1.diff_stat["insertions"] == 1
    assert n1.diff_stat["deletions"] == 1

    # Unchanged save updates metadata in place without minting a new node.
    run_cli(["save", "not_supported", "retracted"], cwd=ws1.path, check=True)
    assert ws1.head == "n1"
    assert proj.node("n1").status == "not_supported"
    assert proj.node("n1").note == "retracted"

    # Mark from project root restores supported.
    run_cli(["mark", "n1", "supported", "confirmed", "--tag", "ok=true"], cwd=sample_project, check=True)
    n1 = proj.node("n1")
    assert n1.status == "supported"
    assert n1.note == "confirmed"
    assert n1.tags["ok"] is True

    # Fork from project with no arg defaults to latest supported node (n1).
    ws2_path = Path(run_cli(["fork", "--name", "exp-two"], cwd=sample_project, check=True).stdout.strip())
    ws2 = proj.workspace("exp-two")
    assert ws2.path == ws2_path
    assert ws2.head == "n1"
    assert "return 10" in (ws2.path / "app.py").read_text(encoding="utf-8")

    # Diff checks (project & workspace).
    d_proj = run_cli(["diff", "n1"], cwd=sample_project, check=True).stdout
    assert "-    return 1" in d_proj and "+    return 10" in d_proj
    d_stat = run_cli(["diff", "n0", "n1", "--stat"], cwd=sample_project, check=True).stdout
    assert "app.py" in d_stat

    # Unchanged save on n0 mints a new node instead of corrupting root n0.
    ws_root = proj.fork("n0")
    n_from_root = ws_root.save("note on copy", status="supported")
    assert n_from_root.id != "n0"
    assert n_from_root.parents == ["n0"]
    assert proj.node("n0").status == "open"
    assert proj.node("n0").note == "initial snapshot"


def test_apply_clean_merge_and_multiparent_lineage(sample_project: Path) -> None:
    proj = ur.init(sample_project)
    ws_a = proj.fork("n0", name="branch-a")
    ws_b = proj.fork("n0", name="branch-b")

    # Branch A edits alpha() and adds a.txt.
    (ws_a.path / "app.py").write_text(
        "def alpha():\n    return 100\n\n\ndef beta():\n    return 2\n",
        encoding="utf-8",
    )
    (ws_a.path / "a.txt").write_text("from a\n", encoding="utf-8")
    n_a = ws_a.save("branch A", status="supported")

    # Branch B edits beta() (non-overlapping in same file!) and adds b.txt.
    (ws_b.path / "app.py").write_text(
        "def alpha():\n    return 1\n\n\ndef beta():\n    return 200\n",
        encoding="utf-8",
    )
    (ws_b.path / "b.txt").write_text("from b\n", encoding="utf-8")
    n_b = ws_b.save("branch B", status="supported")

    # Apply n_a into ws_b -> clean 3-way merge.
    res = run_cli(["apply", n_a.id], cwd=ws_b.path, check=True)
    assert "merged cleanly" in res.stdout
    assert "CONFLICT" not in res.stdout

    merged_py = (ws_b.path / "app.py").read_text(encoding="utf-8")
    assert "return 100" in merged_py
    assert "return 200" in merged_py
    assert (ws_b.path / "a.txt").read_text(encoding="utf-8") == "from a\n"
    assert (ws_b.path / "b.txt").read_text(encoding="utf-8") == "from b\n"
    assert ws_b.pending_parents == [n_a.id]

    # Next save records multi-parent DAG lineage in both node JSON and git commit!
    n_merge = ws_b.save("combined A + B", status="supported")
    assert n_merge.parents == [n_b.id, n_a.id]
    assert ws_b.pending_parents == []

    # Verify git commit actually has 2 parents!
    rev = proj.store.git("rev-list", "--parents", "-n", "1", n_merge.commit).stdout.strip().split()
    assert len(rev) == 3  # commit + 2 parents


def test_apply_conflict_markers_and_reset(sample_project: Path) -> None:
    proj = ur.init(sample_project)
    ws_a = proj.fork("n0")
    ws_b = proj.fork("n0")

    (ws_a.path / "README.txt").write_text("line1\nVERSION_A\nline3\n", encoding="utf-8")
    n_a = ws_a.save("A change", status="open")

    (ws_b.path / "README.txt").write_text("line1\nVERSION_B\nline3\n", encoding="utf-8")
    n_b = ws_b.save("B change", status="open")

    res = run_cli(["apply", n_a.id], cwd=ws_b.path, check=True)
    assert "CONFLICT" in res.stdout

    content = (ws_b.path / "README.txt").read_text(encoding="utf-8")
    assert "<<<<<<< ours" in content
    assert "VERSION_B" in content
    assert "=======" in content
    assert "VERSION_A" in content
    assert f">>>>>>> {n_a.id}" in content
    assert ws_b.pending_parents == [n_a.id]

    # Reset discards conflict markers, extra files, and pending_parents!
    (ws_b.path / "scratch.txt").write_text("junk", encoding="utf-8")
    run_cli(["reset"], cwd=ws_b.path, check=True)
    assert (ws_b.path / "README.txt").read_text(encoding="utf-8") == "line1\nVERSION_B\nline3\n"
    assert not (ws_b.path / "scratch.txt").exists()
    assert ws_b.pending_parents == []
    assert ws_b.head == n_b.id

    # Reset to n0 moves head and restores files to n0.
    run_cli(["reset", "n0"], cwd=ws_b.path, check=True)
    assert ws_b.head == "n0"
    assert (ws_b.path / "README.txt").read_text(encoding="utf-8") == "line1\nline2\nline3\n"


def test_shared_paths_status_log_and_export(sample_project: Path, tmp_path: Path) -> None:
    shared_dir = sample_project / "shared_data"
    shared_dir.mkdir()
    (shared_dir / "ref.bin").write_bytes(b"shared-payload")

    write_custom_config(
        sample_project,
        """
[workspace]
exclude = ["__pycache__/", "*.pyc"]
shared = ["shared_data"]
max_file_mb = 50
max_total_mb = 500

[resources.cpu]
slots = 2
""".strip()
        + "\n",
    )
    proj = ur.init(sample_project)
    # shared_data is excluded from code.git!
    assert "shared_data/ref.bin" not in proj.store.files(proj.node("n0").commit)

    ws = proj.fork()
    assert (ws.path / "shared_data").is_symlink()
    assert (ws.path / "shared_data" / "ref.bin").read_bytes() == b"shared-payload"

    (ws.path / "extra.py").write_text("x = 42\n", encoding="utf-8")
    n1 = ws.save("added extra", status="supported")

    # Project & workspace status --json.
    st_proj = json.loads(run_cli(["status", "--json"], cwd=sample_project, check=True).stdout)
    assert st_proj["scope"] == "project"
    assert st_proj["nodes"]["total"] == 2
    assert st_proj["nodes"]["supported"] == 1
    assert st_proj["resources"]["cpu"]["total"] == 2

    st_ws = json.loads(run_cli(["status", "--json"], cwd=ws.path, check=True).stdout)
    assert st_ws["scope"] == "workspace"
    assert st_ws["head"] == n1.id
    assert st_ws["dirty_files"] == []

    # Log human + JSON + filter.
    log_txt = run_cli(["log"], cwd=sample_project, check=True).stdout
    assert "n0" in log_txt and "n1" in log_txt and "[+]" in log_txt
    log_json = json.loads(run_cli(["log", "--status", "supported", "--json"], cwd=sample_project, check=True).stdout)
    assert [entry["id"] for entry in log_json] == [n1.id]

    # Export node.
    export_dir = tmp_path / "exported"
    run_cli(["export", n1.id, str(export_dir)], cwd=sample_project, check=True)
    assert (export_dir / "extra.py").read_text(encoding="utf-8") == "x = 42\n"
    assert (export_dir / "app.py").is_file()


def test_empty_project_store_root_config_and_workspace_fork_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UR_STORE", raising=False)
    empty_proj = tmp_path / "empty_proj"
    empty_proj.mkdir()
    custom_store = tmp_path / "custom_store"
    write_custom_config(
        empty_proj,
        f"""
[workspace]
exclude = ["__pycache__/"]
shared = []

[resources.cpu]
slots = 2
env = {{ THREADS = "1" }}

[store]
root = {json.dumps(str(custom_store))}
""".strip()
        + "\n",
    )
    proj = ur.init(empty_proj)
    assert proj.store.root == custom_store.resolve()
    assert proj.cfg.resources["cpu"].slots == [{"env": {"THREADS": "1"}}, {"env": {"THREADS": "1"}}]

    # Create n1 (supported) and n2 (open) inside ws1; `ur fork` inside ws1 defaults to ws1.head (n2).
    ws1 = proj.fork()
    (ws1.path / "f.txt").write_text("one\n", encoding="utf-8")
    n1 = ws1.save("one", status="supported")
    (ws1.path / "f.txt").write_text("two\n", encoding="utf-8")
    n2 = ws1.save("two", status="open")
    assert n1.status == "supported" and n2.status == "open"

    ws_from_ws = Path(run_cli(["fork"], cwd=ws1.path, check=True).stdout.strip())
    child_ws = ur.current_workspace(ws_from_ws)
    assert child_ws is not None
    assert child_ws.head == n2.id
    assert (child_ws.path / "f.txt").read_text(encoding="utf-8") == "two\n"

    # Note-only save on supported node preserves status="supported"; status-only preserves note.
    ws_sup = proj.fork(n1.id)
    ws_sup.save("updated note")
    assert proj.node(n1.id).status == "supported"
    assert proj.node(n1.id).note == "updated note"
    run_cli(["save", "open"], cwd=ws_sup.path, check=True)
    assert proj.node(n1.id).status == "open"
    assert proj.node(n1.id).note == "updated note"

