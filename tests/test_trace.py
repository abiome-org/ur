"""Tests for universal agent transcript detection and `ur trace` across all harnesses."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

import ur
from ur import trace

from conftest import run_cli


@pytest.fixture(autouse=True)
def _outside_any_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the agent running this suite: detection walks real parent processes and transcript lookup reads real env."""
    monkeypatch.setattr(trace, "_ancestor_chain", lambda pid=None: [(os.getpid(), "pytest")])
    for key in ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "ANTIGRAVITY_APP_DATA_DIR", "T3CODE_HOME"):
        monkeypatch.delenv(key, raising=False)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_detect_and_trace_prime_agent(tmp_path: Path) -> None:
    sdir = tmp_path / ".prime" / "agent" / "sessions"
    tfile = _write_jsonl(
        sdir / "sess-prime-1.jsonl",
        [
            {"type": "session", "version": 3, "id": "sess-prime-1", "timestamp": "2026-12-04T20:00:00Z"},
            {"type": "model_change", "id": "m1", "provider": "opencode-go", "modelId": "kimi-k2.6", "timestamp": "2026-12-04T20:00:01Z"},
            {"type": "message", "timestamp": 1000.0, "message": {"role": "user", "content": [{"type": "text", "text": "Optimize solver convergence"}]}},
            {
                "type": "message",
                "timestamp": 1010.0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Trying preconditioned CG"},
                        {"type": "toolCall", "id": "tc1", "name": "repl", "arguments": {"code": "ur.run('python solve.py')"}},
                    ],
                },
            },
            {"type": "message", "timestamp": 1020.0, "message": {"role": "toolResult", "content": [{"type": "text", "text": "residual=1e-9"}]}},
            {"type": "message", "timestamp": 2000.0, "message": {"role": "assistant", "content": [{"type": "text", "text": "After cutoff entry"}]}},
        ],
    )
    env = {
        "PRIME_AGENT_INTERNAL_DAEMON_WORKER_ACTIVE_SESSION_ID": "sess-prime-1",
    }
    agent = trace.detect_agent(tmp_path, env=env, home=tmp_path)
    assert agent["harness"] == "prime-agent"
    assert agent["session_id"] == "sess-prime-1"
    assert agent["transcript"] == str(tfile)
    assert agent["model"] == "opencode-go/kimi-k2.6"

    turns = trace.read_trace(agent, cutoff=1500.0)
    assert len(turns) == 3
    assert [t["role"] for t in turns] == ["user", "assistant", "tool"]
    assert turns[1]["tool_calls"][0]["name"] == "repl"
    assert turns[2]["tool_output"] == "residual=1e-9"

    # Grep across tool_output and limit.
    grepped = trace.read_trace(agent, cutoff=1500.0, grep="residual=1e-9")
    assert len(grepped) == 1 and grepped[0]["index"] == 2
    limited = trace.read_trace(agent, cutoff=1500.0, limit=2)
    assert [t["index"] for t in limited] == [1, 2]


def test_detect_and_trace_antigravity(tmp_path: Path) -> None:
    app_data = tmp_path / "agy_data"
    conv_id = "conv-agy-42"
    tfile = _write_jsonl(
        app_data / "brain" / conv_id / ".system_generated" / "logs" / "transcript.jsonl",
        [
            {"type": "USER_INPUT", "content": "Investigate kernel occupancy", "created_at": "2026-12-01T10:00:00Z"},
            {
                "type": "PLANNER_RESPONSE",
                "model": "gemini-4-neon",
                "thinking": "Checking warp stalls",
                "response": "Running ncu profiler",
                "tool_calls": [{"name": "run_command", "arguments": {"CommandLine": "ncu ./kernel"}}],
                "created_at": "2026-12-01T10:00:10Z",
            },
            {"type": "GENERIC", "content": "stall_wait=12%", "created_at": "2026-12-01T10:00:20Z"},
            {"type": "USER_INPUT", "content": "Future message", "created_at": "2026-12-01T12:00:00Z"},
        ],
    )
    env = {
        "ANTIGRAVITY_CONVERSATION_ID": conv_id,
        "ANTIGRAVITY_APP_DATA_DIR": str(app_data),
        "ANTIGRAVITY_TRAJECTORY_ID": "traj-9",
    }
    agent = trace.detect_agent(tmp_path, env=env, home=tmp_path)
    assert agent["harness"] == "antigravity"
    assert agent["session_id"] == conv_id
    assert agent["transcript"] == str(tfile)
    assert agent["model"] == "gemini-4-neon"
    assert agent["trajectory_id"] == "traj-9"

    cutoff = trace.parse_timestamp("2026-12-01T10:01:00Z")
    turns = trace.read_trace(agent, cutoff=cutoff)
    assert len(turns) == 3
    assert turns[0]["role"] == "user"
    assert turns[1]["role"] == "assistant" and turns[1]["tool_calls"][0]["name"] == "run_command"
    assert turns[2]["role"] == "tool" and "stall_wait=12%" in (turns[2]["tool_output"] or "")

    # Also test ANTIGRAVITY_SOURCE_METADATA fallback when ANTIGRAVITY_CONVERSATION_ID is absent.
    env_meta = {
        "ANTIGRAVITY_SOURCE_METADATA": json.dumps({"tool": {"conversationId": conv_id}}),
        "ANTIGRAVITY_APP_DATA_DIR": str(app_data),
    }
    agent2 = trace.detect_agent(tmp_path, env=env_meta, home=tmp_path)
    assert agent2["harness"] == "antigravity" and agent2["session_id"] == conv_id


def test_detect_and_trace_claude_code_via_proc_session_file(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    proj_cwd = tmp_path / "myproj"
    proj_cwd.mkdir(parents=True)
    slug = str(proj_cwd.resolve()).replace("/", "-")
    sid = "claude-sess-777"

    # Mock ~/.claude/sessions/<current_pid>.json (picked up by /proc ancestor walk).
    sessions_dir = fake_home / ".claude" / "sessions"
    sessions_dir.mkdir(parents=True)
    (sessions_dir / f"{os.getpid()}.json").write_text(
        json.dumps({"sessionId": sid, "cwd": str(proj_cwd.resolve()), "model": "claude-opus-4"}),
        encoding="utf-8",
    )

    tfile = _write_jsonl(
        fake_home / ".claude" / "projects" / slug / f"{sid}.jsonl",
        [
            {"type": "custom-title", "customTitle": "Ignored"},
            {"type": "queue-operation", "operation": "enqueue", "timestamp": "2026-12-01T01:00:00Z"},
            {
                "type": "user",
                "timestamp": "2026-12-01T01:00:01Z",
                "message": {"role": "user", "content": "Test hypothesis H1"},
            },
            {
                "type": "assistant",
                "timestamp": "2026-12-01T01:00:05Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Running ablation"},
                        {"type": "tool_use", "name": "Bash", "input": {"command": "pytest"}},
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-12-01T01:00:08Z",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "content": "3 passed"}],
                },
            },
        ],
    )

    agent = trace.detect_agent(proj_cwd, env={}, home=fake_home, pid=os.getpid())
    assert agent["harness"] == "claude-code"
    assert agent["session_id"] == sid
    assert agent["transcript"] == str(tfile)
    assert agent["model"] == "claude-opus-4"

    turns = trace.read_trace(agent)
    assert len(turns) == 3
    assert turns[0]["role"] == "user" and turns[0]["text"] == "Test hypothesis H1"
    assert turns[1]["role"] == "assistant" and turns[1]["tool_calls"][0]["name"] == "Bash"
    assert turns[2]["role"] == "tool" and turns[2]["tool_output"] == "3 passed"


def test_detect_and_trace_codex_rollout(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    tid = "01a24119-4494-7093-ab14-18091276f680"
    rollout = _write_jsonl(
        fake_home / ".codex" / "sessions" / "2026" / "12" / "04" / f"rollout-2026-12-04T10-00-00-{tid}.jsonl",
        [
            {"type": "session_meta", "timestamp": "2026-12-04T10:00:00.000Z", "payload": {"id": tid, "cwd": str(tmp_path)}},
            {"type": "turn_context", "timestamp": "2026-12-04T10:00:01.000Z", "payload": {"model": "gpt-5.3-codex"}},
            {
                "type": "response_item",
                "timestamp": "2026-12-04T10:00:02.123456789Z",
                "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Profile FFT"}]},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-04T10:00:04.000Z",
                "payload": {"type": "custom_tool_call", "name": "shell", "input": {"cmd": "python fft.py"}},
            },
            {
                "type": "response_item",
                "timestamp": "2026-12-04T10:00:06.000Z",
                "payload": {"type": "custom_tool_call_output", "output": "gflops=412.5"},
            },
        ],
    )
    agent = trace.detect_agent(tmp_path, env={"CODEX_THREAD_ID": tid}, home=fake_home)
    assert agent["harness"] == "codex"
    assert agent["session_id"] == tid
    assert agent["transcript"] == str(rollout)
    assert agent["model"] == "gpt-5.3-codex"

    turns = trace.read_trace(agent)
    assert len(turns) == 3
    assert turns[0]["text"] == "Profile FFT"
    assert turns[1]["tool_calls"][0]["name"] == "shell"
    assert turns[2]["tool_output"] == "gflops=412.5"


def test_detect_and_trace_t3code_sqlite_and_shell_fallback(tmp_path: Path) -> None:
    t3_home = tmp_path / "t3"
    db_path = t3_home / "userdata" / "statev2.sqlite"
    db_path.parent.mkdir(parents=True)
    con = sqlite3.connect(db_path)
    con.execute(
        "CREATE TABLE orchestration_v2_projection_messages "
        "(message_id TEXT, thread_id TEXT, role TEXT, payload_json TEXT, search_text TEXT, created_at TEXT)"
    )
    con.execute(
        "INSERT INTO orchestration_v2_projection_messages VALUES (?, ?, ?, ?, ?, ?)",
        ("m1", "thr-1", "user", json.dumps({"text": "Run sweep"}), "Run sweep", "2026-12-04T08:00:00Z"),
    )
    con.execute(
        "INSERT INTO orchestration_v2_projection_messages VALUES (?, ?, ?, ?, ?, ?)",
        ("m2", "thr-1", "assistant", json.dumps({"text": "Sweep done"}), "Sweep done", "2026-12-04T08:01:00Z"),
    )
    con.commit()
    con.close()

    agent = trace.detect_agent(
        tmp_path,
        env={"T3CODE_THREAD_ID": "thr-1", "T3CODE_HOME": str(t3_home)},
        home=tmp_path,
    )
    assert agent["harness"] == "t3-code"
    assert agent["transcript"] == f"sqlite://{db_path}#thread=thr-1"
    turns = trace.read_trace(agent)
    assert [t["text"] for t in turns] == ["Run sweep", "Sweep done"]

    # Shell fallback ALWAYS populates harness + session_id.
    fb = trace.detect_agent(tmp_path, env={}, home=tmp_path / "empty_home")
    assert fb["harness"] == "shell"
    assert fb["session_id"].startswith("ppid-")


def test_cli_trace_node_and_run_with_cutoff_and_grep(
    sample_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tfile = _write_jsonl(
        tmp_path / "agent.jsonl",
        [
            {"role": "user", "content": "Try lr=1e-3", "timestamp": 100.0},
            {"role": "assistant", "content": "Hypothesis confirmed: energy conserved", "timestamp": 200.0},
            {"role": "assistant", "content": "Unrelated future turn", "timestamp": 9_999_999_999.0},
        ],
    )
    monkeypatch.setenv("UR_HARNESS", "custom-harness")
    monkeypatch.setenv("UR_SESSION_ID", "sess-99")
    monkeypatch.setenv("UR_TRANSCRIPT", str(tfile))
    monkeypatch.setenv("UR_MODEL", "test-model")

    proj = ur.init(sample_project)
    ws = proj.fork()
    (ws.path / "app.py").write_text("x = 1\n", encoding="utf-8")
    n1 = ws.save("saved under mocked harness", status="supported")
    r1 = ws.run("python3 -c 'print(1)'")

    # Python API trace respects cutoff (drops the year-2286 turn).
    turns = proj.trace(n1.id)
    assert len(turns) == 2
    assert turns[1]["text"] == "Hypothesis confirmed: energy conserved"

    # CLI `ur trace` on both node and run with --grep and --json.
    out_json = run_cli(["trace", n1.id, "--grep", "energy", "--json"], cwd=sample_project, check=True).stdout
    parsed = json.loads(out_json)
    assert len(parsed) == 1
    assert "energy conserved" in parsed[0]["text"]

    out_human = run_cli(["trace", r1.id, "--limit", "1"], cwd=sample_project, check=True).stdout
    assert "custom-harness" in out_human
    assert "energy conserved" in out_human


def test_archived_codex_transcript_recovery_and_nested_t3_thread_id(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    tid = "01a26353-7750-7051-9245-aeb98ad82dba"
    orig = _write_jsonl(
        fake_home / ".codex" / "sessions" / "2026" / "12" / "10" / f"rollout-2026-12-10T21-19-04-{tid}.jsonl",
        [
            {"type": "session_meta", "timestamp": "2026-12-10T21:19:04Z", "payload": {"id": tid, "cwd": str(tmp_path)}},
            {
                "type": "response_item",
                "timestamp": "2026-12-10T21:19:10Z",
                "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Recovered archived rollout"}]},
            },
        ],
    )
    agent = trace.detect_agent(
        tmp_path,
        env={"CODEX_THREAD_ID": tid, "T3CODE_THREAD_ID": "t3-nested-99"},
        home=fake_home,
    )
    assert agent["harness"] == "codex"
    assert agent["transcript"] == str(orig)
    assert agent["t3_thread_id"] == "t3-nested-99"

    # Simulate Codex archiving the rollout into ~/.codex/archived_sessions/ (original path vanishes).
    archived = fake_home / ".codex" / "archived_sessions" / orig.name
    archived.parent.mkdir(parents=True, exist_ok=True)
    orig.rename(archived)
    assert not orig.exists()

    # read_trace() automatically recovers the archived transcript!
    turns = trace.read_trace(agent, home=fake_home)
    assert len(turns) == 1
    assert turns[0]["text"] == "Recovered archived rollout"

