"""Universal agent transcript detection and normalization (`ur trace`).

Supports:
  1. Explicit overrides: UR_HARNESS, UR_SESSION_ID, UR_TRANSCRIPT, UR_MODEL
  2. Prime Agent (session dir / active session id -> .jsonl)
  3. Antigravity / AGY (conversation id + app data dir -> transcript.jsonl)
  4. Claude Code (CLAUDE_SESSION_ID or /proc ppid walk -> ~/.claude/sessions/<pid>.json -> projects/*/<sid>.jsonl)
  5. Codex (CODEX_THREAD_ID or ancestor process -> ~/.codex/sessions/*/*/*/rollout-*.jsonl)
  6. T3 Code (T3CODE_THREAD_ID + T3CODE_HOME -> sqlite://.../statev2.sqlite#thread=<id>)
  7. OpenCode / Cursor / Terminal / shell fallback (always populated)
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from .util import read_json


# ---------------------------------------------------------------------------
# /proc ancestor PID walking (Linux)
# ---------------------------------------------------------------------------

def _read_proc_ppid_comm(pid: int) -> tuple[int, str] | None:
    try:
        data = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    try:
        lpar = data.index("(")
        rpar = data.rindex(")")
        comm = data[lpar + 1 : rpar]
        rest = data[rpar + 2 :].split()
        ppid = int(rest[1])
        return ppid, comm
    except (ValueError, IndexError):
        return None


def _ancestor_chain(start_pid: int | None = None, max_depth: int = 64) -> list[tuple[int, str]]:
    """Return [(pid, comm), ...] starting at start_pid up to PID 1."""
    cur = start_pid if start_pid is not None else os.getpid()
    seen: set[int] = set()
    chain: list[tuple[int, str]] = []
    while cur > 0 and cur not in seen and len(chain) < max_depth:
        seen.add(cur)
        info = _read_proc_ppid_comm(cur)
        if info is None:
            chain.append((cur, ""))
            if cur == os.getpid():
                cur = os.getppid()
                continue
            break
        ppid, comm = info
        chain.append((cur, comm))
        if ppid <= 1 or ppid == cur:
            break
        cur = ppid
    return chain


# ---------------------------------------------------------------------------
# Harness detectors
# ---------------------------------------------------------------------------

def _peek_prime_model(path: Path) -> str | None:
    found: str | None = None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"model_change"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and obj.get("type") == "model_change" and obj.get("modelId"):
                    prov = obj.get("provider")
                    mid = str(obj["modelId"])
                    found = f"{prov}/{mid}" if prov and "/" not in mid else mid
    except OSError:
        return None
    return found


def _detect_prime(
    env: Mapping[str, str],
    home: Path,
    ancestors: list[tuple[int, str]],
) -> dict[str, Any] | None:
    session_dir_raw = (
        env.get("PRIME_AGENT_CODING_AGENT_SESSION_DIR")
        or env.get("PRIME_AGENT_SESSION_DIR")
        or env.get("RLM_SESSION_DIR")
    )
    session_id = (
        env.get("PRIME_AGENT_INTERNAL_DAEMON_WORKER_ACTIVE_SESSION_ID")
        or env.get("PRIME_AGENT_SESSION_ID")
    )
    has_prime_ancestor = any("prime-agent" in comm.lower() for _, comm in ancestors)
    if not session_dir_raw and not session_id and not has_prime_ancestor:
        return None

    agent_dir = Path(
        env.get("PRIME_AGENT_CODING_AGENT_DIR")
        or env.get("PI_CODING_AGENT_DIR")
        or (home / ".prime" / "agent")
    ).expanduser()
    search_dir = Path(session_dir_raw).expanduser() if session_dir_raw else (agent_dir / "sessions")

    transcript: str | None = None
    if search_dir.is_file():
        transcript = str(search_dir)
        if not session_id:
            session_id = search_dir.stem
    elif search_dir.is_dir():
        candidates: list[Path] = []
        if session_id:
            exact = search_dir / f"{session_id}.jsonl"
            if exact.is_file():
                candidates = [exact]
            else:
                candidates = sorted(
                    search_dir.glob(f"*{session_id}*.jsonl"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
        if not candidates:
            jsonl_files = [
                p for p in (list(search_dir.glob("*.jsonl")) + list(search_dir.glob("*/*.jsonl")))
                if not p.name.endswith((".window-cache.json", "inbox.jsonl", "semantic-edges.jsonl", "telemetry.jsonl"))
            ]
            candidates = sorted(jsonl_files, key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            transcript = str(candidates[0])
            if not session_id:
                session_id = candidates[0].stem

    model = env.get("PRIME_AGENT_MODEL") or None
    provider = env.get("PRIME_AGENT_MODEL_PROVIDER") or None
    if model and provider and "/" not in model:
        model = f"{provider}/{model}"
    if not model and transcript:
        model = _peek_prime_model(Path(transcript))

    return {
        "harness": "prime-agent",
        "session_id": session_id or f"ppid-{os.getppid()}",
        "transcript": transcript,
        "model": model,
    }


def _peek_agy_model(path: Path) -> str | None:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            chunk = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for line in reversed(chunk.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("model"):
            return str(obj["model"])
    return None


def _detect_antigravity(env: Mapping[str, str], home: Path) -> dict[str, Any] | None:
    conv_id = env.get("ANTIGRAVITY_CONVERSATION_ID")
    if not conv_id and env.get("ANTIGRAVITY_SOURCE_METADATA"):
        try:
            meta = json.loads(env["ANTIGRAVITY_SOURCE_METADATA"])
            if isinstance(meta, dict):
                conv_id = meta.get("conversationId") or (
                    meta.get("tool", {}).get("conversationId") if isinstance(meta.get("tool"), dict) else None
                )
        except json.JSONDecodeError:
            conv_id = None
    if not conv_id:
        return None

    app_data = Path(env.get("ANTIGRAVITY_APP_DATA_DIR") or (home / ".gemini" / "antigravity")).expanduser()
    logs_dir = app_data / "brain" / conv_id / ".system_generated" / "logs"
    transcript_path = logs_dir / "transcript.jsonl"
    if not transcript_path.is_file() and (logs_dir / "transcript_full.jsonl").is_file():
        transcript_path = logs_dir / "transcript_full.jsonl"

    transcript = str(transcript_path) if transcript_path.is_file() else str(logs_dir / "transcript.jsonl")
    model = env.get("ANTIGRAVITY_MODEL") or (_peek_agy_model(transcript_path) if transcript_path.is_file() else None)

    out: dict[str, Any] = {
        "harness": "antigravity",
        "session_id": conv_id,
        "transcript": transcript,
        "model": model,
    }
    if env.get("ANTIGRAVITY_TRAJECTORY_ID"):
        out["trajectory_id"] = env["ANTIGRAVITY_TRAJECTORY_ID"]
    return out


def _find_claude_transcript(claude_home: Path, session_id: str, cwd: str | None) -> str | None:
    projects_dir = claude_home / "projects"
    if not projects_dir.is_dir():
        return None
    if cwd:
        for slug in (cwd.replace("/", "-"), re.sub(r"[^A-Za-z0-9-]", "-", cwd)):
            candidate = projects_dir / slug / f"{session_id}.jsonl"
            if candidate.is_file():
                return str(candidate)
    for match in projects_dir.glob(f"*/{session_id}.jsonl"):
        if match.is_file():
            return str(match)
    return None


def _detect_claude(
    env: Mapping[str, str],
    home: Path,
    cwd: Path,
    ancestors: list[tuple[int, str]],
) -> dict[str, Any] | None:
    claude_home = Path(env.get("CLAUDE_CONFIG_DIR") or (home / ".claude")).expanduser()
    session_id = env.get("CLAUDE_SESSION_ID")
    session_cwd: str | None = str(cwd)
    model = env.get("CLAUDE_MODEL") or env.get("ANTHROPIC_MODEL") or None

    if not session_id:
        sessions_dir = claude_home / "sessions"
        if sessions_dir.is_dir():
            for pid, _ in ancestors:
                sp = sessions_dir / f"{pid}.json"
                if sp.is_file():
                    data = read_json(sp)
                    if isinstance(data, dict) and (data.get("sessionId") or data.get("session_id")):
                        session_id = str(data.get("sessionId") or data.get("session_id"))
                        if data.get("cwd"):
                            session_cwd = str(data["cwd"])
                        if not model and data.get("model"):
                            model = str(data["model"])
                        break

    if not session_id:
        return None

    transcript = _find_claude_transcript(claude_home, session_id, session_cwd)
    return {
        "harness": "claude-code",
        "session_id": session_id,
        "transcript": transcript,
        "model": model,
    }


def _find_codex_rollout(codex_home: Path, thread_id: str | None, cwd: Path) -> tuple[str | None, str | None]:
    sessions_dir = codex_home / "sessions"
    archived_dir = codex_home / "archived_sessions"
    search_roots = [d for d in (sessions_dir, archived_dir) if d.is_dir()]
    if not search_roots:
        return thread_id, None

    if thread_id:
        for root in search_roots:
            matches = sorted(
                root.rglob(f"rollout-*{thread_id}*.jsonl"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return thread_id, str(matches[0])
        return thread_id, None

    # Fallback: scan most recent rollout files and match cwd from session_meta line.
    cwd_resolved = str(cwd.resolve())
    rollouts: list[Path] = []
    for root in search_roots:
        rollouts.extend(root.rglob("rollout-*.jsonl"))
    rollouts = sorted(rollouts, key=lambda p: p.stat().st_mtime, reverse=True)[:25]
    for path in rollouts:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                first = f.readline()
            obj = json.loads(first)
        except Exception:
            continue
        payload = obj.get("payload") if isinstance(obj, dict) else None
        if not isinstance(payload, dict):
            continue
        rcwd = payload.get("cwd")
        if rcwd and str(Path(rcwd).resolve()) == cwd_resolved:
            tid = str(payload.get("id") or payload.get("session_id") or path.stem)
            return tid, str(path)

    # Check session_index.jsonl last entry if codex ancestor was detected.
    index_path = codex_home / "session_index.jsonl"
    if index_path.is_file():
        lines = [ln.strip() for ln in index_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        for ln in reversed(lines[-10:]):
            try:
                entry = json.loads(ln)
            except json.JSONDecodeError:
                continue
            eid = entry.get("id")
            if eid:
                for root in search_roots:
                    matches = sorted(
                        root.rglob(f"rollout-*{eid}*.jsonl"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if matches:
                        return str(eid), str(matches[0])
    return None, None


def _peek_codex_model(path: Path) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for _ in range(30):
                line = f.readline()
                if not line:
                    break
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "turn_context" and isinstance(obj.get("payload"), dict):
                    if obj["payload"].get("model"):
                        return str(obj["payload"]["model"])
    except OSError:
        return None
    return None


def _detect_codex(
    env: Mapping[str, str],
    home: Path,
    cwd: Path,
    ancestors: list[tuple[int, str]],
) -> dict[str, Any] | None:
    thread_id = env.get("CODEX_THREAD_ID") or env.get("CODEX_SESSION_ID")
    has_codex_ancestor = any("codex" in comm.lower() for _, comm in ancestors)
    if not thread_id and not has_codex_ancestor:
        return None

    codex_home = Path(env.get("CODEX_HOME") or (home / ".codex")).expanduser()
    tid, transcript = _find_codex_rollout(codex_home, thread_id, cwd)
    if not tid and not thread_id:
        return None
    model = env.get("CODEX_MODEL") or (_peek_codex_model(Path(transcript)) if transcript else None)
    return {
        "harness": "codex",
        "session_id": tid or thread_id or f"ppid-{os.getppid()}",
        "transcript": transcript,
        "model": model,
    }


def _detect_t3code(env: Mapping[str, str], home: Path) -> dict[str, Any] | None:
    thread_id = env.get("T3CODE_THREAD_ID")
    if not thread_id:
        return None
    t3_home = Path(env.get("T3CODE_HOME") or (home / ".t3")).expanduser()
    db_path = t3_home / "userdata" / "statev2.sqlite"
    transcript = f"sqlite://{db_path}#thread={thread_id}" if db_path.is_file() else None
    return {
        "harness": "t3-code",
        "session_id": thread_id,
        "transcript": transcript,
        "model": env.get("T3CODE_MODEL") or None,
    }


def _detect_other(env: Mapping[str, str]) -> dict[str, Any]:
    if env.get("OPENCODE_SESSION_ID"):
        return {
            "harness": "opencode",
            "session_id": env["OPENCODE_SESSION_ID"],
            "transcript": None,
            "model": env.get("OPENCODE_MODEL") or None,
        }
    if env.get("CURSOR_TRACE_ID"):
        return {
            "harness": "cursor",
            "session_id": env["CURSOR_TRACE_ID"],
            "transcript": None,
            "model": env.get("CURSOR_MODEL") or None,
        }
    if env.get("TERM_SESSION_ID"):
        return {
            "harness": "terminal",
            "session_id": env["TERM_SESSION_ID"],
            "transcript": None,
            "model": None,
        }
    return {
        "harness": "shell",
        "session_id": f"ppid-{os.getppid()}",
        "transcript": None,
        "model": None,
    }


def detect_agent(
    cwd: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    pid: int | None = None,
) -> dict[str, Any]:
    """Auto-detect the active coding agent harness, session id, transcript path, and model."""
    e = os.environ if env is None else env
    h = (Path.home() if home is None else home).expanduser()
    work_cwd = (Path.cwd() if cwd is None else cwd).resolve()

    # Check explicit UR_* overrides first.
    ov_harness = e.get("UR_HARNESS")
    ov_sid = e.get("UR_SESSION_ID")
    ov_transcript = e.get("UR_TRANSCRIPT")
    ov_model = e.get("UR_MODEL")

    if ov_harness and ov_sid:
        return {
            "harness": ov_harness,
            "session_id": ov_sid,
            "transcript": ov_transcript or None,
            "model": ov_model or None,
        }

    ancestors = _ancestor_chain(pid)
    detected = (
        _detect_prime(e, h, ancestors)
        or _detect_antigravity(e, h)
        or _detect_claude(e, h, work_cwd, ancestors)
        or _detect_codex(e, h, work_cwd, ancestors)
        or _detect_t3code(e, h)
        or _detect_other(e)
    )

    if ov_harness:
        detected["harness"] = ov_harness
    if ov_sid:
        detected["session_id"] = ov_sid
    if ov_transcript:
        detected["transcript"] = ov_transcript
    if ov_model:
        detected["model"] = ov_model
    # Preserve outer T3 Code thread ID when running a nested harness inside T3.
    if e.get("T3CODE_THREAD_ID") and detected.get("harness") != "t3-code":
        detected["t3_thread_id"] = e["T3CODE_THREAD_ID"]
    return detected


# ---------------------------------------------------------------------------
# Transcript parsing & normalization (`ur trace`)
# ---------------------------------------------------------------------------

_ISO_FRAC_RE = re.compile(r"(\.\d{6})\d+")


def parse_timestamp(value: Any) -> float | None:
    """Parse epoch seconds/milliseconds or ISO-8601 strings to epoch float seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v / 1000.0 if v > 1e12 else v
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        # Numeric string?
        try:
            v = float(s)
            return v / 1000.0 if v > 1e12 else v
        except ValueError:
            pass
        # ISO-8601 string (handle trailing Z and >6 fractional digits).
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        s = _ISO_FRAC_RE.sub(r"\1", s)
        try:
            dt = _dt.datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_dt.timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content") or item.get("output")
                if isinstance(txt, str):
                    parts.append(txt)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value["text"]
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _normalize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("function"), dict):
            fn = item["function"]
            out.append({
                "name": str(fn.get("name") or ""),
                "arguments": fn.get("arguments"),
            })
        else:
            name = item.get("name") or item.get("tool") or item.get("tool_name") or ""
            args = (
                item.get("arguments")
                if "arguments" in item
                else item.get("input")
                if "input" in item
                else item.get("args")
            )
            out.append({"name": str(name), "arguments": args})
    return out


_CLAUDE_SKIP_TYPES = frozenset({
    "custom-title",
    "session-owner",
    "queue-operation",
    "attachment",
    "data-flow-records",
    "atis-latch",
    "api-request-shape",
    "api-request-blob",
    "api-request",
    "last-prompt",
    "tools-used",
    "summary",
    "progress",
    "file-history-snapshot",
})


def _normalize_entry(obj: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one raw JSONL object from any supported harness into 0+ normalized turns."""
    etype = obj.get("type")

    # 1. Antigravity transcript.jsonl entries.
    if etype in {
        "SYSTEM_MESSAGE",
        "USER_INPUT",
        "PLANNER_RESPONSE",
        "TOOL_RESULT",
        "TOOL_RESPONSE",
        "GENERIC",
        "EPHEMERAL_MESSAGE",
    }:
        ts = parse_timestamp(obj.get("created_at") or obj.get("timestamp"))
        if etype == "USER_INPUT":
            return [{
                "role": "user",
                "text": _stringify(obj.get("content") or obj.get("text")),
                "tool_calls": [],
                "tool_output": None,
                "timestamp": ts,
            }]
        if etype == "SYSTEM_MESSAGE":
            return [{
                "role": "system",
                "text": _stringify(obj.get("content") or obj.get("text")),
                "tool_calls": [],
                "tool_output": None,
                "timestamp": ts,
            }]
        if etype == "PLANNER_RESPONSE":
            text = _stringify(obj.get("response") or obj.get("content") or obj.get("text"))
            if not text and obj.get("thinking"):
                text = _stringify(obj.get("thinking"))
            tcalls = _normalize_tool_calls(obj.get("tool_calls"))
            return [{
                "role": "assistant",
                "text": text,
                "tool_calls": tcalls,
                "tool_output": None,
                "timestamp": ts,
            }]
        if etype in ("TOOL_RESULT", "TOOL_RESPONSE", "GENERIC"):
            out_txt = _stringify(obj.get("output") or obj.get("content") or obj.get("result"))
            if not out_txt:
                return []
            return [{
                "role": "tool",
                "text": "",
                "tool_calls": [],
                "tool_output": out_txt,
                "timestamp": ts,
            }]
        return []

    # 2. Codex rollout JSONL entries.
    if etype == "response_item" and isinstance(obj.get("payload"), dict):
        p = obj["payload"]
        ptype = p.get("type")
        ts = parse_timestamp(obj.get("timestamp"))
        if ptype == "message":
            role = str(p.get("role") or "assistant")
            text = _stringify(p.get("content"))
            return [{
                "role": role,
                "text": text,
                "tool_calls": [],
                "tool_output": None,
                "timestamp": ts,
            }]
        if ptype in ("function_call", "custom_tool_call"):
            args = p.get("arguments") if "arguments" in p else p.get("input")
            return [{
                "role": "assistant",
                "text": "",
                "tool_calls": [{"name": str(p.get("name") or ""), "arguments": args}],
                "tool_output": None,
                "timestamp": ts,
            }]
        if ptype in ("function_call_output", "custom_tool_call_output"):
            return [{
                "role": "tool",
                "text": "",
                "tool_calls": [],
                "tool_output": _stringify(p.get("output")),
                "timestamp": ts,
            }]
        return []

    if etype in (
        "session_meta",
        "turn_context",
        "world_state",
        "token_usage_record",
        "event_msg",
        "session",
        "model_change",
        "thinking_level_change",
        "service_tier_change",
        "session_state",
        "compaction",
        "label",
        "child_usage_attributed",
    ):
        return []

    # 3. Claude Code & Prime Agent FileEntry::Message JSONL entries.
    if etype in _CLAUDE_SKIP_TYPES:
        return []
    if isinstance(obj.get("message"), dict):
        msg = obj["message"]
        role = str(msg.get("role") or etype or "assistant")
        ts = parse_timestamp(obj.get("timestamp") or obj.get("sentAtMs") or msg.get("timestamp"))
        content = msg.get("content")
        if role in ("toolResult", "tool"):
            return [{
                "role": "tool",
                "text": "",
                "tool_calls": [],
                "tool_output": _stringify(content if content is not None else msg.get("output")),
                "timestamp": ts,
            }]
        if isinstance(content, str):
            return [{
                "role": role,
                "text": content,
                "tool_calls": _normalize_tool_calls(msg.get("tool_calls")),
                "tool_output": None,
                "timestamp": ts,
            }]
        if isinstance(content, list):
            texts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_results: list[str] = []
            for blk in content:
                if isinstance(blk, str):
                    texts.append(blk)
                    continue
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype in ("text", "input_text", "output_text"):
                    if blk.get("text"):
                        texts.append(str(blk["text"]))
                elif btype == "thinking":
                    if blk.get("thinking"):
                        thinking_parts.append(str(blk["thinking"]))
                elif btype in ("tool_use", "toolCall"):
                    args = blk.get("arguments") if "arguments" in blk else blk.get("input")
                    tool_calls.append({
                        "name": str(blk.get("name") or ""),
                        "arguments": args,
                    })
                elif btype == "tool_result":
                    tool_results.append(_stringify(blk.get("content")))
            turns: list[dict[str, Any]] = []
            if texts or tool_calls or (thinking_parts and not tool_results):
                turns.append({
                    "role": role,
                    "text": "\n".join(texts) if texts else "\n".join(thinking_parts),
                    "tool_calls": tool_calls,
                    "tool_output": None,
                    "timestamp": ts,
                })
            for res in tool_results:
                turns.append({
                    "role": "tool",
                    "text": "",
                    "tool_calls": [],
                    "tool_output": res,
                    "timestamp": ts,
                })
            return turns
        return []

    # 4. Prime Agent / OpenAI chat-style JSONL entries.
    if "role" in obj:
        role = str(obj["role"])
        ts = parse_timestamp(obj.get("timestamp") or obj.get("created_at") or obj.get("ts"))
        if role == "tool":
            return [{
                "role": "tool",
                "text": "",
                "tool_calls": [],
                "tool_output": _stringify(obj.get("content") if "content" in obj else obj.get("output")),
                "timestamp": ts,
            }]
        text = _stringify(obj.get("content") if "content" in obj else obj.get("text"))
        tcalls = _normalize_tool_calls(obj.get("tool_calls"))
        return [{
            "role": role,
            "text": text,
            "tool_calls": tcalls,
            "tool_output": None,
            "timestamp": ts,
        }]

    return []


def _read_sqlite_trace(uri: str) -> list[dict[str, Any]]:
    # Format: sqlite://<path>#thread=<tid>
    rest = uri[len("sqlite://") :]
    if "#thread=" not in rest:
        return []
    db_path_str, thread_id = rest.split("#thread=", 1)
    db_path = Path(db_path_str)
    if not db_path.is_file():
        return []

    raw_turns: list[dict[str, Any]] = []
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "orchestration_v2_projection_messages" in tables:
                rows = con.execute(
                    "SELECT role, payload_json, search_text, created_at "
                    "FROM orchestration_v2_projection_messages "
                    "WHERE thread_id = ? ORDER BY created_at ASC",
                    (thread_id,),
                ).fetchall()
                for role, payload_json, search_text, created_at in rows:
                    text = search_text or ""
                    if not text and payload_json:
                        try:
                            p = json.loads(payload_json)
                            text = _stringify(p.get("text") or p.get("content") or p)
                        except json.JSONDecodeError:
                            text = str(payload_json)
                    raw_turns.append({
                        "role": str(role or "assistant"),
                        "text": text,
                        "tool_calls": [],
                        "tool_output": None,
                        "timestamp": parse_timestamp(created_at),
                    })
            elif "projection_thread_messages" in tables:
                rows = con.execute(
                    "SELECT role, text, created_at FROM projection_thread_messages "
                    "WHERE thread_id = ? ORDER BY created_at ASC",
                    (thread_id,),
                ).fetchall()
                for role, text, created_at in rows:
                    raw_turns.append({
                        "role": str(role or "assistant"),
                        "text": str(text or ""),
                        "tool_calls": [],
                        "tool_output": None,
                        "timestamp": parse_timestamp(created_at),
                    })
        finally:
            con.close()
    except sqlite3.Error:
        return []
    return raw_turns


def _read_jsonl_trace(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    turns: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    turns.extend(_normalize_entry(obj))
    except OSError:
        return []
    return turns


def resolve_transcript(
    agent: Mapping[str, Any] | None,
    *,
    home: Path | None = None,
) -> str | None:
    """Resolve an agent's transcript URI/path, recovering archived/relocated files by session_id."""
    if not agent:
        return None
    transcript = agent.get("transcript")
    if isinstance(transcript, str) and transcript:
        if transcript.startswith("sqlite://"):
            return transcript
        p = Path(transcript).expanduser()
        if p.is_file():
            return str(p)

    # Stored path was moved/archived (e.g. Codex archived_sessions/) — relocate by harness + session_id.
    harness = str(agent.get("harness") or "")
    sid = str(agent.get("session_id") or "")
    h = (Path.home() if home is None else home).expanduser()
    if not sid:
        return None

    if harness == "codex":
        codex_home = Path(os.environ.get("CODEX_HOME") or (h / ".codex")).expanduser()
        # Try exact filename first inside archived_sessions (fast O(1) lookup).
        if isinstance(transcript, str) and transcript:
            arch_exact = codex_home / "archived_sessions" / Path(transcript).name
            if arch_exact.is_file():
                return str(arch_exact)
        _, found = _find_codex_rollout(codex_home, sid, Path.cwd())
        if found:
            return found

    if harness == "claude-code":
        claude_home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or (h / ".claude")).expanduser()
        found = _find_claude_transcript(claude_home, sid, None)
        if found:
            return found

    if harness == "antigravity":
        app_data = Path(os.environ.get("ANTIGRAVITY_APP_DATA_DIR") or (h / ".gemini" / "antigravity")).expanduser()
        logs_dir = app_data / "brain" / sid / ".system_generated" / "logs"
        for name in ("transcript.jsonl", "transcript_full.jsonl"):
            cand = logs_dir / name
            if cand.is_file():
                return str(cand)

    if harness == "prime-agent":
        pdir = h / ".prime" / "agent" / "sessions"
        if pdir.is_dir():
            for m in sorted(pdir.rglob(f"*{sid}*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
                if m.is_file():
                    return str(m)

    # Fallback to T3 Code SQLite transcript if a T3 thread ID was captured alongside the harness.
    t3_tid = agent.get("t3_thread_id")
    if isinstance(t3_tid, str) and t3_tid:
        t3_home = Path(os.environ.get("T3CODE_HOME") or (h / ".t3")).expanduser()
        db_path = t3_home / "userdata" / "statev2.sqlite"
        if db_path.is_file():
            return f"sqlite://{db_path}#thread={t3_tid}"

    return None


def read_trace(
    agent: Mapping[str, Any] | None,
    *,
    cutoff: float | None = None,
    grep: str | None = None,
    limit: int | None = None,
    home: Path | None = None,
) -> list[dict[str, Any]]:
    """Read and normalize transcript turns for an agent record.

    Applies timestamp `cutoff` (keeps turns with timestamp <= cutoff when present),
    optional regex `grep` across text/tool_calls/tool_output, and `limit` (last N turns).
    """
    if not agent:
        return []
    transcript = resolve_transcript(agent, home=home)
    if not transcript:
        return []

    if transcript.startswith("sqlite://"):
        raw_turns = _read_sqlite_trace(transcript)
    else:
        raw_turns = _read_jsonl_trace(Path(transcript).expanduser())

    # Apply cutoff timestamp filter before indexing so indices match the causal prefix.
    filtered: list[dict[str, Any]] = []
    for turn in raw_turns:
        ts = turn.get("timestamp")
        if cutoff is not None and ts is not None and ts > cutoff:
            continue
        filtered.append(turn)

    indexed: list[dict[str, Any]] = []
    for i, turn in enumerate(filtered):
        indexed.append({
            "index": i,
            "role": turn.get("role", "assistant"),
            "text": turn.get("text", ""),
            "tool_calls": turn.get("tool_calls") or [],
            "tool_output": turn.get("tool_output"),
            "timestamp": turn.get("timestamp"),
        })

    if grep:
        rx = re.compile(grep, re.IGNORECASE)
        matched: list[dict[str, Any]] = []
        for entry in indexed:
            haystack_parts = [entry["text"]]
            if entry["tool_calls"]:
                haystack_parts.append(json.dumps(entry["tool_calls"], ensure_ascii=False))
            if entry["tool_output"]:
                haystack_parts.append(entry["tool_output"])
            if rx.search("\n".join(haystack_parts)):
                matched.append(entry)
        indexed = matched

    if limit is not None and limit > 0:
        indexed = indexed[-limit:]
    elif limit == 0:
        indexed = []

    return indexed
