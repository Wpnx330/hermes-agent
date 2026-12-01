"""Raw failed tool-call evidence (agent/turn_tool_validation.py): every invalid-name
rejection appends one JSONL record to ``<hermes_home>/logs/tool_call_failures.jsonl``
— stage ``mixed_reject`` / ``invalid_retry`` / ``recovered`` — and the pure-invalid
3-strike path RECOVERS (error tool results + counter reset, verdict "continue") instead
of exiting as a partial turn. Evidence writes are best effort: a broken sink never
breaks validation.

Regression for the 2026-12 invalid-tool-call diagnostics task: the strike-3 partial
exit surfaced as "Model generated invalid tool call:" with an empty name and left no
trace of what the model actually emitted.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

# Module-level full-chain import (run_agent pulls agent.conversation_loop, whose
# first import runs the PM bootstrap): must happen at collection time, before the
# per-test home-I/O guard arms — validate_tool_calls lazily imports
# agent.conversation_loop mid-test.
import agent.conversation_loop  # collection-time import; see docstring above
from agent.turn_tool_validation import (
    _EVIDENCE_FILENAME,
    _MAX_FIELD_CHARS,
    _capture_evidence,
    _evidence_record,
    _tool_call_entry,
    _truncate_field,
    validate_tool_calls,
)
from hermes_constants import get_hermes_home


def _evidence_path():
    return Path(get_hermes_home()) / "logs" / _EVIDENCE_FILENAME


def _evidence_records():
    path = _evidence_path()
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tool_call(name, arguments="{\"", call_id=None, index=0):
    """A tool call shaped like the transport's ``ToolCall`` (SimpleNamespace attrs)."""
    return SimpleNamespace(
        function=SimpleNamespace(name=name, arguments=arguments),
        id=call_id if call_id is not None else f"call_{index}",
    )


def _agent(**overrides):
    agent = SimpleNamespace(
        valid_tool_names={"todo"},
        _invalid_tool_retries=0,
        _invalid_json_retries=0,
        _uniquify_tool_call_ids=lambda tool_calls, taken=None: None,
        _repair_tool_call=lambda name: None,
        _vprint=lambda *a, **k: None,
        _buffer_vprint=lambda *a, **k: None,
        _build_assistant_message=lambda msg, finish_reason: {
            "role": "assistant",
            "content": getattr(msg, "content", None),
            "finish_reason": finish_reason,
            "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments,
                            "id": tc.id} for tc in msg.tool_calls],
        },
        _persist_session=lambda messages, history: None,
        _cleanup_task_resources=lambda task_id: None,
        log_prefix="",
        session_id="sess-evidence",
        model="glm-5.3-flash",
        provider="dgx",
    )
    for key, value in overrides.items():
        setattr(agent, key, value)
    return agent


def _validate(agent, tool_calls, *, content="", finish_reason="tool_calls", messages=None):
    assistant_message = SimpleNamespace(content=content, tool_calls=list(tool_calls))
    return validate_tool_calls(
        agent, assistant_message, finish_reason,
        messages=messages if messages is not None else [{"role": "user", "content": "go"}],
        conversation_history=[], api_call_count=1, effective_task_id=None,
    )


# ── change (c): strike 3 recovers like strikes 1-2 ──────────────────────────────


def test_strike3_recovers_with_error_results_and_counter_reset():
    """The third consecutive pure-invalid batch must behave like strikes 1-2 — append
    the assistant message plus one error tool result per call, verdict 'continue',
    counter back to 0 — never the old terminal partial exit."""
    agent = _agent()
    messages = [{"role": "user", "content": "go"}]
    for _ in range(3):
        verdict = _validate(agent, [_tool_call("frobnicate_xyz", "{}")], messages=messages)

    assert verdict.action == "continue"
    assert verdict.result is None  # no terminal partial result was built
    assert agent._invalid_tool_retries == 0
    # Three retry rounds accumulated: user + 3x (assistant tool_calls + error result).
    roles = [m["role"] for m in messages]
    assert roles == ["user"] + ["assistant", "tool"] * 3


def test_strike3_recovered_then_fourth_strike_starts_fresh_ladder():
    """With recovery, the ladder RESTARTS: strikes 1..3 then a 4th bad batch begins a
    new 1..3 cycle (counter 1, 'invalid_retry' stage) — the turn never dies."""
    agent = _agent()
    for _ in range(6):
        verdict = _validate(agent, [_tool_call("frobnicate_xyz", "{}")])
        assert verdict.action == "continue"
    records = _evidence_records()
    stages = [r["stage"] for r in records]
    attempts = [r["attempt"] for r in records]
    assert stages == ["invalid_retry", "invalid_retry", "recovered",
                      "invalid_retry", "invalid_retry", "recovered"]
    assert attempts == [1, 2, 3, 1, 2, 3]
    assert agent._invalid_tool_retries == 0


def test_strike3_messages_close_tool_tail_with_error_results():
    """Strike 3's recovery appends the assistant tool_calls row + one error result per
    call: the transcript never ends in a dangling tool tail and each call keeps a
    matching result (provider invariant, #48879 class)."""
    agent = _agent()
    messages = [{"role": "user", "content": "go"}]
    for _ in range(3):
        verdict = _validate(agent, [_tool_call("frobnicate_xyz", "{}", index=0)],
                            messages=messages)

    assert verdict.action == "continue"
    roles = [m["role"] for m in messages]
    assert roles == ["user"] + ["assistant", "tool"] * 3
    last_assistant, last_tool = messages[-2], messages[-1]
    assert [tc["name"] for tc in last_assistant["tool_calls"]] == ["frobnicate_xyz"]
    assert last_tool["tool_call_id"] == "call_0"
    assert "does not exist" in last_tool["content"].lower()


def test_mixed_batch_semantics_unchanged():
    """A mixed valid/invalid batch still validates 'ok' with the mixed flag set: the
    tool round then error-results only the invalid call and dispatches the valid one
    (agent/turn_tool_round.py), with the strike counter reset."""
    agent = _agent()
    verdict = _validate(agent, [_tool_call("todo", "{}", index=0),
                                _tool_call("", "{}", index=1)])

    assert verdict.action == "ok"
    assert verdict.mixed_invalid_batch is True
    assert agent._invalid_tool_retries == 0


def test_mixed_batch_then_pure_invalid_strike2_not_strike1():
    """A mixed batch resets the counter WITHOUT advancing it, so the next pure-invalid
    batch is strike 1 again (attempts never double-count across batch kinds)."""
    agent = _agent()
    _validate(agent, [_tool_call("todo", "{}", index=0), _tool_call("nope", "{}", index=1)])
    _validate(agent, [_tool_call("frobnicate_xyz", "{}")])

    records = _evidence_records()
    assert [(r["stage"], r["attempt"]) for r in records] == [("mixed_reject", 0), ("invalid_retry", 1)]


# ── change (a): evidence records ────────────────────────────────────────────────


def test_evidence_record_fields_and_verbatim_arguments():
    """One record per rejection with the verbatim (broken) arguments, empty name kept
    as-is, and the finish_reason passed through from the API response."""
    agent = _agent()
    broken_args = "{\"path\": \"/tmp/x\", \"flag\": tru"  # what the model actually sent
    _validate(agent, [_tool_call("", broken_args, call_id="call_zz", index=0)],
              content="Running the thing now", finish_reason="tool_calls")

    records = _evidence_records()
    assert len(records) == 1
    record = records[0]
    assert set(record) == {
        "ts_utc", "session_id", "stage", "attempt", "model", "provider",
        "finish_reason", "tool_calls", "content_raw", "raw_output",
    }
    assert record["ts_utc"].endswith("Z") and "T" in record["ts_utc"]
    assert record["session_id"] == "sess-evidence"
    assert record["stage"] == "invalid_retry"
    assert record["attempt"] == 1
    assert record["model"] == "glm-5.3-flash"
    assert record["provider"] == "dgx"
    assert record["finish_reason"] == "tool_calls"
    assert record["tool_calls"] == [{
        "name": "", "arguments": broken_args, "call_id": "call_zz",
    }]
    assert record["content_raw"] == "Running the thing now"
    assert record["raw_output"] is None


def test_evidence_missing_agent_attributes_are_null():
    """Duck-typed agents (quality metrics tests, minimal stubs) lack session/model
    fields; the record still writes with nulls instead of raising."""
    record = _evidence_record(
        SimpleNamespace(), stage="invalid_retry", attempt=1, finish_reason="tool_calls",
        tool_calls=[], assistant_message=SimpleNamespace(content=None),
    )
    assert record["session_id"] is None
    assert record["model"] is None
    assert record["provider"] is None
    assert record["content_raw"] is None  # empty/absent content records as null


def test_evidence_content_absent_vs_present():
    """content present → str tail; content empty/absent → null."""
    record = _evidence_record(
        SimpleNamespace(), stage="mixed_reject", attempt=0, finish_reason="stop",
        tool_calls=[], assistant_message=SimpleNamespace(content="hello world"),
    )
    assert record["content_raw"] == "hello world"
    record = _evidence_record(
        SimpleNamespace(), stage="mixed_reject", attempt=0, finish_reason="stop",
        tool_calls=[], assistant_message=SimpleNamespace(),
    )
    assert record["content_raw"] is None


def test_each_invalid_call_recorded_not_just_the_first():
    """Every invalid call in a rejected batch lands in the one record, verbatim."""
    agent = _agent()
    _validate(agent, [_tool_call("frobnicate_xyz", "{\"a\": 1}", index=0),
                      _tool_call("", "", index=1)])

    records = _evidence_records()
    assert len(records) == 1
    names = [tc["name"] for tc in records[0]["tool_calls"]]
    assert names == ["frobnicate_xyz", ""]  # the empty name is preserved, not coalesced away
    assert [tc["call_id"] for tc in records[0]["tool_calls"]] == ["call_0", "call_1"]


def test_evidence_capture_failure_does_not_raise():
    """A broken evidence sink must never break validation: the verdict is unchanged."""
    agent = _agent()
    verdict = _validate(agent, [_tool_call("frobnicate_xyz", "{}")])

    # Point the record builder at an agent whose attribute access explodes mid-record.
    def explode(*args, **kwargs):
        raise RuntimeError("disk on fire")

    try:
        _capture_evidence(explode, stage="invalid_retry", attempt=1,
                          finish_reason="tool_calls", tool_calls=[],
                          assistant_message=SimpleNamespace(content="x"))
        _capture_evidence(agent, stage="invalid_retry", attempt=1,
                          finish_reason="tool_calls", tool_calls=(),
                          assistant_message=SimpleNamespace(content="y"))
    except Exception as exc:  # pragma: no cover - the assertion below is the contract
        pytest.fail(f"evidence capture raised: {exc}")

    assert verdict.action == "continue"


def test_evidence_write_failure_returns_none(tmp_path, monkeypatch):
    """An unwritable evidence path degrades to None (logged), never an exception."""
    from agent import turn_tool_validation as ttv

    def unwritable_dir(*args, **kwargs):
        raise PermissionError("no mkdir for you")

    monkeypatch.setattr(ttv, "make_user_dir", unwritable_dir)
    assert ttv._append_evidence({"stage": "invalid_retry"}) is None
    assert not (tmp_path / "logs").exists() or not _evidence_path().exists()


# ── truncation ──────────────────────────────────────────────────────────────────


def test_oversized_argument_head_tail_truncated_with_marker():
    """An argument string past 16384 chars is head+tail truncated and flagged."""
    big = "A" * (_MAX_FIELD_CHARS + 5000)
    entry = _tool_call_entry(_tool_call("todo", big, index=0))

    assert entry["truncated"] is True
    truncated = entry["arguments"]
    assert truncated.startswith("A" * (_MAX_FIELD_CHARS // 2))
    assert truncated.endswith("A" * (_MAX_FIELD_CHARS // 2))
    assert "...[truncated]..." in truncated
    assert len(truncated) < len(big)


def test_small_arguments_pass_through_verbatim():
    args = "{\"path\": \"/tmp/x\"}"
    entry = _tool_call_entry(_tool_call("todo", args, index=0))
    assert entry["arguments"] == args
    assert "truncated" not in entry


def test_truncate_field_non_string_passthrough():
    assert _truncate_field({"a": 1}) == {"a": 1}
    assert _truncate_field(None) is None
    assert _truncate_field("x" * 10) == "x" * 10


def test_content_raw_tail_only_past_cap():
    content = "head-" + "x" * 20000 + "-tail"
    record = _evidence_record(
        SimpleNamespace(), stage="invalid_retry", attempt=1, finish_reason="stop",
        tool_calls=[], assistant_message=SimpleNamespace(content=content),
    )
    assert record["content_raw"] == content[-16384:]
    assert not record["content_raw"].startswith("head-")


# ── rotation + permissions ──────────────────────────────────────────────────────


@pytest.mark.platforms("posix")
def test_evidence_dir_and_file_permissions():
    """Logs dir 0700, evidence file 0600: arguments may embed secrets."""
    agent = _agent()
    _validate(agent, [_tool_call("frobnicate_xyz", "{}")])

    logs_dir = _evidence_path().parent
    assert (logs_dir.stat().st_mode & 0o777) == 0o700
    assert (_evidence_path().stat().st_mode & 0o777) == 0o600


def test_rotation_moves_oversized_file_to_dot_1(monkeypatch):
    """Past the 64 MiB cap the jsonl renames to tool_call_failures.jsonl.1 (any older
    .1 is overwritten) and the fresh file receives the new record."""
    from agent import turn_tool_validation as ttv

    logs_dir = _evidence_path().parent
    logs_dir.mkdir(parents=True, exist_ok=True)
    old_dot_1 = logs_dir / (_EVIDENCE_FILENAME + ".1")
    old_dot_1.write_text("previous generation\n", encoding="utf-8")
    oversized = logs_dir / _EVIDENCE_FILENAME
    oversized.write_bytes(b"x" * 100)  # tiny file; the CAP is what we mock

    monkeypatch.setattr(ttv, "_ROTATE_BYTES", 10)
    ttv._append_evidence({"stage": "invalid_retry", "attempt": 1})

    rotated = logs_dir / (_EVIDENCE_FILENAME + ".1")
    assert rotated.read_text(encoding="utf-8").startswith("xxxx")  # the oversized file moved here
    fresh = [json.loads(line) for line in _evidence_path().read_text(encoding="utf-8").splitlines()]
    assert fresh == [{"stage": "invalid_retry", "attempt": 1}]


def test_evidence_lines_are_well_formed_jsonl():
    """Every appended line parses standalone (one JSON object per line)."""
    agent = _agent()
    for i in range(3):
        _validate(agent, [_tool_call("frobnicate_xyz", "{}", index=i)])

    path = _evidence_path()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    for line in lines:
        parsed = json.loads(line)
        assert parsed["stage"] in ("invalid_retry", "recovered")
