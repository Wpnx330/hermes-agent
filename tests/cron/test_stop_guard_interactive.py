"""Interactive premature-stop guard (agent/interactive_stop_guard.py): one continuation
nudge when an INTERACTIVE turn ends finish_reason=stop with zero tool calls and content
ending on a colon — the cron guard's mechanism gated by ``stops.interactive_guard``
(OFF by default), once per turn, with JSONL evidence next to the cron guard's captures.

The gate rides the text-final stop-gate ladder (``agent/turn_stop_gates.py::
apply_stop_gates``); these tests drive a full ``finish_text_response`` pass with a
stub agent, patching the sibling gates so only the interactive gate can fire.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

# Imported at collection time: finish_text_response lazily imports
# agent.conversation_loop, whose first import runs the PM bootstrap (reads the real
# home's manifest) — that must not happen under the per-test home I/O guard.
import agent.conversation_loop
from agent import interactive_stop_guard, turn_stop_gates
from agent.interactive_stop_guard import (
    CONTINUE_NUDGE,
    append_evidence,
    colon_stop_needs_continuation,
    interactive_colon_stop_gate,
    mark_nudge_appended,
    max_attempts,
    resolve_pending,
)
from agent.turn_final_response import finish_text_response
from hermes_constants import get_hermes_home


def _evidence_dir():
    return Path(get_hermes_home()) / "logs" / "stop_guard"


def _evidence_records():
    path = _evidence_dir() / "interactive.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _agent(**overrides):
    agent = SimpleNamespace(
        platform="discord",
        session_id="sess-interactive",
        model="glm-5.3-flash",
        provider="dgx",
        quiet_mode=True,
        _current_turn_id="turn-1",
        _stops_interactive_guard=True,
        _stops_continue_attempts=1,
        _stall_guards=False,
        _intent_ack_continuation=False,
        _silence_marker_needs_reply=False,
        _interactive_stop_nudges=0,
        _interactive_guard_pending=None,
        _strip_think_blocks=lambda text: text,
        _has_content_after_think_block=lambda text: bool(text and text.strip()),
        _build_assistant_message=lambda msg, finish_reason: {
            "role": "assistant", "content": msg.content, "finish_reason": finish_reason,
            "tool_calls": getattr(msg, "tool_calls", None),
        },
        _emit_interim_assistant_message=lambda msg: None,
        _interim_content_was_streamed=lambda text: False,
        _emit_pending_fallback_notice=lambda: None,
        _clear_status_buffer=lambda: None,
        _flush_messages_to_session_db=lambda messages, history: None,
        valid_tool_names=[],
    )
    for key, value in overrides.items():
        setattr(agent, key, value)
    return agent


def _assistant_message(content):
    return SimpleNamespace(content=content, tool_calls=None, reasoning_details=None)


def _finish(agent, content, messages, *, finish_reason="stop"):
    """One pass through the text-final phase (stop gates INCLUDED); returns the verdict."""
    return finish_text_response(
        agent,
        assistant_message=_assistant_message(content),
        response=SimpleNamespace(id="resp-1"),
        finish_reason=finish_reason,
        messages=messages,
        api_messages=[],
        conversation_history=[],
        api_call_count=1,
        user_message="do the thing",
        active_system_prompt=None,
        final_response=None,
        _turn_exit_reason="unknown",
        _preflight_compression_blocked=None,
        codex_ack_continuations=0,
        truncated_response_parts=[],
        length_continue_retries=0,
        _pending_verification_response=None,
        _pending_verification_response_previewed=False,
        effective_task_id=None,
    )


@pytest.fixture()
def solo_gate(monkeypatch):
    """Neutralize every competing final-path gate so only the interactive gate can fire."""
    from agent import turn_final_response as tfr

    monkeypatch.setattr(turn_stop_gates, "_late_lsp_verdicts", lambda _agent: None)
    monkeypatch.setattr(turn_stop_gates, "_verify_on_stop_nudge", lambda _agent: None)
    monkeypatch.setattr(turn_stop_gates, "_pre_verify_nudge", lambda *a, **k: None)
    monkeypatch.setattr(turn_stop_gates, "_kanban_stop_nudge", lambda *a, **k: None)
    monkeypatch.setattr(tfr, "publish_held_final_row", lambda *a, **k: None)

    import agent.turn_finalizer as finalizer

    monkeypatch.setattr(
        finalizer, "apply_llm_output_transform",
        lambda _agent, text, **_kw: (text, False, ""))


# ------------------------------------------------------------- detection (pure)

def test_detection_fires_on_colon_stop_without_tool_calls():
    assert colon_stop_needs_continuation("stop", None, "Here is the plan:") is True
    assert colon_stop_needs_continuation("stop", [], "Step 2 — the check:  ") is True


@pytest.mark.parametrize("finish_reason", ["tool_calls", "length", "content_filter"])
def test_detection_inert_for_non_stop_finish_reasons(finish_reason):
    assert colon_stop_needs_continuation(finish_reason, None, "Here is the plan:") is False


def test_detection_inert_for_tool_calls_and_empty_and_non_colon():
    assert colon_stop_needs_continuation("stop", [{"name": "t"}], "Here is the plan:") is False
    assert colon_stop_needs_continuation("stop", None, "") is False
    assert colon_stop_needs_continuation("stop", None, "   \n  ") is False
    assert colon_stop_needs_continuation("stop", None, "Done.") is False
    assert colon_stop_needs_continuation("stop", None, None) is False


def test_detection_degrades_to_false_on_hostile_content():
    class Hostile:
        def __str__(self):
            raise RuntimeError("hostile content")

    assert colon_stop_needs_continuation("stop", None, Hostile()) is False


def test_max_attempts_hardened():
    assert max_attempts(SimpleNamespace(_stops_continue_attempts=3)) == 3
    assert max_attempts(SimpleNamespace(_stops_continue_attempts=0)) == 1
    assert max_attempts(SimpleNamespace(_stops_continue_attempts=-2)) == 1
    assert max_attempts(SimpleNamespace(_stops_continue_attempts="many")) == 1
    assert max_attempts(SimpleNamespace()) == 1


# --------------------------------------------------------- fire / pass-through

def test_interactive_colon_stop_fires_exactly_one_nudge(solo_gate):
    agent = _agent()
    messages = [{"role": "user", "content": "do the thing"}]

    verdict = _finish(agent, "Here is the plan:", messages)

    assert verdict.action == "continue"
    assert verdict.final_response is None
    assert agent._interactive_stop_nudges == 1
    assert agent._interactive_guard_pending["nudge_index"] == len(messages)
    assert agent._interactive_guard_pending["attempt"] == 1
    # Interim assistant row + EXACTLY ONE user nudge row appended.
    assert sum(1 for m in messages if m.get("content") == CONTINUE_NUDGE) == 1
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
    assert messages[2]["content"] == CONTINUE_NUDGE
    assert messages[2]["_interactive_stop_synthetic"] is True


def test_second_colon_stop_in_same_turn_passes_through(solo_gate):
    agent = _agent()
    messages = [{"role": "user", "content": "do the thing"}]
    _finish(agent, "Here is the plan:", messages)

    second = _finish(agent, "Now the details:", messages)

    # Cap (default 1) spent: the second colon-stop is delivered untouched, never nudged.
    assert second.action == "break"
    assert second.final_response == "Now the details:"
    assert agent._interactive_stop_nudges == 1
    assert agent._interactive_guard_pending is None
    assert sum(1 for m in messages if m.get("content") == CONTINUE_NUDGE) == 1


def test_continue_attempts_cap_two_nudges_twice_then_stops(solo_gate):
    agent = _agent(_stops_continue_attempts=2)
    messages = [{"role": "user", "content": "do the thing"}]

    _finish(agent, "Part one:", messages)
    _finish(agent, "Part two:", messages)
    assert agent._interactive_stop_nudges == 2
    assert sum(1 for m in messages if m.get("content") == CONTINUE_NUDGE) == 2

    third = _finish(agent, "Part three:", messages)
    assert third.action == "break"
    assert sum(1 for m in messages if m.get("content") == CONTINUE_NUDGE) == 2


def test_disabled_config_zero_behavior_change(solo_gate, monkeypatch):
    agent = _agent(_stops_interactive_guard=False)

    def explode(*_a, **_k):
        raise AssertionError("the disabled guard must not detect or record anything")

    monkeypatch.setattr(interactive_stop_guard, "append_evidence", explode)
    monkeypatch.setattr(interactive_stop_guard, "colon_stop_needs_continuation", explode)

    messages = [{"role": "user", "content": "do the thing"}]
    verdict = _finish(agent, "Here is the plan:", messages)

    # Byte-identical stream: the colon-stop answer is delivered as-is — same rows the
    # pre-guard code appended (append_message's timestamp metadata aside), no nudge row,
    # no per-turn state, no evidence side effects.
    assert verdict.action == "break"
    assert verdict.final_response == "Here is the plan:"
    assert agent._interactive_stop_nudges == 0
    assert agent._interactive_guard_pending is None
    assert [(m["role"], m.get("content")) for m in messages] == [
        ("user", "do the thing"),
        ("assistant", "Here is the plan:"),
    ]


def test_cron_lane_turns_unaffected_even_when_enabled(solo_gate):
    agent = _agent(platform="cron")
    messages = [{"role": "user", "content": "run the job"}]

    verdict = _finish(agent, "Here is the plan:", messages)

    # Cron lanes stay on the cron guard: no interactive nudge, no evidence.
    assert verdict.action == "break"
    assert verdict.final_response == "Here is the plan:"
    assert agent._interactive_stop_nudges == 0
    assert _evidence_records() == []


# ------------------------------------------------------------------- evidence

def test_evidence_fired_and_resolved_records_written(solo_gate):
    agent = _agent()
    messages = [{"role": "user", "content": "do the thing"}]
    _finish(agent, "Here is the plan:", messages)

    records = _evidence_records()
    assert len(records) == 1
    fired = records[0]
    for key in ("timestamp", "stage", "session_id", "turn_id", "message_uid",
                "finish_reason", "stop_reason", "response_tail", "outcome"):
        assert key in fired, key
    assert fired["stage"] == "fired"
    assert fired["session_id"] == "sess-interactive"
    assert fired["turn_id"] == "turn-1"
    assert fired["message_uid"]
    assert fired["finish_reason"] == "stop"
    assert fired["response_tail"] == "Here is the plan:"
    assert fired["outcome"] is None
    assert fired["timestamp"].endswith("Z")

    # The continuation resolves as text (pass-through): a resolved record is appended.
    _finish(agent, "Now the details:", messages)
    records = _evidence_records()
    assert len(records) == 2
    resolved = records[1]
    assert resolved["stage"] == "resolved"
    assert resolved["outcome"] == "text"
    assert resolved["turn_id"] == "turn-1"


def test_resolved_outcome_tool_call_when_tool_rows_follow_the_nudge():
    agent = _agent()
    agent._interactive_guard_pending = {"turn_id": "turn-1", "attempt": 1, "nudge_index": 3}
    messages = [
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "Here is the plan:"},
        {"role": "user", "content": CONTINUE_NUDGE},
        {"role": "assistant", "tool_calls": [{"name": "t"}]},
        {"role": "tool", "content": "result"},
    ]

    resolve_pending(agent, messages, finish_reason="stop", content="All done.")

    records = _evidence_records()
    assert len(records) == 1
    assert records[0]["stage"] == "resolved"
    assert records[0]["outcome"] == "tool_call"
    assert agent._interactive_guard_pending is None


def test_resolution_skipped_until_the_nudge_index_is_marked():
    agent = _agent()
    agent._interactive_guard_pending = {"turn_id": "turn-1", "attempt": 1, "nudge_index": None}

    resolve_pending(agent, [{"role": "user", "content": "x"}], finish_reason="stop", content="y")

    # Unscopable continuation: the fired record stays unresolved rather than mis-scoped.
    assert _evidence_records() == []
    assert agent._interactive_guard_pending["nudge_index"] is None


def test_mark_nudge_appended_only_sets_an_unmarked_index():
    agent = _agent()
    agent._interactive_guard_pending = {"turn_id": "t", "attempt": 1, "nudge_index": None}

    mark_nudge_appended(agent, 7)
    assert agent._interactive_guard_pending["nudge_index"] == 7

    mark_nudge_appended(agent, 99)  # already marked: never overwritten
    assert agent._interactive_guard_pending["nudge_index"] == 7


def test_gate_noop_without_pending_or_fire(solo_gate):
    agent = _agent()
    final_msg = {"role": "assistant", "content": "Done.", "finish_reason": "stop", "tool_calls": None}

    assert interactive_colon_stop_gate(agent, final_msg, "Done.") is None
    assert agent._interactive_stop_nudges == 0
    assert agent._interactive_guard_pending is None


def test_evidence_failure_never_breaks_the_turn(monkeypatch, solo_gate):
    def broken_write(_record):
        raise OSError("disk full")

    monkeypatch.setattr(interactive_stop_guard, "append_evidence", broken_write)
    agent = _agent()
    messages = [{"role": "user", "content": "do the thing"}]

    verdict = _finish(agent, "Here is the plan:", messages)

    assert verdict.action == "continue"
    assert sum(1 for m in messages if m.get("content") == CONTINUE_NUDGE) == 1


def test_evidence_response_tail_capped_at_300_chars(solo_gate):
    agent = _agent()
    long_colon_stop = "x" * 500 + ":"
    messages = [{"role": "user", "content": "do the thing"}]

    _finish(agent, long_colon_stop, messages)

    records = _evidence_records()
    assert len(records) == 1
    assert records[0]["response_tail"] == long_colon_stop[-300:]
    assert len(records[0]["response_tail"]) == 300


def test_append_evidence_well_formed_jsonl_lines():
    record = {"stage": "fired", "session_id": "s", "nested": {"a": 1}}

    appended = append_evidence(record)

    assert appended is not None
    lines = _evidence_records()
    assert len(lines) == 1
    assert lines[0]["nested"] == {"a": 1}
    assert lines[0]["session_id"] == "s"
