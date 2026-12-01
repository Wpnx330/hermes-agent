"""Raw tool-call stream tap (agent/tool_call_stream_tap.py): with env
``HERMES_TOOL_CALL_TAP`` truthy, every tool-call-bearing delta in the relay feed
path (agent/chat_completion_helpers_relay.py) appends one capped-field JSONL record
to ``<hermes_home>/logs/tool_call_stream_tap.jsonl`` — verbatim index/id/name/args
as each frame arrived, BEFORE ``_ToolCallAccumulator`` merged them.

TASK-TAP-1201: in every captured parallel tool-call failure (stage ``mixed_reject``)
the FIRST call reaches validation with an empty name and id but intact arguments,
while raw wire replays always carried clean names — this tap records the frame-level
truth at the assembly seam to prove where the loss happens. Default OFF: with the
gate unset there is zero I/O and the assembled tool_calls are byte-identical.
Hermetic: the autouse conftest home-isolation fixture redirects HERMES_HOME.
"""

import copy
import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from agent.chat_completion_helpers_relay import RelayChatAccumulator
from agent.tool_call_stream_tap import _TAP_FILENAME, tap_tool_call_delta
from hermes_constants import get_hermes_home


def _tap_path():
    return Path(get_hermes_home()) / "logs" / _TAP_FILENAME


def _tap_records():
    path = _tap_path()
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _chunk(delta, finish_reason=None):
    """One chat-completions stream chunk shaped like Relay's post-intercept dicts."""
    return {"model": "glm-5.3-flash-nvfp4",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


def _batch_frames():
    """A 3-call parallel batch shaped like the captured vLLM streams: id+name on each
    call's first delta, bare argument fragments on the follow-ups, then a terminating
    finish_reason frame. Five tool-call-bearing deltas in total."""
    return [
        _chunk({"role": "assistant", "content": None}),
        _chunk({"tool_calls": [{"index": 0, "id": "call_0",
                                "function": {"name": "read_file", "arguments": "{\"pa"}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"/tmp/a\"}"}}]}),
        _chunk({"tool_calls": [{"index": 1, "id": "call_1",
                                "function": {"name": "write_file", "arguments": "{\"pa"}}]}),
        _chunk({"tool_calls": [{"index": 1, "function": {"arguments": "th\": \"/tmp/b\"}"}}]}),
        _chunk({"tool_calls": [{"index": 2, "id": "call_2",
                                "function": {"name": "list_dir", "arguments": "{\"path\": \"/\"}"}}]}),
        _chunk({}, finish_reason="tool_calls"),
    ]


def _drive(frames):
    """Feed *frames* through the relay accumulator and return the materialized tool_calls."""
    acc = RelayChatAccumulator()
    for frame in frames:
        acc.observe(frame)
    return acc.finalize()["choices"][0]["message"]["tool_calls"]


# ── gate off: zero I/O, zero behavior change ────────────────────────────────────


def test_gate_off_no_file_and_assembled_batch_identical(monkeypatch):
    """Gate unset: no tap file is created, and the relay feed path materializes the
    SAME tool_calls with the tap on and off for the same frame sequence."""
    monkeypatch.delenv("HERMES_TOOL_CALL_TAP", raising=False)
    frames = _batch_frames()

    off_tool_calls = _drive(frames)
    assert not _tap_path().exists()  # zero I/O with the gate off
    assert [tc["function"]["name"] for tc in off_tool_calls] == ["read_file", "write_file", "list_dir"]

    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")
    on_tool_calls = _drive(copy.deepcopy(frames))
    assert on_tool_calls == off_tool_calls
    assert len(_tap_records()) == 5  # and with the gate on, the same path tapped every delta


# ── gate on: one verbatim record per tool-call-bearing delta ────────────────────


def test_gate_on_one_record_per_delta_with_verbatim_fields(monkeypatch):
    """One line per tool-call-bearing delta (never for role/content frames), fields
    verbatim off the frame, ts_utc parseable — continuation deltas keep their absent
    id/name as null exactly as the frame delivered them."""
    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")
    acc = RelayChatAccumulator()
    for frame in _batch_frames():
        acc.observe(frame)

    records = _tap_records()
    assert [(r["index"], r["id"], r["name_chunk"], r["args_head"]) for r in records] == [
        (0, "call_0", "read_file", "{\"pa"),
        (0, None, None, "th\": \"/tmp/a\"}"),
        (1, "call_1", "write_file", "{\"pa"),
        (1, None, None, "th\": \"/tmp/b\"}"),
        (2, "call_2", "list_dir", "{\"path\": \"/\"}"),
    ]
    for record in records:
        assert record["args_len"] == len(record["args_head"])  # short fragments: head is whole args
        assert record["session_tag"] == "unknown"  # no session tag reachable at the relay feed site
        assert record["ts_utc"].endswith("Z")
        assert datetime.fromisoformat(record["ts_utc"]).tzinfo is not None
        assert "finish_reason" not in record  # these frames carried none on the delta


def test_first_of_batch_empty_name_and_id_recorded_verbatim(monkeypatch):
    """The exact captured failure shape — first delta with empty id/name but intact
    arguments — is kept verbatim, and oversized args cap only the head preview."""
    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")
    args = '{"path": "/tmp/x", "content": "arg-' + "x" * 100 + '"}'
    tap_tool_call_delta("sess-tap-1201", {"index": 0, "id": "",
                                          "function": {"name": "", "arguments": args}})

    record = _tap_records()[0]
    assert record["id"] == ""  # verbatim empty, not coalesced away
    assert record["name_chunk"] == ""
    assert record["args_len"] == len(args)
    assert record["args_head"] == args[:80]
    assert record["session_tag"] == "sess-tap-1201"
    assert record["ts_utc"].endswith("Z")


def test_finish_reason_recorded_only_when_frame_carries_it(monkeypatch):
    """``finish_reason`` rides the record only when the delta frame itself has one."""
    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")
    tap_tool_call_delta("s", {"index": 0, "id": "call_a",
                              "function": {"name": "todo", "arguments": "{}"},
                              "finish_reason": "tool_calls"})
    tap_tool_call_delta("s", {"index": 1, "id": "call_b",
                              "function": {"name": "todo", "arguments": "{}"}})

    last_frame, next_frame = _tap_records()
    assert last_frame["finish_reason"] == "tool_calls"
    assert "finish_reason" not in next_frame


# ── strictly observational ──────────────────────────────────────────────────────


def test_tap_failure_never_raises(monkeypatch):
    """A broken sink or a hostile frame shape must never break the feed path: both
    are swallowed to DEBUG and leave no file."""
    from agent import tool_call_stream_tap as ttap

    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")

    def explode(record):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(ttap, "_append_tap_record", explode)
    tap_tool_call_delta("s", {"index": 0, "id": "call_x",
                              "function": {"name": "todo", "arguments": "{}"}})

    class Exploding:
        @property
        def function(self):
            raise RuntimeError("nope")

    tap_tool_call_delta("s", Exploding())

    assert not _tap_path().exists()


# ── rotation + permissions ──────────────────────────────────────────────────────


def test_rotation_moves_oversized_file_to_dot_1(monkeypatch):
    """Past the 64 MiB cap the jsonl renames to tool_call_stream_tap.jsonl.1 (any
    older .1 is overwritten) and the fresh file receives the new record."""
    from agent import tool_call_stream_tap as ttap

    logs_dir = _tap_path().parent
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / (_TAP_FILENAME + ".1")).write_text("previous generation\n", encoding="utf-8")
    (logs_dir / _TAP_FILENAME).write_bytes(b"x" * 100)  # tiny file; the CAP is what we mock

    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")
    monkeypatch.setattr(ttap, "_TAP_ROTATE_BYTES", 10)
    tap_tool_call_delta("s", {"index": 0, "id": "call_r",
                              "function": {"name": "todo", "arguments": "{}"}})

    rotated = logs_dir / (_TAP_FILENAME + ".1")
    assert rotated.read_text(encoding="utf-8").startswith("xxxx")  # the oversized file moved here
    fresh = _tap_records()
    assert len(fresh) == 1 and fresh[0]["id"] == "call_r"


@pytest.mark.platforms("posix")
def test_tap_dir_and_file_permissions_enforced_even_when_dir_preexists_loose(monkeypatch):
    """Logs dir 0700, tap file 0600 — enforced even when the dir pre-exists 0755
    (the evidence-writer hygiene class; argument previews may embed secrets)."""
    monkeypatch.setenv("HERMES_TOOL_CALL_TAP", "1")
    logs_dir = _tap_path().parent
    logs_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(logs_dir, 0o755)  # simulate a pre-existing looser dir

    tap_tool_call_delta("s", {"index": 0, "id": "call_p",
                              "function": {"name": "todo", "arguments": "{}"}})

    assert (logs_dir.stat().st_mode & 0o777) == 0o700
    assert (_tap_path().stat().st_mode & 0o777) == 0o600
