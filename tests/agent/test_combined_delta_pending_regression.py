"""Regression: a combined content+tool_calls stream delta must not lose the call.

Chat-completions streams (multi-token-packed models) commonly merge the LAST
content token and the FIRST tool-call delta (``id`` + ``function.name``) into
one chunk. The live consumer loop's content-pending branch (SSE-echo guard) in
``agent/chat_completion_helpers.py`` ends in ``continue``, which skipped that
delta's own ``tool_calls`` entirely: the call materialized with an empty name
and empty call id while the later args-only deltas fed fine — the production
signature "empty name + empty call_id + intact arguments" (stage mixed_reject,
tool_call_failures.jsonl, TASK-FIX2-1201).

Drives the real consumer loop through ``run_conversation`` against an
in-process SSE provider; harness patterned on the E2E fixture in
``tests/agent/test_empty_tool_name_loop_dampening.py``. Tap-independent: asserts
the materialized message the accumulator feeds, never tap records.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

# Repo root = three levels up from tests/agent/<file>.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


class _MockHandler(BaseHTTPRequestHandler):
    # Set by the fixture before each request cycle: one list of raw SSE chunk
    # dicts per POST (verbatim wire control, unlike the message->chunks helper
    # in the dampening harness — the defect lives in chunk SHAPES).
    captured_requests: list = []
    chunk_queue: list = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length).decode())
        type(self).captured_requests.append(req)
        if req.get("stream") is True:
            if type(self).chunk_queue:
                chunks = type(self).chunk_queue.pop(0)
            else:  # defensive tail: a plain text turn
                chunks = [{"id": "m", "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "DONE"}, "finish_reason": "stop"}]}]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            body = json.dumps({
                "id": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "DONE"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, *a, **kw):  # silence the default stderr logging
        pass


def _delta(content=None, tool_calls=None, finish=None) -> dict:
    delta = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {"id": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


_ROLE_CHUNK = {"id": "m", "choices": [
    {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}

# A pure SSE comment/heartbeat line: _provider_stream_text_may_be_sse() stays
# True on the post-join re-check, so the pending branch holds the text AND its
# trailing `continue` fires.
_KEEPALIVE_CONTENT = ": stream keepalive\n"


def _tool_call_intro(call_id: str, name: str) -> dict:
    return {"index": 0, "id": call_id, "type": "function",
            "function": {"name": name, "arguments": ""}}


def _args_delta(args: str) -> dict:
    return _delta(tool_calls=[{"index": 0, "function": {"arguments": args}}])


@pytest.fixture()
def agent_env():
    """Spin up the mock provider + an isolated HERMES_HOME, yield (agent, handler)."""
    _MockHandler.captured_requests = []
    _MockHandler.chunk_queue = []
    srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    test_home = tempfile.mkdtemp(prefix="hermes_e2e_combined_delta_")
    os.makedirs(os.path.join(test_home, ".hermes"))
    prev_home = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = os.path.join(test_home, ".hermes")

    # Import fresh so the patched conversation_loop is exercised even when the
    # module was imported earlier in the same worker.
    saved_modules = dict(sys.modules)  # restored in finally — see below
    for mod in list(sys.modules):
        if mod == "run_agent" or mod.startswith("agent.") or mod.startswith("tools.") or mod.startswith("hermes_"):
            del sys.modules[mod]
    # hermes_bootstrap's module body runs activate_dependencies() at import; that
    # probes <repo>/../manifest.json — the guarded REAL hermes home whenever the
    # checkout lives under ~/.hermes. These tests never need venv activation, so
    # stub the activator to a no-op for the import and restore after.
    import pm.environments as _pm_env
    _saved_activator = _pm_env.activate_dependencies
    _pm_env.activate_dependencies = lambda *_args, **_kwargs: None
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url=f"http://127.0.0.1:{port}/v1",
        provider="openai-compat", model="test-model",
        max_iterations=10, enabled_toolsets=[],
        quiet_mode=True, skip_context_files=True, skip_memory=True,
        save_trajectories=False, platform="cli",
    )
    agent.valid_tool_names = {"terminal"}

    try:
        yield agent, _MockHandler
    finally:
        srv.shutdown()
        shutil.rmtree(test_home, ignore_errors=True)
        # Put the original module objects back: sibling test files hold module-level
        # references into hermes_cli.*/tools.* and their monkeypatches would otherwise
        # land on modules the app no longer imports.
        sys.modules.clear()
        sys.modules.update(saved_modules)
        for _name, _mod in saved_modules.items():
            _parent, _, _child = _name.rpartition(".")
            if _parent and _parent in saved_modules:
                try:
                    setattr(saved_modules[_parent], _child, _mod)
                except Exception:
                    pass
        if prev_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = prev_home
        _pm_env.activate_dependencies = _saved_activator


def _instrument(agent, monkeypatch) -> tuple[list, list]:
    """Record (kind, payload) stream emissions in delivery order, and snapshot the
    MATERIALIZED tool calls (the message the accumulator fed) at the tool-round
    validation seam — before in-place id uniquification rewrites them."""
    events: list = []
    captured: list = []

    def _on_delta(text):
        if isinstance(text, str):  # turn_tool_round also signals with objects/None
            events.append(("delta", text))
        return True

    def _on_tool_started(name):
        events.append(("tool_started", name))
        return True

    agent.stream_delta_callback = _on_delta
    agent.tool_gen_callback = _on_tool_started

    import agent.turn_tool_round as _ttr
    _original_validate = _ttr.validate_tool_calls

    def _snapshotting_validate(_agent, assistant_message, finish_reason, **kwargs):
        for tc in getattr(assistant_message, "tool_calls", None) or []:
            captured.append((getattr(tc, "id", None),
                             getattr(tc.function, "name", None),
                             getattr(tc.function, "arguments", None)))
        return _original_validate(_agent, assistant_message, finish_reason, **kwargs)

    monkeypatch.setattr(_ttr, "validate_tool_calls", _snapshotting_validate)

    # Registry dispatch seam the executor actually reads (import model_tools at
    # call time); keeps the scripted "terminal" call Hermetic.
    monkeypatch.setattr("model_tools.handle_function_call",
                        lambda name, args, task_id=None, **kw: "stub-ok")
    return events, captured


def _assistant_tool_call_rows(messages) -> list:
    return [m for m in messages
            if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls")]


def test_combined_pending_delta_keeps_tool_call(agent_env, monkeypatch):
    """The delta that trips the pending branch must still feed its OWN tool_calls.

    Chunk 2 carries the keepalive-looking content AND tool-call #1's intro
    (id + function.name); the pending hold + `continue` used to swallow it, so
    the call materialized with an empty name and empty id while the later
    args-only deltas still fed (production signature, stage mixed_reject).
    """
    agent, handler = agent_env
    events, captured = _instrument(agent, monkeypatch)
    handler.chunk_queue.append([
        _ROLE_CHUNK,
        _delta(content=_KEEPALIVE_CONTENT, tool_calls=[_tool_call_intro("call_probe", "terminal")]),
        _args_delta('{"cmd"'),
        _args_delta(': "ls'),
        _args_delta('"}'),
        _delta(finish="tool_calls"),
    ])
    handler.chunk_queue.append([
        _ROLE_CHUNK,
        _delta(content="All done in plain text."),
        _delta(finish="stop"),
    ])

    result = agent.run_conversation("run the listing", conversation_history=[], task_id="t")

    # The materialized message the accumulator feeds, snapshotted at the
    # validation seam before any in-place repair: exactly one call, with the
    # combined delta's id + name intact and the later deltas' arguments joined.
    assert captured == [("call_probe", "terminal", '{"cmd": "ls"}')], \
        f"materialized tool calls wrong: {captured!r}"
    rows = _assistant_tool_call_rows(result.get("messages") or [])
    assert len(rows) == 1, f"expected one assistant tool-call row, got {len(rows)}"
    calls = rows[0]["tool_calls"]
    assert len(calls) == 1, f"expected exactly one materialized tool call, got {calls!r}"
    tc = calls[0]
    # The combined delta's id + name must survive; args come from the later deltas.
    assert tc["function"]["name"] == "terminal", f"tool name lost from the combined delta: {tc!r}"
    assert tc["id"] == "call_probe", f"tool call id lost from the combined delta: {tc!r}"
    assert tc["function"]["arguments"] == '{"cmd": "ls"}'
    # Content side: the held text is still delivered on the tool-call row (loss check).
    assert rows[0]["content"] == ": stream keepalive", f"content lost: {rows[0]!r}"
    # Ordering: the held pending text flushes BEFORE the fed call's tool-started emission.
    kinds = [kind for kind, _payload in events]
    assert "tool_started" in kinds, f"tool-started never emitted: {events!r}"
    first_tool = kinds.index("tool_started")
    deltas_before = [payload for kind, payload in events[:first_tool] if kind == "delta"]
    assert any("stream keepalive" in d for d in deltas_before), \
        f"pending text did not flush before tool-started: {events!r}"
    assert result.get("final_response") == "All done in plain text."


def test_split_pending_then_tool_delta_still_feeds(agent_env, monkeypatch):
    """Guard: the already-working split shape (held text, intro on its own delta).

    The fix must change ONLY the combined case — held pending text still
    flushes before the fed call's tool-started emission, exactly as the
    pre-existing tool_calls path behaved.
    """
    agent, handler = agent_env
    events, captured = _instrument(agent, monkeypatch)
    handler.chunk_queue.append([
        _ROLE_CHUNK,
        _delta(content=_KEEPALIVE_CONTENT),
        _delta(tool_calls=[_tool_call_intro("call_split", "terminal")]),
        _args_delta('{"cmd"'),
        _args_delta(': "ls'),
        _args_delta('"}'),
        _delta(finish="tool_calls"),
    ])
    handler.chunk_queue.append([
        _ROLE_CHUNK,
        _delta(content="All done in plain text."),
        _delta(finish="stop"),
    ])

    result = agent.run_conversation("run the listing", conversation_history=[], task_id="t")

    assert captured == [("call_split", "terminal", '{"cmd": "ls"}')], \
        f"materialized tool calls wrong: {captured!r}"
    rows = _assistant_tool_call_rows(result.get("messages") or [])
    assert len(rows) == 1, f"expected one assistant tool-call row, got {len(rows)}"
    calls = rows[0]["tool_calls"]
    assert len(calls) == 1, f"expected exactly one materialized tool call, got {calls!r}"
    tc = calls[0]
    assert tc["function"]["name"] == "terminal", f"tool name lost: {tc!r}"
    assert tc["id"] == "call_split", f"tool call id lost: {tc!r}"
    assert tc["function"]["arguments"] == '{"cmd": "ls"}'
    assert rows[0]["content"] == ": stream keepalive", f"content lost: {rows[0]!r}"
    kinds = [kind for kind, _payload in events]
    assert "tool_started" in kinds, f"tool-started never emitted: {events!r}"
    first_tool = kinds.index("tool_started")
    deltas_before = [payload for kind, payload in events[:first_tool] if kind == "delta"]
    assert any("stream keepalive" in d for d in deltas_before), \
        f"pending text did not flush before tool-started: {events!r}"
    assert result.get("final_response") == "All done in plain text."
