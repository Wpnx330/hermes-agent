"""Cron premature-stop guard: detection, single bounce, and evidence capture.

Cron prompts carrying the COMPLETION LAW require a final response to end with
``=== END OF REPORT ===`` (or be exactly ``[SILENT]``). GLM-5.3-Flash cron runs
sometimes emit a stop token right after an announcement line, mid-report, so the
delivery-time guard bounces once and lets the loop continue.
"""

import json
import logging
from types import SimpleNamespace

import pytest

from agent import llm_call_evidence
from cron import stop_guard
from cron.stop_guard import (
    BOUNCE_NUDGE,
    COMPLETION_LAW_MARKER,
    END_OF_REPORT_MARKER,
    SILENT_MARKER,
    arm_guard,
    bounce_premature_stop,
    capture_evidence,
    incomplete_report_needs_bounce,
)

LAW_PROMPT = (
    "Daily selftest brief.\n\nCOMPLETION LAW (anti-truncation): your final response must "
    f"end with the literal line {END_OF_REPORT_MARKER}.\n"
)
COMPLETE_RESPONSE = f"Selftest journey = PASS.\n\n{END_OF_REPORT_MARKER}"
ANNOUNCEMENT_RESPONSE = "Step 2 — the critical check: the drive-c52 opening boot:"


# ---------------------------------------------------------------- detection

def test_detection_bounces_when_law_present_and_marker_missing():
    assert incomplete_report_needs_bounce(ANNOUNCEMENT_RESPONSE, LAW_PROMPT) is True


def test_detection_passes_when_law_present_and_marker_present():
    assert incomplete_report_needs_bounce(COMPLETE_RESPONSE, LAW_PROMPT) is False


@pytest.mark.parametrize("response", [f"done {END_OF_REPORT_MARKER}", COMPLETE_RESPONSE])
def test_detection_never_bounces_when_law_absent(response):
    assert incomplete_report_needs_bounce(response, "plain prompt, no law") is False
    assert incomplete_report_needs_bounce(response, "") is False


def test_detection_never_bounces_on_exact_silent_marker():
    assert incomplete_report_needs_bounce(SILENT_MARKER, LAW_PROMPT) is False
    assert incomplete_report_needs_bounce(f"  {SILENT_MARKER}  \n", LAW_PROMPT) is False


def test_detection_never_bounces_on_empty_response():
    assert incomplete_report_needs_bounce("", LAW_PROMPT) is False
    assert incomplete_report_needs_bounce("   \n  ", LAW_PROMPT) is False
    assert incomplete_report_needs_bounce(None, LAW_PROMPT) is False


def test_detection_exception_degrades_to_no_bounce():
    class Hostile:
        def __bool__(self):
            return True

        def __contains__(self, item):
            raise RuntimeError("hostile prompt")

    assert incomplete_report_needs_bounce(ANNOUNCEMENT_RESPONSE, Hostile()) is False


def test_bounce_nudge_carries_the_exact_marker():
    # The nudge and the law must not drift: the sentence quotes the literal marker line.
    assert END_OF_REPORT_MARKER in BOUNCE_NUDGE
    assert COMPLETION_LAW_MARKER in LAW_PROMPT


# ---------------------------------------------------- evidence capture

@pytest.fixture()
def guard_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home / "logs" / "stop_guard"


def _evidence(**overrides):
    base = {
        "model": "glm-5.3-flash", "provider": "dgx", "base_url": "http://localhost:4000/v1",
        "request_id": "resp-123", "finish_reason": "stop", "stop_reason": None,
        "reasoning_tail": "thinking about the report"[-30:],
        "tool_calls": [],
        "request": {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.6},
    }
    base.update(overrides)
    return base


def test_capture_writes_pair_with_every_required_field(guard_home):
    capture_evidence("job-1", 1, final_response_text=ANNOUNCEMENT_RESPONSE, evidence=_evidence())

    captures = sorted(guard_home.glob("*-job-1-attempt1.json"))
    requests = sorted(guard_home.glob("*-job-1-attempt1.request.json"))
    assert len(captures) == 1 and len(requests) == 1
    payload = json.loads(captures[0].read_text(encoding="utf-8"))
    for key in ("timestamp", "job_id", "model", "provider", "base_url", "request_id",
                "finish_reason", "stop_reason", "response_tail", "reasoning_tail", "tool_calls"):
        assert key in payload, key
    assert payload["job_id"] == "job-1"
    assert payload["finish_reason"] == "stop"
    assert payload["tool_calls"] == []
    assert len(payload["response_tail"]) <= 300
    assert len(payload["reasoning_tail"]) <= 300
    assert payload["timestamp"].endswith("Z")
    # The request body is replayable verbatim: model, messages and sampling params intact.
    request = json.loads(requests[0].read_text(encoding="utf-8"))
    assert request["model"] == "glm-5.3-flash"
    assert request["temperature"] == 0.6
    assert request["messages"] == [{"role": "user", "content": "hi"}]


def test_capture_failure_degrades_to_warning_and_bounce_still_happens(guard_home, caplog, monkeypatch):
    def broken_write(path, payload):
        raise OSError("disk full")

    monkeypatch.setattr(stop_guard, "_atomic_write_json", broken_write)
    agent = SimpleNamespace()
    nudges = []

    with caplog.at_level(logging.WARNING, logger="cron.stop_guard"):
        delivered = bounce_premature_stop(
            agent, ANNOUNCEMENT_RESPONSE, LAW_PROMPT, "job-1",
            rerun=lambda nudge: (nudges.append(nudge),
                                 {"final_response": COMPLETE_RESPONSE, "failed": False})[1])

    assert delivered == COMPLETE_RESPONSE  # the bounce happened despite the capture failure
    assert nudges == [BOUNCE_NUDGE]
    assert any("evidence capture failed" in rec.getMessage() for rec in caplog.records)
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


# ---------------------------------------------------------- bounce path

def test_bounce_captures_before_nudge_and_captures_second_attempt(guard_home, monkeypatch):
    order = []
    real_capture = stop_guard.capture_evidence

    def spying_capture(job_id, attempt, *, final_response_text, evidence):
        order.append(("capture", attempt))
        return real_capture(job_id, attempt, final_response_text=final_response_text,
                            evidence=evidence)

    monkeypatch.setattr(stop_guard, "capture_evidence", spying_capture)
    agent = SimpleNamespace(_last_llm_call_evidence=_evidence())
    nudges = []

    def rerun(nudge):
        order.append(("nudge",))
        nudges.append(nudge)
        return {"final_response": ANNOUNCEMENT_RESPONSE, "failed": False}

    delivered = bounce_premature_stop(agent, ANNOUNCEMENT_RESPONSE, LAW_PROMPT, "job-2",
                                      rerun=rerun)

    # Evidence for the hit is persisted BEFORE the nudge is appended; the second
    # final is captured as attempt 2 and delivered as-is.
    assert order == [("capture", 1), ("nudge",), ("capture", 2)]
    assert nudges == [BOUNCE_NUDGE]
    assert delivered == ANNOUNCEMENT_RESPONSE
    # Attempt 1 persisted the capture + verbatim-request pair; attempt 2 the second final.
    assert len(list(guard_home.glob("*-job-2-attempt1*.json"))) == 2
    assert len(list(guard_home.glob("*-job-2-attempt2.json"))) == 1


def test_second_incomplete_final_delivered_as_is_never_bounced_twice(guard_home):
    reruns = []

    def rerun(nudge):
        reruns.append(nudge)
        return {"final_response": ANNOUNCEMENT_RESPONSE, "failed": False}

    delivered = bounce_premature_stop(
        SimpleNamespace(), ANNOUNCEMENT_RESPONSE, LAW_PROMPT, "job-3", rerun=rerun)

    assert reruns == [BOUNCE_NUDGE]  # exactly one nudge
    assert delivered == ANNOUNCEMENT_RESPONSE


def test_failed_or_empty_second_pass_delivers_original():
    def rerun(_nudge):
        return {"final_response": "", "failed": True}

    delivered = bounce_premature_stop(
        SimpleNamespace(), ANNOUNCEMENT_RESPONSE, LAW_PROMPT, "job-4", rerun=rerun)
    assert delivered == ANNOUNCEMENT_RESPONSE


def test_complete_silent_empty_and_nonlaw_never_rerun():
    for response in (COMPLETE_RESPONSE, SILENT_MARKER, ""):
        calls = []
        bounce_premature_stop(SimpleNamespace(), response, LAW_PROMPT, "job-5", rerun=calls.append)
        assert calls == []
    for prompt in (LAW_PROMPT, "no law"):
        calls = []
        bounce_premature_stop(
            SimpleNamespace(), ANNOUNCEMENT_RESPONSE, prompt, "job-5", rerun=calls.append)
        # Only the law-armed prompt bounces an incomplete response.
        assert calls == ([BOUNCE_NUDGE] if prompt == LAW_PROMPT else [])


def test_bounce_exception_degrades_to_original_response(monkeypatch):
    monkeypatch.setattr(stop_guard, "capture_evidence", None)  # a non-callable explodes

    delivered = bounce_premature_stop(
        SimpleNamespace(), ANNOUNCEMENT_RESPONSE, LAW_PROMPT, "job-6", rerun=list)

    assert delivered == ANNOUNCEMENT_RESPONSE


# --------------------------------------------- arming + snapshot capture

def test_arm_guard_only_when_law_present():
    armed, unarmed = SimpleNamespace(), SimpleNamespace()
    arm_guard(armed, LAW_PROMPT)
    arm_guard(unarmed, "plain prompt")
    assert armed._stop_guard_capture is True
    assert unarmed._stop_guard_capture is False


def test_unarmed_agent_records_no_evidence():
    agent = SimpleNamespace(model="m", provider="p", base_url="u")
    response = SimpleNamespace(
        id="resp-1", model="m",
        choices=[SimpleNamespace(finish_reason="stop",
                                 message=SimpleNamespace(content="x", tool_calls=None))])
    llm_call_evidence.note_llm_call_evidence(agent, {"model": "m"}, response)
    assert llm_call_evidence.last_llm_call_evidence(agent) == {}


def test_armed_agent_snapshots_request_body_as_sent():
    agent = SimpleNamespace(model="m", provider="p", base_url="u", _stop_guard_capture=True)
    api_kwargs = {
        "model": "glm-5.3-flash", "temperature": 0.7, "max_tokens": 512,
        "messages": [{"role": "user", "content": "write the report"}],
        "timeout": 30, "http_client": object(),
    }
    message = SimpleNamespace(content="Step 2 —", tool_calls=[], reasoning_content="deep thought")
    response = SimpleNamespace(
        id="resp-9", model="glm-5.3-flash",
        choices=[SimpleNamespace(finish_reason="stop", message=message)])

    llm_call_evidence.note_llm_call_evidence(agent, api_kwargs, response)
    evidence = llm_call_evidence.last_llm_call_evidence(agent)

    assert evidence["request_id"] == "resp-9"
    assert evidence["finish_reason"] == "stop"
    assert evidence["reasoning_tail"] == "deep thought"
    assert evidence["tool_calls"] == []
    body = evidence["request"]
    assert body["model"] == "glm-5.3-flash" and body["max_tokens"] == 512
    assert body["messages"] == [{"role": "user", "content": "write the report"}]
    assert "timeout" not in body and "http_client" not in body
    # The snapshot is a copy: later mutation of the live payload must not drift it.
    api_kwargs["messages"].append({"role": "user", "content": "drift"})
    assert llm_call_evidence.last_llm_call_evidence(agent)["request"]["messages"] == [
        {"role": "user", "content": "write the report"}]


# ------------------------------------- lifecycle reset + header redaction

def test_clear_llm_call_evidence_drops_the_snapshot():
    agent = SimpleNamespace(_stop_guard_capture=True, _last_llm_call_evidence=_evidence())

    llm_call_evidence.clear_llm_call_evidence(agent)

    assert llm_call_evidence.last_llm_call_evidence(agent) == {}


def test_clear_llm_call_evidence_never_raises_on_hostile_agent():
    class Hostile:
        def __setattr__(self, name, value):
            raise RuntimeError("hostile agent")

    llm_call_evidence.clear_llm_call_evidence(Hostile())  # must not raise


def test_arm_guard_resets_stale_evidence():
    agent = SimpleNamespace(_last_llm_call_evidence=_evidence())

    arm_guard(agent, LAW_PROMPT)

    assert llm_call_evidence.last_llm_call_evidence(agent) == {}


def test_request_snapshot_redacts_auth_shaped_headers():
    agent = SimpleNamespace(model="m", provider="p", base_url="u", _stop_guard_capture=True)
    api_kwargs = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "extra_headers": {
            "Authorization": "Bearer sk-secret",
            "x-api-key": "sk-key",  # case-insensitive on the header name
            "Cookie": "session=abc",
            "Proxy-Authorization": "Basic zzz",
            "X-Trace-Id": "keep-me",
        },
    }
    response = SimpleNamespace(
        id="r", model="m",
        choices=[SimpleNamespace(finish_reason="stop",
                                 message=SimpleNamespace(content="x", tool_calls=None))])

    llm_call_evidence.note_llm_call_evidence(agent, api_kwargs, response)

    headers = llm_call_evidence.last_llm_call_evidence(agent)["request"]["extra_headers"]
    assert headers["Authorization"] == "***"
    assert headers["x-api-key"] == "***"
    assert headers["Cookie"] == "***"
    assert headers["Proxy-Authorization"] == "***"
    assert headers["X-Trace-Id"] == "keep-me"  # non-auth headers survive verbatim


def test_second_attempt_never_replays_stale_first_attempt_evidence(guard_home):
    # A rerun that makes no new API calls must not re-persist attempt 1's request body.
    agent = SimpleNamespace(_last_llm_call_evidence=_evidence())

    bounce_premature_stop(
        agent, ANNOUNCEMENT_RESPONSE, LAW_PROMPT, "job-lifecycle",
        rerun=lambda _nudge: {"final_response": ANNOUNCEMENT_RESPONSE, "failed": False})

    assert not list(guard_home.glob("*-job-lifecycle-attempt2.request.json"))
