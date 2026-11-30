"""Cron premature-stop guard: bounce an incomplete final response exactly once.

GLM-5.3-Flash cron runs sometimes fire a stop token right after an announcement
line ("Step 2 — ...:", "Let me ..."), mid-report; the harness delivers the interim
announcement as the final report. Cron prompts carrying the
``COMPLETION LAW (anti-truncation)`` paragraph already require every final
response to end with the literal ``=== END OF REPORT ===`` line (or be exactly
``[SILENT]``) — this guard enforces the same contract at delivery time, inside
the cron run path only (interactive chats are never touched):

1. after the agent's turn ends with a text response, detect an incomplete report
   (:func:`incomplete_report_needs_bounce`);
2. persist evidence of the call that produced it (:func:`capture_evidence`);
3. append ONE user nudge to the running conversation and let the loop continue
   (:func:`bounce_premature_stop`). A second incomplete final is delivered
   as-is — never bounce twice, never fail the run, never raise.

The marker strings live here as named constants; the prompt law paragraphs and
this guard must not drift.
"""

from __future__ import annotations
import json
import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from agent.llm_call_evidence import (
    TAIL_CHARS,
    clear_llm_call_evidence,
    last_llm_call_evidence,
)
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# The law paragraph's heading in cron prompts; its presence arms the guard for that job.
COMPLETION_LAW_MARKER = "COMPLETION LAW (anti-truncation)"
# The literal final line the law requires.
END_OF_REPORT_MARKER = "=== END OF REPORT ==="
# The law's other accepted final: exactly this, nothing else.
SILENT_MARKER = "[SILENT]"

# Appended verbatim as the bounce's user turn (single sentence, exact marker).
BOUNCE_NUDGE = (
    f'Your last message was an incomplete announcement: it did not end with the required '
    f'"{END_OF_REPORT_MARKER}" line. Complete the remaining work and deliver the full final '
    f"report, ending with that exact line."
)

_LOG_DIRNAME = "stop_guard"


def incomplete_report_needs_bounce(final_response_text: Any, job_prompt: Any) -> bool:
    """True when the law applies to this job and the final response lacks its marker.

    Pure and total: any surprise (odd types, hostile objects) degrades to False —
    detection must never be able to break a run.
    """
    try:
        if not job_prompt or COMPLETION_LAW_MARKER not in job_prompt:
            return False
        if not final_response_text:
            return False
        stripped = str(final_response_text).strip()
        if not stripped or stripped == SILENT_MARKER:
            return False
        return END_OF_REPORT_MARKER not in final_response_text
    except Exception:
        logger.debug("cron stop guard: detection degraded to no-bounce", exc_info=True)
        return False


def arm_guard(agent: Any, job_prompt: Any) -> None:
    """Arm per-call evidence capture on the cron agent when the job's prompt carries
    the completion law; unarmed agents capture nothing (zero behavior change)."""
    try:
        agent._stop_guard_capture = bool(job_prompt) and COMPLETION_LAW_MARKER in job_prompt
        clear_llm_call_evidence(agent)  # fresh lifecycle: no stale prior-job evidence
    except Exception:
        logger.debug("cron stop guard: arming degraded to unarmed", exc_info=True)
        agent._stop_guard_capture = False


def _guard_dir() -> Path:
    return Path(get_hermes_home()) / "logs" / _LOG_DIRNAME


def _safe_job_id(job_id: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(job_id or "unknown"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _capture_stem(now: datetime, job_id: Any, attempt: int) -> str:
    stamp = now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond:06d}Z"
    return f"{stamp}-{_safe_job_id(job_id)}-attempt{attempt}"


def capture_evidence(
    job_id: Any, attempt: int, *, final_response_text: Any, evidence: dict[str, Any]
) -> Optional[Path]:
    """Persist the premature-stop evidence pair for one detection hit.

    Writes ``<stem>.json`` (the observed response fields) and, when a request
    snapshot exists, ``<stem>.request.json`` (the full completion request body
    exactly as sent, for verbatim replay). Best effort: a failure logs a WARNING
    and returns None — evidence must never fail the run or delay the bounce.
    """
    try:
        now = datetime.now(UTC)
        stem = _capture_stem(now, job_id, attempt)
        payload = {
            "timestamp": now.isoformat().replace("+00:00", "Z"),
            "job_id": job_id,
            "attempt": attempt,
            "model": evidence.get("model"),
            "provider": evidence.get("provider"),
            "base_url": evidence.get("base_url"),
            "request_id": evidence.get("request_id"),
            "finish_reason": evidence.get("finish_reason"),
            "stop_reason": evidence.get("stop_reason"),
            "response_tail": str(final_response_text or "")[-TAIL_CHARS:],
            "reasoning_tail": str(evidence.get("reasoning_tail") or "")[-TAIL_CHARS:],
            "tool_calls": evidence.get("tool_calls") if isinstance(evidence.get("tool_calls"), list) else [],
        }
        directory = _guard_dir()
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(directory / f"{stem}.json", payload)
        request_body = evidence.get("request")
        if isinstance(request_body, dict):
            _atomic_write_json(directory / f"{stem}.request.json", request_body)
        return directory / f"{stem}.json"
    except Exception:
        logger.warning(
            "cron premature-stop guard: evidence capture failed (job=%s)", job_id, exc_info=True)
        return None


def bounce_premature_stop(
    agent: Any, final_response: str, job_prompt: Any, job_id: Any,
    *, rerun: Callable[[str], Any],
) -> str:
    """The cron run path's delivery-time guard; returns the final response to deliver.

    ``rerun(prompt)`` appends the nudge as a user turn and lets the loop continue
    (the same inactivity-watchdogged ``run_conversation`` as the original fire).
    Every step is resilient: detection miss → deliver unchanged; bounce or
    capture failure → deliver the original response.
    """
    try:
        if not incomplete_report_needs_bounce(final_response, job_prompt):
            clear_llm_call_evidence(agent)  # turn ends here: evidence never consumed
            return final_response
        capture_evidence(
            job_id, 1, final_response_text=final_response,
            evidence=last_llm_call_evidence(agent))
        clear_llm_call_evidence(agent)  # the rerun's own calls must re-note, not replay this
        logger.info("cron premature-stop guard: bounced incomplete final response (job=%s)", job_id)
        second = rerun(BOUNCE_NUDGE)
        second_text = ""
        if isinstance(second, dict):
            second_evidence = last_llm_call_evidence(agent)
            if not second_evidence:
                second_evidence = {
                    "model": second.get("model"), "provider": second.get("provider"),
                    "base_url": second.get("base_url"),
                }
            second_text = str(second.get("final_response") or "")
            capture_evidence(
                job_id, 2, final_response_text=second_text, evidence=second_evidence)
        clear_llm_call_evidence(agent)
        # A failed or empty second pass (API error, inactivity timeout) delivers the
        # original response rather than nothing; an incomplete second is delivered as-is.
        if not second_text.strip() or second.get("failed"):
            return final_response
        return second_text
    except Exception:
        logger.warning(
            "cron premature-stop guard: bounce failed; delivering original response (job=%s)",
            job_id, exc_info=True)
        return final_response
