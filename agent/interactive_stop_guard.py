"""Interactive premature-stop guard: one continuation nudge when a chat turn stops on a colon.

Interactive sibling of the cron premature-stop guard (``cron/stop_guard.py``):
GLM-5.3-Flash sometimes fires the stop token right after an announcement line
("Here is the plan:"), mid-answer, so an INTERACTIVE session (Discord/local
chat) reports "complete" while the answer is half-delivered. Same detection,
same continuation mechanism, same evidence directory as the cron guard — gated
separately and OFF by default (``stops.interactive_guard``):

1. detect a colon-stop — ``finish_reason="stop"``, zero tool calls, content
   ending with a literal ``:`` (:func:`colon_stop_needs_continuation`);
2. append ONE continuation nudge (a user-role message) and let the turn loop
   continue — the cron guard's mechanism, never a prefilled assistant prefix;
3. a further colon-stop in the same turn passes through untouched once
   ``stops.continue_attempts`` (default 1) is spent — never nudge twice;
4. append JSONL evidence to the cron guard's evidence directory
   (``<home>/logs/stop_guard/interactive.jsonl``): one ``fired`` record per
   detection hit and one ``resolved`` record once the continuation resolves.

The gate hook lives in ``agent/turn_stop_gates.py::apply_stop_gates`` (the
text-final stop-gate ladder); bare cron lanes never enter it — the gate
requires ``agent.platform != "cron"`` (the cron guard covers those). When the
gate is off, every entry point is a no-op and interactive chat behavior is
byte-identical.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from agent.message_metadata import stamp_message_uid
from hermes_constants import get_hermes_home

logger = logging.getLogger("agent.conversation_loop")

# Same evidence directory as the cron guard (cron/stop_guard.py).
_LOG_DIRNAME = "stop_guard"
_EVIDENCE_FILENAME = "interactive.jsonl"

# Last N chars of assistant content kept in an evidence record (cron guard parity).
_TAIL_CHARS = 300

# Appended verbatim as the continuation's user turn. A constant on purpose: no model
# content is ever interpolated into it, so a hostile response cannot inject
# instructions through the nudge.
CONTINUE_NUDGE = (
    "Your last message ended on a colon but the turn was marked complete, which usually "
    "means the response was cut off mid-delivery. Continue exactly where you stopped and "
    "deliver the rest of the response."
)


def colon_stop_needs_continuation(finish_reason: Any, tool_calls: Any, content: Any) -> bool:
    """True when a clean text stop ends on a colon (the premature-stop trigger).

    Pure and total: any surprise (odd types, hostile objects) degrades to False —
    detection must never be able to break a turn.
    """
    try:
        if finish_reason != "stop":
            return False
        if tool_calls:
            return False
        stripped = str(content or "").strip()
        return bool(stripped) and stripped.endswith(":")
    except Exception:
        logger.debug(
            "interactive stop guard: detection degraded to no-continuation", exc_info=True)
        return False


def max_attempts(agent: Any) -> int:
    """The ``stops.continue_attempts`` cap, hardened: non-int/negative values degrade to 1."""
    try:
        return max(1, int(getattr(agent, "_stops_continue_attempts", 1)))
    except (TypeError, ValueError):
        return 1


def _guard_dir() -> Path:
    return Path(get_hermes_home()) / "logs" / _LOG_DIRNAME


def _record(
    agent: Any, *, stage: str, turn_id: Any, attempt: int, finish_reason: Any,
    content: Any, outcome: Optional[str], message_uid: Any = None,
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "stage": stage,
        "session_id": getattr(agent, "session_id", None),
        "turn_id": turn_id,
        "message_uid": message_uid,
        "attempt": attempt,
        "model": getattr(agent, "model", None),
        "provider": getattr(agent, "provider", None),
        "finish_reason": finish_reason,
        "stop_reason": None,  # provider stop reasons need the call snapshot; not armed here
        "response_tail": str(content or "")[-_TAIL_CHARS:],
        "outcome": outcome,
    }


def append_evidence(record: dict[str, Any]) -> Optional[Path]:
    """Append one JSONL evidence record to the guard's evidence file.

    Best effort: a failure logs a WARNING and returns None — evidence must never
    break the turn or delay the continuation. Same directory and field style as
    the cron guard's captures.
    """
    try:
        directory = _guard_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / _EVIDENCE_FILENAME
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return path
    except Exception:
        logger.warning("interactive stop guard: evidence write failed", exc_info=True)
        return None


def interactive_colon_stop_gate(agent: Any, final_msg: dict[str, Any], final_response: Any) -> Optional[str]:
    """The turn's interactive premature-stop gate; the nudge to append, or None.

    Called from the stop-gate ladder for every final text response. Arms the
    per-turn pending record (the caller reports the appended row index via
    :func:`mark_nudge_appended`) and writes the ``fired`` evidence BEFORE the
    nudge is appended — the cron guard's evidence-before-bounce posture. Every
    step is resilient: any surprise degrades to None (deliver as-is).
    """
    try:
        if not bool(getattr(agent, "_stops_interactive_guard", False)):
            return None
        if getattr(agent, "_interactive_stop_nudges", 0) >= max_attempts(agent):
            return None  # cap spent this turn: a further colon-stop passes through
        if str(getattr(agent, "platform", "") or "") == "cron":
            return None  # bare cron lanes stay on the cron guard
        # Zero tool calls is guaranteed by the text-final dispatch; the row is the truth.
        if not colon_stop_needs_continuation(
                final_msg.get("finish_reason"), final_msg.get("tool_calls"), final_response):
            return None
        # Mint the row's uid BEFORE any state mutation: a hostile row degrades to
        # no-continuation with counter and pending untouched.
        message_uid = stamp_message_uid(final_msg)
        attempt = getattr(agent, "_interactive_stop_nudges", 0) + 1
        agent._interactive_stop_nudges = attempt
        agent._interactive_guard_pending = {
            "turn_id": getattr(agent, "_current_turn_id", "") or "",
            "attempt": attempt,
            "message_uid": message_uid,
            "nudge_index": None,  # filled by mark_nudge_appended once the rows are appended
        }
        record = _record(
            agent, stage="fired", turn_id=agent._interactive_guard_pending["turn_id"],
            attempt=attempt, finish_reason=final_msg.get("finish_reason"),
            content=final_response, outcome=None, message_uid=message_uid)
        try:
            append_evidence(record)
        except Exception:
            logger.debug("interactive stop guard: fired-record write failed", exc_info=True)
        logger.info(
            "Interactive stop guard: turn ending on a colon-stop with no tool calls — "
            "appending one continuation nudge (%d/%d)", attempt, max_attempts(agent))
        return CONTINUE_NUDGE
    except Exception:
        logger.debug("interactive stop guard: gate degraded to no-continuation", exc_info=True)
        return None


def mark_nudge_appended(agent: Any, nudge_index: int) -> None:
    """Record where the continuation begins (the row index right after the nudge).

    Index staleness is accepted on purpose: rows may shift between mark and
    resolve (compaction, scaffolding drop), so ``resolve_pending`` slices from
    the marked index and treats a shifted/emptied window as "no tool work" —
    never an error. Do not tighten this into an exact-row match.
    """
    pending = getattr(agent, "_interactive_guard_pending", None)
    if isinstance(pending, dict) and pending.get("nudge_index") is None:
        pending["nudge_index"] = nudge_index


def resolve_pending(agent: Any, messages: Any, *, finish_reason: Any, content: Any) -> None:
    """Persist the ``resolved`` evidence record once a fired continuation resolves.

    The outcome is ``tool_call`` when any tool/assistant-tool row was appended after
    the nudge, else ``text`` (including the pass-through second colon-stop). Best
    effort; a no-op without a pending fire (or when the continuation's row index was
    never marked — the fired record stays unresolved rather than mis-scoped).
    """
    pending = getattr(agent, "_interactive_guard_pending", None)
    if not isinstance(pending, dict) or not isinstance(pending.get("nudge_index"), int):
        return
    agent._interactive_guard_pending = None
    try:
        nudge_index = pending["nudge_index"]
        rows = list(messages or ())[nudge_index:]
        produced_tool_work = any(
            isinstance(row, dict) and (row.get("role") == "tool" or row.get("tool_calls"))
            for row in rows
        )
        append_evidence(_record(
            agent, stage="resolved", turn_id=pending.get("turn_id"),
            attempt=pending.get("attempt"), finish_reason=finish_reason,
            content=content, outcome="tool_call" if produced_tool_work else "text",
            message_uid=pending.get("message_uid")))
    except Exception:
        logger.debug("interactive stop guard: resolution record failed", exc_info=True)
