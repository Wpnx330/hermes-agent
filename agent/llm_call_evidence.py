"""Opt-in snapshot of the conversation loop's most recent provider call.

``cron/stop_guard.py`` needs, at delivery time, the request body exactly as sent
plus the response's identity fields (response id, finish/stop reason, tool calls,
reasoning tail) for the call that produced the final response. Those objects are
gone by the time the turn ends, so when a caller arms the agent
(``agent._stop_guard_capture = True``) :func:`note_llm_call_evidence` stores a
small JSON-safe snapshot on ``agent._last_llm_call_evidence`` after every call,
overwriting the previous one — only the most recent call matters.

Unarmed agents (everything but the cron premature-stop guard) pay one
``getattr`` per API call and nothing more. The snapshot is a deep JSON-safe
projection — every dict and sequence is rebuilt recursively down to JSON-safe
leaves — taken immediately after the response returns, which is exactly the
as-sent state: nothing mutates the payload before the next turn appends to the
conversation. :func:`clear_llm_call_evidence` ends the lifecycle: the guard
drops the snapshot when it arms the agent and after each read-and-persist, so a
later read can never mistake a previous attempt's evidence for the current one.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from types import SimpleNamespace
from typing import Any

# Evidence tail length: enough to see the trailing tokens the guard fired on.
TAIL_CHARS = 300

# Transport plumbing, not part of the completion request body (mirrors
# agent/api_request_hooks.py::_api_request_payload_for_hook's exclusions).
_NON_BODY_KWARGS = frozenset({"timeout", "http_client"})

logger = logging.getLogger(__name__)


def _jsonable(value: Any) -> Any:
    """Best-effort JSON-safe projection of a raw SDK object (no truncation)."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    with suppress(Exception):
        if hasattr(value, "model_dump"):
            return _jsonable(value.model_dump())
    with suppress(Exception):
        from dataclasses import asdict, is_dataclass

        if is_dataclass(value):
            return _jsonable(asdict(value))
    with suppress(Exception):
        if isinstance(value, SimpleNamespace):
            return _jsonable(vars(value))
    return str(value)


def _choice(response: Any) -> Any:
    choices = getattr(response, "choices", None)
    if isinstance(choices, list) and choices:
        return choices[0]
    return None


def _message(response: Any) -> Any:
    return getattr(_choice(response), "message", None)


def _reasoning_text(message: Any) -> str:
    for attr in ("reasoning_content", "reasoning"):
        raw = getattr(message, attr, None)
        if isinstance(raw, str) and raw:
            return raw
    model_extra = getattr(message, "model_extra", None)
    if isinstance(model_extra, dict):
        for attr in ("reasoning_content", "reasoning"):
            raw = model_extra.get(attr)
            if isinstance(raw, str) and raw:
                return raw
    return ""


# Auth-shaped headers whose values must never persist to disk with a capture
# (case-insensitive match on the header name).
_AUTH_HEADER_NAMES = frozenset({"authorization", "x-api-key", "cookie", "proxy-authorization"})

# Request kwargs that carry transport header maps.
_HEADER_KWARGS = ("headers", "extra_headers")


def _redact_auth_values(headers: Any) -> Any:
    """Header map with auth-shaped values replaced by ``***``; non-maps untouched."""
    if not isinstance(headers, dict):
        return headers
    return {
        str(name): "***" if str(name).lower() in _AUTH_HEADER_NAMES else _jsonable(value)
        for name, value in headers.items()
    }


def _snapshot_request(api_kwargs: Any) -> dict[str, Any]:
    """The request body as sent: every kwarg except transport plumbing, with the
    message dicts rebuilt so later turn mutations can't drift the copy, and
    auth-shaped header values redacted to ``***`` (captures persist to disk)."""
    body = {
        key: _jsonable(value)
        for key, value in dict(api_kwargs or {}).items()
        if key not in _NON_BODY_KWARGS
    }
    for kwarg in _HEADER_KWARGS:
        if kwarg in body:
            body[kwarg] = _redact_auth_values(body[kwarg])
    return body


def note_llm_call_evidence(agent: Any, api_kwargs: Any, response: Any) -> None:
    """Record the just-completed call on ``agent`` when armed; never raises.

    Called from ``perform_api_call`` right after the response arrives — the
    earliest point where both the as-sent request and the response identity
    exist, and before the turn appends anything to the conversation.
    """
    try:
        if not getattr(agent, "_stop_guard_capture", False):
            return
        message = _message(response)
        tool_calls = getattr(message, "tool_calls", None) or []
        evidence = {
            "model": getattr(response, "model", None) or getattr(agent, "model", None),
            "provider": getattr(agent, "provider", None),
            "base_url": getattr(agent, "base_url", None),
            "request_id": getattr(response, "id", None),
            "finish_reason": getattr(_choice(response), "finish_reason", None),
            "stop_reason": getattr(message, "stop_reason", None),
            "reasoning_tail": _reasoning_text(message)[-TAIL_CHARS:],
            "tool_calls": _jsonable(list(tool_calls)),
            "request": _snapshot_request(api_kwargs),
        }
        agent._last_llm_call_evidence = evidence
    except Exception:
        logger.debug("llm call evidence capture failed", exc_info=True)


def last_llm_call_evidence(agent: Any) -> dict[str, Any]:
    """The recorded snapshot for the agent's most recent call, or ``{}``."""
    evidence = getattr(agent, "_last_llm_call_evidence", None)
    return evidence if isinstance(evidence, dict) else {}


def clear_llm_call_evidence(agent: Any) -> None:
    """Drop any stored snapshot, ending the evidence lifecycle; never raises.

    The guard clears on arming and after each read-and-persist so stale evidence
    from an earlier call or attempt is never re-persisted as current.
    """
    try:
        agent._last_llm_call_evidence = {}
    except Exception:
        logger.debug("llm call evidence clear failed", exc_info=True)
