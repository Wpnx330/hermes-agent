"""Raw tool-call stream tap for the chat-completions delta path (default OFF).

Diagnostic record for the first-of-batch empty name/id problem: in every captured
parallel tool-call failure (``logs/tool_call_failures.jsonl``, stage
``mixed_reject``) the FIRST call reaches validation with ``name: ""`` and
``call_id: ""`` but fully intact arguments, while raw replays of the provider wire
always carried clean names — so the loss, if real, happens between the provider's
SSE frames and the assembled message. This tap records the verbatim tool-call delta
fields at the relay feed site (``agent/chat_completion_helpers_relay.py``), before
``_ToolCallAccumulator`` merges them, so the assembled message can be diffed against
what each frame actually delivered.

Gate: active only when env ``HERMES_TOOL_CALL_TAP`` is truthy (shared truthy set);
checked per call, never cached at import. When unset/empty there is zero I/O and
zero behavior change. Records append as JSONL to
``<hermes_home>/logs/tool_call_stream_tap.jsonl`` — one line per tool-call-bearing
delta. Fields are capped previews (``args_head`` keeps only the first 80 chars;
``args_len`` carries the true size), NOT full argument dumps; arguments may embed
secrets, so the directory is 0700 and the file 0600. Writes are best effort: any
failure is DEBUG-logged and the stream continues untouched.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from hermes_dir_acl import make_user_dir
from utils import env_var_enabled

logger = logging.getLogger(__name__)

_TAP_ENV_VAR = "HERMES_TOOL_CALL_TAP"
_TAP_FILENAME = "tool_call_stream_tap.jsonl"
_TAP_ROTATE_BYTES = 64 * 1024 * 1024
_ARGS_HEAD_CHARS = 80  # preview cap only — args_len carries the true size, never a full dump
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _delta_field(frame: Any, name: str) -> Any:
    """Read ``name`` off a delta frame that may be a dict (relay chunks) or an
    attribute view (SDK objects / ``_tool_call_delta_view`` namespaces)."""
    if isinstance(frame, dict):
        return frame.get(name)
    return getattr(frame, name, None)


def tap_tool_call_delta(session_tag: str, tc_delta_view: Any) -> None:
    """Record one tool-call-bearing delta frame verbatim (capped-field previews).

    Strictly observational: never raises and never touches the accumulator. A no-op
    unless ``HERMES_TOOL_CALL_TAP`` is truthy — checked here, once per call.
    ``finish_reason`` is recorded only when the delta frame itself carries it (some
    gateways attach it to the final delta); absent means the key is left off.
    """
    try:
        if not env_var_enabled(_TAP_ENV_VAR):
            return
        function = _delta_field(tc_delta_view, "function")
        args = _delta_field(function, "arguments")
        args_text = args if isinstance(args, str) else ("" if args is None else str(args))
        record: dict[str, Any] = {
            "ts_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "session_tag": session_tag,
            "index": _delta_field(tc_delta_view, "index"),
            "id": _delta_field(tc_delta_view, "id"),
            "name_chunk": _delta_field(function, "name"),
            "args_len": len(args_text),
            "args_head": args_text[:_ARGS_HEAD_CHARS],
        }
        finish_reason = _delta_field(tc_delta_view, "finish_reason")
        if finish_reason is not None:
            record["finish_reason"] = finish_reason
        _append_tap_record(record)
    except Exception:
        logger.debug("tool-call stream tap: capture failed", exc_info=True)


def _append_tap_record(record: dict[str, Any]) -> Optional[Path]:
    """Append one JSONL record to ``<hermes_home>/logs/tool_call_stream_tap.jsonl``.

    Best effort: a failure logs at DEBUG and returns None — the tap must never break
    the stream. Rotates to ``tool_call_stream_tap.jsonl.1`` past 64 MiB; the directory
    is 0700 and the file 0600 because argument previews may embed secrets
    (POSIX-enforced: the mode is also chmod-applied when the directory pre-exists
    looser; on platforms without ``O_NOFOLLOW``/``fchmod`` those protections degrade
    silently).
    """
    try:
        directory = Path(get_hermes_home()) / "logs"
        make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o700)  # enforce even when the dir pre-exists looser
        except OSError:
            logger.debug("tool-call stream tap: could not enforce 0700 on %s", directory, exc_info=True)
        path = directory / _TAP_FILENAME
        try:
            oversized = path.stat().st_size > _TAP_ROTATE_BYTES
        except OSError:
            oversized = False  # missing/unreadable file: just append
        if oversized:
            os.replace(path, path.with_name(_TAP_FILENAME + ".1"))
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _O_NOFOLLOW, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            payload = memoryview((json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
            while payload:  # write-all: os.write may short-write and corrupt the JSONL line
                payload = payload[os.write(fd, payload):]
            os.fsync(fd)
        finally:
            os.close(fd)
        return path
    except Exception:
        logger.debug("tool-call stream tap: record write failed", exc_info=True)
        return None
