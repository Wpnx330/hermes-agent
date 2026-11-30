# TASK: Cron premature-stop guard — bounce incomplete final responses once

## Context (proven bug, 2026-11-30)
GLM-5.3-Flash cron runs sometimes fire a stop token right after an "announcement" line,
mid-report. Example final response actually delivered to Discord:

    Selftest reran clean after the reap: ... Selftest journey = PASS, matching every clean wake.

    Step 2 — the critical check: the drive-c52 opening boot (tests the open front-end regression):

The harness logs `Turn ended: reason=text_response(finish_reason=stop)` and delivers the
interim announcement as the final report. Root pattern: model emits a stop token after an
announcement-ending line ("Let me...", "Step 2 - ...:", "Now composing the report.").

Mitigation already shipped: 29 cron prompts now carry a "COMPLETION LAW (anti-truncation)"
paragraph requiring every final response to end with the literal line `=== END OF REPORT ===`
(or be exactly `[SILENT]`).

## What to build
A **delivery-time completeness guard** in the cron run path only (NOT interactive chats):

1. **Detection (pure function, unit-testable):** given (final_response_text, job_prompt),
   return True when ALL hold:
   - job_prompt contains the substring `COMPLETION LAW (anti-truncation)`
   - final_response_text is non-empty, not exactly `[SILENT]` (after strip), and does NOT
     contain `=== END OF REPORT ===`
   - Keep the token strings as named constants so prompt law and guard cannot drift.

2. **Bounce (max ONE):** when detection fires after the agent's turn ends with a text
   response, append one user nudge to the running conversation:
   `Your last message was an incomplete announcement: it did not end with the required "=== END OF REPORT ===" line. Complete the remaining work and deliver the full final report, ending with that exact line.`
   Then let the loop continue. If the SECOND final response still lacks the marker,
   deliver it as-is — never bounce twice, never fail the run, never raise.

2b. **Evidence capture (every detection hit, BEFORE the bounce/continue):** when the guard
   fires, persist evidence first, then bounce:
   - Directory `~/.hermes/logs/stop_guard/` (created on demand).
   - One JSON capture `<UTC-timestamp>-<job_id>-attempt<N>.json` with: ISO8601 UTC timestamp,
     job_id, model + provider/base_url as configured for the run, request_id (response id if
     the client exposes one, else null), finish_reason, stop_reason, the last 300 characters
     of the final response content, the last 300 characters of the reasoning/thinking text
     (empty string when absent), and tool_calls exactly as returned (JSON array, may be empty).
   - Sibling file `<same stem>.request.json` holding the FULL completion request body exactly
     as sent (messages + all sampling params) so the request can be replayed verbatim. The
     body contains no credentials; do not add any.
   - Atomic write (tmp file + os.replace). Capture failure = log a WARNING and proceed with
     the bounce anyway; never fail the run because evidence could not be written.
   - Both passes capture: attempt=1 (bounce) and attempt=2 (second final, delivered as-is).

3. **Integration:** wire into wherever the cron run decides "turn ended with final text"
   (see `agent/conversation_loop.py` — log line `Turn ended: reason=text_response`) and/or
   the cron runner's response handling near the existing repetition-loop guard that emits
   "Model output entered a repetition loop and the stream was cut mid-loop; discarding".
   Choose the single cleanest interception point; do not duplicate checks in both layers.
   Log one INFO line when a bounce happens: `cron premature-stop guard: bounced incomplete final response (job=<job_id>)`.

4. **Constraints:**
   - Jobs whose prompt lacks the law marker are untouched (zero behavior change).
   - `[SILENT]` responses are always final; guard never fires.
   - Guard must be resilient: any exception in detection = no bounce, deliver normally.
   - No changes to delivery format, splitting, or the `[CRON_FAILURE]` path.

## Tests (Gate 2)
pytest, AAA pattern, no network/services. Cover at minimum:
- law present + marker missing -> bounce
- law present + marker present -> no bounce
- law absent -> never bounce (marker missing or not)
- exactly `[SILENT]` -> never bounce
- empty response -> never bounce
- detection exceptions degrade to "no bounce"
- evidence capture: detection hit writes capture JSON + `.request.json` BEFORE the bounce nudge
  is appended (assert order); capture-write failure degrades to WARN + bounce still happens
- capture JSON contains every field listed in 2b (assert each key present, tails <= 300 chars)
Assert the new test count is added to the suite (register files if the suite needs it).

## Report format
Finish with a section titled "Documentation Updates Needed" listing any command/flag/log
behavior changes (even if none). List files changed with one-line reasons.

## Replay fidelity requirement (why .request.json matters)
After the first real capture, the request will be replayed verbatim against the serving
endpoint with `skip_special_tokens: false` and `logprobs: true` to inspect the raw trailing
tokens. The request body must therefore preserve the model name, every message, and all
sampling params exactly as the run used them — no normalization, no trimming.

## Branch
Work on branch `guard/premature-stop`, commit with a descriptive message.
