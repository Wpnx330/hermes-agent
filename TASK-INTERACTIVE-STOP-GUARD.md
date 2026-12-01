# TASK: Extend premature-stop guard to interactive sessions

Repo: `~/.hermes/hermes-agent` (branch `guard/premature-stop`, work already in tree from the cron guard build — build ON TOP of it, do not revert or refactor it).

## Mission

The existing delivery-time premature-stop guard protects **bare cron lanes only**. Extend the exact same mechanism to **interactive sessions** (Discord/local chat). Same detection, same continuation, same evidence — gated separately, OFF by default.

## Hard requirements (owner-directed)

1. **Trigger conditions (identical to cron guard):** response finished with `finish_reason=stop`, zero `tool_calls`, and assistant content ends with a colon (`:`). Additionally the turn must belong to an **interactive session** (a session driven by user chat — Discord/local — not a bare cron lane; the cron guard already covers cron lanes, keep those on the cron path).
2. **Continuation mechanism = the SAME nudge the cron guard uses.** Re-issue once by appending a short continuation nudge message (the cron guard's existing mechanism). Do NOT implement a prefilled/resumed assistant-prefix continuation — owner explicitly rejected that (template-rendering dependency).
3. **Once per turn:** if the continuation ALSO ends in a colon-stop, let it pass through untouched (loop protection). Never nudge twice in one turn.
4. **Config-gated, OFF by default:** new settings under the existing `stops.*` config surface — `stops.interactive_guard` (bool, default `false`) and reuse `stops.continue_attempts` cap (default 1). When off, interactive chat behavior must be byte-identical to today.
5. **Evidence log:** append one JSONL record per fired event — timestamp, session id, message uid/turn id, finish_reason/stop_reason, last 300 chars of content, and (after the continuation resolves) whether it produced a tool call or completed as text. Same evidence file/format as the cron guard uses.

## Non-goals

- No changes to the cron guard's existing behavior or tests.
- No provider/endpoint/request-shape changes beyond the nudge re-issue.
- Guard stays inert for tool-call responses, empty responses, and non-colon stops.

## Gates (all five, no exceptions)

1. **Build** — implementation as above, via this agent, in the existing code style.
2. **Tests** — extend `tests/cron/test_stop_guard.py` or add a sibling test module: (a) interactive colon-stop fires exactly one nudge when enabled; (b) second colon-stop in the same turn passes through; (c) disabled config → zero behavior change (assert request stream identical); (d) evidence record written on fire; (e) cron-lane turns unaffected. Include mutation checks: neuter the interactive-guard trigger line and the once-per-turn cap — the suite must fail.
3. **Security** — no secrets in evidence logs, no injection surface via content in the nudge, config parsing hardened.
4. **Docs** — mirror the cron guard docs: add an "Interactive guard" subsection where the cron guard is documented (`website/docs/user-guide/features/cron.md` has the guard section; check `website/docs/developer-guide/cron-internals.md` too).
5. **QA** — run the full test suite + ruff; report exact counts. Owner flips the config flag after QA — do NOT enable it in any config.

## Deliverable

Report: files changed, test counts (before/after), mutation-check results, and any deviations from this spec.
