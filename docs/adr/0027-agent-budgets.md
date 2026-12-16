# 0027. One question's budget for the agent: soft stop, hard cap, recursion limit

- **Status:** Accepted (part 1 of M7.3; checkpointing and `interrupt()` come in part 2)
- **Date:** 2026-12-16
- **Builds on:** [ADR-0019](0019-agent-for-complex-questions.md)

## Context
The blueprint's failure cases for an agent are infinite rewrite loops, graders that always say "insufficient" and cost explosion. M7.2 already bounds searches (`agent_max_tool_calls`) and rewrite rounds (`agent_max_rewrites`), but nothing bounds the model calls, tokens, estimated cost or time of one question, and the daily caps (`UsageLimitError`) stop a whole day, not one runaway question. Checked with Context7 on 2026-12-16: LangGraph raises `GraphRecursionError` when `recursion_limit` (config of `invoke`) is passed.

## Decision
- **Four limits per question** (`agents/budget.py`): `agent_max_llm_calls` (10), `agent_max_tokens` (60,000, input plus output), `agent_max_cost_usd` (0.10) and `agent_timeout_seconds` (90), and `agent_recursion_limit` (25) for graph steps (the longest normal path, with 3 rewrite rounds, is about 14).
- **Two thresholds.** Exploring (another rewrite round) stops when any limit reaches 70% of its value, and the grader node records which in `budget_stop`; the answer then uses the remaining 30%. Separately, every model call goes through `Meter`, which raises `AgentBudgetExceededError(limit)` before a call that would start at or past a limit (the hard cap), and every search checks the clock. So an agent never spends past a limit, and it normally still gets to answer.
- **Failing loudly.** `AgentBudgetExceededError` (and a `GraphRecursionError`, converted to `limit="steps"`) is logged with the limit's name only and reaches the API as HTTP 422 `agent_budget_exceeded` ("try asking its parts one at a time"). It is not a `UsageLimitError`: that means "nothing works until tomorrow", this means "this question is too big".
- **Spend already made is still recorded**: the usage ledger writes at each model call, not at the end.

## Alternatives considered
- **Fall back to single-pass when the budget is exceeded**: spends beyond the cap and hides that the agent failed.
- **One limit (cost only)**: tokens and time catch loops with cheap calls; calls bound the number of round trips.
- **Interrupting a model call at the deadline**: the SDK's own interactive timeout (20 s) already bounds each call; the wall-clock limit is checked between calls and searches.

## Consequences
- With the defaults a worst-case question makes at most 10 model calls and costs at most about $0.10.
- The evaluation runner records an over-budget question as a failed item, not a stopped run (M7.4 groundwork): no answer (`abstain_reason` "budget_exceeded"), retrieval counted as a miss, the tokens and cost spent before it stopped, `budget_exceeded` in the row, and a count in the summary's `answers`. An unanswerable item that ran out of budget is not credited as a correct abstention (it leaves `unanswerable_abstained`). A recursion-limit failure records no usage (the state is lost).
- The defaults are untested against real Gemini (token counts per call, cost per call); M7.4's run shows how often questions stop early (`budget_stop` is in the logs).

## Revisit when
- The multi-hop run shows many `budget_stop` or 422 outcomes: raise the limits or shorten the prompts.
