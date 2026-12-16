"""What one agent question may spend (M7.3): model calls, tokens, estimated cost and time.

Two thresholds, because an agent that runs out of money before it can answer is useless:
- Exploring (more searches and rewrite rounds) stops at EXPLORE_FRACTION of any limit, so the
  rest is kept for the answer.
- A model call that would start at or past a limit raises AgentBudgetExceededError. That is
  the hard cap: it fails loudly, like the daily caps, and never quietly overspends.
Searches are bounded separately (agent_max_tool_calls) and LangGraph's recursion limit bounds
the number of graph steps, so a loop that never changes the state still ends.
"""

import time
from collections.abc import Callable

from ragops.config import Settings

# Exploring stops at this share of a limit; the answer step uses what is left.
EXPLORE_FRACTION = 0.7


class AgentBudgetExceededError(RuntimeError):
    """One question used up the agent's budget. `limit` names which: llm_calls, tokens,
    cost or time. This is per question, unlike the daily caps (UsageLimitError)."""

    def __init__(self, limit: str, input_tokens: int = 0, output_tokens: int = 0, cost_usd=0.0):
        super().__init__(f"the agent's {limit} budget for one question is used up")
        self.limit = limit
        # What the question had used when it stopped (0 when unknown), for evaluation rows.
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cost_usd = cost_usd


class AgentBudget:
    """The limits for one question, and the clock that started when it began."""

    def __init__(self, settings: Settings, clock: Callable[[], float] = time.monotonic):
        self.limits = {
            "llm_calls": settings.agent_max_llm_calls,
            "tokens": settings.agent_max_tokens,
            "cost": settings.agent_max_cost_usd,
            "time": settings.agent_timeout_seconds,
        }
        self.clock = clock
        self.started = clock()

    # What the question has used so far, from the graph state's counters (a node's own
    # unreported usage is added by the caller).
    def spent(self, state: dict, extra_calls=0, extra_tokens=0, extra_cost=0.0) -> dict:
        tokens = state.get("input_tokens", 0) + state.get("output_tokens", 0)
        return {
            "llm_calls": state.get("llm_calls", 0) + extra_calls,
            "tokens": tokens + extra_tokens,
            "cost": state.get("cost_usd", 0.0) + extra_cost,
            "time": self.clock() - self.started,
        }

    # The first limit whose use has reached `fraction` of it, or None.
    def reached(self, spent: dict, fraction: float) -> str | None:
        for name, limit in self.limits.items():
            if spent[name] >= limit * fraction:
                return name
        return None

    # Which limit says "stop exploring and answer", or None.
    def stop_exploring(self, state: dict) -> str | None:
        return self.reached(self.spent(state), EXPLORE_FRACTION)

    # Raises before a model call that would start past a limit.
    def check_before_call(
        self, state: dict, extra_calls: int, extra_input: int, extra_output: int, extra_cost
    ):
        spent = self.spent(state, extra_calls, extra_input + extra_output, extra_cost)
        limit = self.reached(spent, 1.0)
        if limit:
            raise AgentBudgetExceededError(
                limit,
                state.get("input_tokens", 0) + extra_input,
                state.get("output_tokens", 0) + extra_output,
                spent["cost"],
            )

    # Raises when the time is up (the searches check it; they make no model calls).
    def check_time(self):
        if self.clock() - self.started >= self.limits["time"]:
            raise AgentBudgetExceededError("time")
