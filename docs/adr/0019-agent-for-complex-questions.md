# 0019. A LangGraph agent for comparison and multi-hop questions, behind a keyword router

- **Status:** Accepted (the agent stays off until its evaluation run; see "Revisit when")
- **Date:** 2026-12-16
- **Builds on:** [ADR-0014](0014-authorization-prefilter-and-row-level-security.md) (authorization before retrieval)

## Context
P7: single-pass RAG searches once with the whole question. A comparison ("how much longer is a Senate term than a House term?") needs both facts in the context, and a multi-hop question ("the term of the members who must be thirty") needs a first fact to know what to search for the second. The blueprint asks for a LangGraph graph (`decompose → retrieve → grade evidence → rewrite and retry → synthesize → validate citations`) with injected node functions, a router so simple questions keep the single-pass pipeline, and strict bounds. Checked with Context7 on 2026-12-16: LangGraph 1.3.3 `StateGraph`, conditional edges, `recursion_limit`.

## Decision
- **`src/ragops/agents/`**: `state.py` (a `TypedDict`; usage counters are added up by reducers), `nodes.py` (each `make_*` takes its parts and returns the node), `graph.py` (`build_agent_graph(settings, search, generate_json, answer)`), `router.py`.
- **Nodes:**
  - *decompose*: one JSON call; at most `agent_max_sub_questions` sub-questions, cleaned; the question itself when nothing usable comes back.
  - *retrieve*: each pending sub-question's query through `search`, the service's retrieval **bound to the caller's resolved `SearchScope`**; at most `agent_max_tool_calls` searches. The agent has no other way to reach documents.
  - *grade*: a sub-question whose best passage is under `min_similarity_to_answer` stays pending without a call; otherwise one JSON call reads its best 3 passages and the facts already found for the other sub-questions, says whether it is answered and may suggest the next query. That suggestion is how the second hop of a multi-hop question names what the first hop found.
  - *rewrite*: the grader's suggestion, or a search-query rewrite; at most `agent_max_rewrites` rounds.
  - *synthesize*: the single-pass answer step (`answer_question`: context budget, abstention, citation validation) on the sub-questions' results merged by taking turns, so each side of a comparison reaches the context.
  - *validate*: every citation must be a chunk the agent's searches returned (else an error), and answered sub-questions the answer doesn't cite are counted (`uncited`, logged).
- **Router** (`agent_mode`: `off` by default, `auto`, `always`): a free keyword check (comparison words, a second question joined by "and", an indirect subject such as "the official who must"). On the golden sets: all 9 multi-hop items go to the agent, and 13 of the 15 factoid, numeric, table and unanswerable items of `golden_v1` stay single-pass.
- **Service**: `ask_with_details` picks the route after resolving the scope; the answer carries the agent's whole usage (every call's tokens and cost); traces record `route`; evaluation gets every chunk the agent found as its retrieved list.
- **No LLM router, no tool-calling model**: the graph's order is fixed, so the model can't choose to search more or call something else.

## Alternatives considered
- **A tool-calling ReAct agent**: more flexible, but the model decides how many searches to run; bounds and tests are harder, and this question set needs only two hops.
- **An LLM router**: a call per question, including the simple ones the router exists to keep cheap.
- **Grading every sub-question with the model**: the similarity gate skips calls that would only say "no".
- **Plain Python loop instead of LangGraph**: as small for M7.2, but M7.3's checkpointing, resume and `interrupt()` come with LangGraph.

## Consequences
- A routed question costs about 2–3 more LLM calls and 1–4 more query embeddings than single-pass, and takes longer.
- Simple questions are unaffected unless the router misreads them (2 of 15 in `golden_v1`; both ask for two values, so the agent is harmless there).
- The canary suite runs on an `agent` path whose sub-questions and suggested queries are the forbidden texts: nothing leaks.
- M7.3 adds the cost, token and time budgets, the recursion limit, checkpointing and `interrupt()` for ambiguous questions.

## Revisit when
- The multi-hop run (`multihop-agent` against `multihop-single-pass`) shows no gain beyond the confidence interval: document the negative result and leave `agent_mode` off.
- The `agent-auto-dev` run regresses on the dev split: tighten the router.
