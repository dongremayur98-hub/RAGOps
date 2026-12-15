# 0002. LangGraph only in Phase 7, for routed complex questions

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
Agentic RAG (decompose a question, retrieve several times, grade the evidence, retry) can help with multi-hop and comparison questions. It also multiplies latency, cost and failure modes. Most questions are answered well by single-pass retrieval.

Without an evaluation harness (Phase 2) we cannot show an agent helps. Without authorization (Phase 5) every agent tool would need its own retrofitted access checks.

The owner already knows LangGraph's `StateGraph`, `interrupt()` and checkpointers from a previous project.

## Decision
Introduce LangGraph in **Phase 7 only**, after evaluation and security exist, and only behind a router:
- simple questions use the single-pass pipeline
- complex questions go to the graph

Graph nodes call `RagService` functions, never the database directly. Every tool goes through authorized retrieval with the caller's `AccessContext`. Budgets (recursion limit, tool calls, tokens, cost, wall-clock time) are enforced. The agent is adopted only if it beats single-pass RAG on the multi-hop evaluation subset.

## Alternatives considered
- **LangGraph from Phase 1:** complexity before there is any way to measure whether it helps.
- **LlamaIndex Workflows:** a second orchestration framework that duplicates LangGraph.
- **A plain Python loop** (like a corrective-RAG script): fine for one fixed loop, weaker for checkpointing, interrupts and resumable runs.

## Consequences
- **Easier:** single-pass RAG stays simple and fast; the agent's value is proven, not assumed.
- **Harder:** LangGraph pulls in `langchain-core` as a transitive dependency.
- **Operations:** checkpoints are stored in Postgres (`langgraph-checkpoint-postgres`).

## Revisit when
The multi-hop evaluation shows no gain from the agent (keep single-pass only), or a simpler loop matches the graph's quality. Because nodes call service functions, the orchestrator can be swapped without touching retrieval.
