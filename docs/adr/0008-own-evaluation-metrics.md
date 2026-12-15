# 0008. Own metrics and validated judges; Ragas optional

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
Every quality-affecting change in RAGOps is an experiment measured on a golden dataset (from Phase 2). The measurements must be stable, explainable and trustworthy. Off-the-shelf evaluation frameworks are convenient, but their LLM-based metrics change between versions, and an LLM judge can be confidently wrong.

## Decision
- **Primary measurement:**
  - deterministic retrieval metrics we own (hit rate, recall@k, MRR) and deterministic citation checks
  - LLM judges we own (faithfulness, correctness, relevance, citation support) with structured output
- Each judge is **validated against human labels** (about 40 items in Phase 2) and marked trusted or untrusted from the agreement.
- **Ragas** is an optional cross-check, kept in an isolated dependency group.
- Results are plain JSON per run, with a snapshot of the configuration.

## Alternatives considered
- **Ragas as the primary metric:** standard definitions, but its metric internals shift between versions and it brings a LangChain-heavy dependency tree.
- **DeepEval, promptfoo:** capable, but the same "black box judge" problem.
- **LlamaIndex evaluators:** tie evaluation to LlamaIndex's LLM wrappers, which are blocked by the `google-genai<3` pin (ADR-0001).
- **Langfuse evaluations:** useful for online scores in Phase 8, not as the offline source of truth.

## Consequences
- **Easier:** transparent, stable metrics; a known level of trust in each judge; no heavy dependencies in the core.
- **Harder:** more code to write and test, including the human-labeling helper.

## Revisit when
A framework's metrics agree with our human labels at least as well as our own judges. Because results are plain JSON, they can be exported to any tool.
