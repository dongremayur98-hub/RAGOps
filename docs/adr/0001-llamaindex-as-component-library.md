# 0001. LlamaIndex as a component library, not a framework

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
RAGOps needs sentence-aware, token-sized chunking (Phase 1) and BM25 keyword retrieval (Phase 3). Writing these well from scratch is real work. Frameworks offer them, but they also want to own orchestration, LLM calls and storage.

Dependency pins checked on PyPI on 2026-12-15 showed that LlamaIndex's Gemini integrations require `google-genai<3` and some of its Postgres integrations `sqlalchemy<2.1`. Both conflict with the current versions RAGOps uses.

RAGOps' security and cost controls (authorization before retrieval, citation validation, cost caps) must stay visible in our own code, not inside a framework.

## Decision
Use LlamaIndex only as a **component library**:
- node parsers for chunking (`SentenceSplitter` in Phase 1, more strategies in Phase 3)
- `BM25Retriever` for keyword search (Phase 3)
- optionally `HierarchicalNodeParser` for parent-child retrieval

Retrieval orchestration, fusion, prompts, generation and citations are our own plain Python. Gemini is called directly through `google-genai`.

LlamaIndex objects (`Document`, `TextNode`, `NodeWithScore`) never leave `ingestion/chunking.py` and `retrieval/keyword.py`. Everything else uses RAGOps' own `Chunk` and `RetrievedChunk` dataclasses.

## Alternatives considered
- **LlamaIndex as the full framework** (query engines, Gemini wrappers): blocked by the `google-genai<3` pin, and it hides the paths where security and cost are enforced.
- **LangChain:** the same framework-ownership problem, a larger dependency tree, and no advantage for chunking or BM25.
- **No framework:** rewriting sentence-aware splitting and BM25 is effort with no learning or quality payoff.
- **`QueryFusionRetriever` for hybrid search:** its multi-query mode needs a LlamaIndex LLM (blocked by the pin), and fusion must stay inside the authorized retrieval path. Reciprocal Rank Fusion is about 10 lines of our own code.

## Consequences
- **Easier:** reuse of proven chunking and BM25 algorithms; a small, readable dependency surface; the rest of the code is framework-free and testable with plain fakes.
- **Harder:** about 100 more lines of orchestration code to own and test.
- **Learning value:** high, because we build what frameworks usually hide.

## Revisit when
LlamaIndex's Gemini packages support `google-genai` 3.x and a framework feature would clearly beat our own code on the evaluation set.
