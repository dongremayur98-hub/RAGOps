# 0007. Streamlit as the UI through Phase 7

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
RAGOps is a backend and retrieval project first. The UI must let a user upload documents, ask questions, see citations and inspect what was retrieved, without pulling focus or time away from the backend.

## Decision
Use **Streamlit** through Phase 7:
- **Phases 1–3:** Streamlit calls `RagService` directly.
- **Phase 4 onward:** Streamlit becomes a client of the FastAPI API (over httpx).

The UI holds no business logic, and it renders model output as **plain text** (no HTML, no markdown images), which blocks data exfiltration through image URLs.

## Alternatives considered
- **Plain HTML and JavaScript** (as in an earlier project): more UI code to write for the same result.
- **Next.js or another dedicated frontend:** the right tool for a product UI, but a large detour at this stage.

## Consequences
- **Easier:** a working UI in pure Python with very little code; focus stays on RAG and the backend.
- **Harder:** Streamlit reruns the script on every interaction, so ingestion must be triggered by a button and guarded with `session_state`; limited control over layout and streaming at scale.

## Revisit when
RAGOps needs multi-user production UX, a PDF viewer with highlighted citations, streaming at scale, or custom authentication flows. Because the UI calls the API from Phase 4, a new frontend can be added without backend changes.
