# 0010. A modular monolith, no microservices

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
RAGOps has one developer, a small budget and an 8 GB laptop. It needs clear boundaries (UI, API, service, ingestion, retrieval, generation, evaluation) so that code stays testable and parts can be replaced. It does not need independent deployment or scaling of those parts.

## Decision
A **modular monolith**: one Python package, `ragops`.
- **Phases 1–3:** one process (Streamlit calling `RagService`).
- **Phase 4 onward:** two processes from the same code, an API process and an ingestion worker, sharing one PostgreSQL database.

Module boundaries are enforced by convention and tests:
- business logic never imports Streamlit or FastAPI
- framework objects stay inside their adapter modules (ADR-0001)
- dependencies are passed in as constructor arguments

No microservices, no Kubernetes and no message broker until there is a demonstrated need.

## Alternatives considered
- **Microservices** (separate ingestion, retrieval and generation services): network calls, deployments and failure modes multiply, with nothing gained at this scale.
- **A single script:** fast to start, but untestable and impossible to evolve into a platform.

## Consequences
- **Easier:** simple to debug, test and deploy cheaply; one codebase, one database, one CI pipeline.
- **Harder:** discipline is needed to keep module boundaries clean, since nothing physically prevents a shortcut import.

## Revisit when
Ingestion needs to scale independently of queries, team boundaries appear, or a component needs a different runtime. The module boundaries (see `docs/architecture.md`) make extracting a service possible later.
