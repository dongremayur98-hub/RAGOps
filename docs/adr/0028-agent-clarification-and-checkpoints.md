# 0028. Asking one clarifying question: `interrupt()` before any retrieval, with a text-free checkpoint

- **Status:** Accepted (the owner chose A on 2026-12-16; built in M7.3 part 2; off by default, see "Implementation notes")
- **Date:** 2026-12-16
- **Builds on:** [ADR-0019](0019-agent-for-complex-questions.md), [ADR-0027](0027-agent-budgets.md), [ADR-0014](0014-authorization-prefilter-and-row-level-security.md), [ADR-0015](0015-audit-log-and-rate-limits.md)

## Context
The blueprint asks for checkpointing (`SqliteSaver` in development, `PostgresSaver` in production, an allow-listed serializer) and `interrupt()` "only for clarifying ambiguous questions", with no approval steps for read-only retrieval. Checked with Context7 on 2026-12-16 (LangGraph 1.3.3, `langgraph-checkpoint` 4.4.0 installed):
- `interrupt(value)` pauses the graph and needs a checkpointer and a `thread_id`; `Command(resume=value)` continues it.
- A checkpoint holds the whole graph state, serialized with msgpack by `JsonPlusSerializer`; `allowed_msgpack_modules=[("module", "Name"), ...]` blocks every other type (exact names, no prefixes). The default only warns about unregistered types.
- The Postgres and SQLite savers create their own tables (`setup()`), with no `tenant_id`, so ADR-0014's Row-Level Security does not cover them.
- A resume value is stored too (in `checkpoint_writes`), unless it is passed in the resume-map form.

What this means here: **a checkpoint of a mid-run agent holds retrieved document text** (`found` is a list of `RetrievedChunk`). Stored outside the documents' permission model, it would be a second copy that survives the document's deletion, a change of permissions or a tenant's removal. The questions below are all about avoiding that while still delivering what the blueprint asks for.

## Decision (proposed)
1. **One pause, placed before any retrieval.** A new `clarify` node sits right after `decompose`. `decompose` already makes one JSON call; its schema gains `clarifying_question` (empty unless the question is ambiguous in a way a search cannot settle, for example "compare the two plans" when the documents hold four). When it is non-empty and `agent_clarification` is on, `clarify` calls `interrupt()` with that question; the user's reply is appended to the question and the graph goes on to `retrieve`. At most one pause per question.
2. **The checkpoint is text-free by construction.** At the pause the state holds the question, the sub-questions and the usage counters, and nothing read from a document. A test asserts it: plant a canary string in a document, force a pause, read every row of the checkpoint tables, and fail if the canary (or any chunk text) is there. Sub-questions are model output derived from the user's question, which the audit and trace rules already treat as sensitive, so the same masking and no-logging rules apply.
3. **Strict serializer.** `JsonPlusSerializer(allowed_msgpack_modules=[])` plus `LANGGRAPH_STRICT_MSGPACK`-equivalent behavior: at the pause the state has only strings, lists and numbers, so nothing beyond LangGraph's built-in safe types is needed. If a later change puts a dataclass into the state before the pause, the load fails loudly, which is the point.
4. **Who owns a pause.** A new table `pending_clarifications` (migration 0009; `tenant_id`, `user_id`, `conversation_id`, `thread_id` (random UUID), `question_hash`, `created_at`, `expires_at`; Row-Level Security like every tenant table). The checkpoint tables are reached only through a `thread_id` that this table hands out for the logged-in user, so the unguessable id plus the ownership check is the access control the saver tables lack. Expiry: `clarification_ttl_minutes` (30). A purge removes expired pauses and their checkpoints; a resumed, answered or abandoned pause is removed in the same step. Deleting a conversation or user removes theirs.
5. **The API flow.** `POST /chat` can answer `200 {"status": "needs_clarification", "clarification": {"id", "question"}}` instead of an answer. The page shows the question; `POST /chat/clarifications/{id}` with `{"reply": "..."}` resumes (the reply gets the question length limit, redaction in logs, rate limits and an audit event like any question) and returns the normal answer. The stored conversation gets the question, the clarifying question and the answer in order, so follow-up history stays right. A second pause is refused (the reply is used as it is).
6. **Savers.** SQLite in development (`data/checkpoints.sqlite3`, a file of its own, never the registry), `PostgresSaver` when `vector_store = "pgvector"` (its tables are created by `setup()` in a deployment step, not by Alembic; the runbook gets the step; the app role needs grants on them: `ragops.db.app_role` prints them). New dependencies: `langgraph-checkpoint-sqlite` and `langgraph-checkpoint-postgres` (psycopg is already installed).
7. **Budgets keep running.** The pause stops the clock: `agent_timeout_seconds` counts active time. The usage counters are in the checkpoint, so the resumed run spends the rest of the same budget, not a fresh one (ADR-0027).
8. **Off by default** (`agent_clarification = false`) until a run shows it helps rather than annoys: how often the agent asks on the multi-hop subset (it should be rare or never there, because those questions are specific), and on a few deliberately vague questions.

## Alternatives considered
- **A. The decision above:** the blueprint's `interrupt()` and savers, with the pause before retrieval so the checkpoint can't hold document text.
- **B. No graph pause at all.** The agent answers with the clarifying question as its message and the user's next message is an ordinary follow-up (the conversation history already carries both). No checkpointer, no new table, no extra endpoint, and nothing to purge. It is the smallest design that gives the user the behavior. It does not deliver checkpointing or `interrupt()`, which the blueprint lists, and "resume after a restart" has nothing to resume. It is the fallback if A proves too heavy for what it buys.
- **C. Checkpoint every step, resume after crashes.** Durable runs make sense for jobs that take minutes; a question takes seconds, and the cost is document text in tables outside row-level security. Rejected.
- **D. `interrupt()` after retrieval, to ask about what was found** ("I found two policies; which one?"). Better questions, but then the checkpoint holds document text. It would need the checkpoint encrypted or a re-run of retrieval on resume (which costs embeddings and still needs the documents to be readable at resume time). Rejected for now; revisit if A's pre-retrieval questions are too weak.

## Consequences
- Tests: the canary scan of the checkpoint tables; resume after a new process (a second `RagService` over the same SQLite file); a reply from another user, another tenant or after the expiry is refused with the usual 404; a purged or deleted-conversation pause cannot resume; the budget carries across the pause; an unknown type in a checkpoint fails to load; a rate-limited or oversized reply is refused before it reaches the graph; the OpenAPI auth walk covers the new route.
- A threat model entry (docs/threat-model.md): "checkpoint tables as a second copy of user text", mitigation: text-free by construction, unguessable and owned thread ids, expiry, purge, scan test.
- One more table and a purge to keep alive; `scripts/restore_check.py` would count the new table; the runbook gains the `setup()` step.
- The Streamlit page needs a pending-question state; one more thing to keep plain text (no HTML).

## Implementation notes (what changed while building)
- **Two graphs instead of one.** The text-free checkpoint is structural, not just placed: `build_agent_graph` returns an `AgentGraph` of a *front* graph (`decompose`, `clarify`; the only one with a checkpointer) and a *back* graph (`retrieve` through `validate`; never checkpointed). The front graph has no node that can see a document, so no later change to the back graph can put text in a checkpoint. After a reply the front graph decomposes again (so the sub-questions use the clarification; the second decompose can't ask) and then the back graph runs from its state.
- **The pause table has no question hash**, and holds ids, the optional conversation and document filter, the checkpoint thread id and the expiry. The question and the user's reply are in the checkpoint (the typed question is kept as `asked`).
- **The stored conversation holds the question as typed and the final answer.** The clarifying question and the reply are not stored as messages (a follow-up's history therefore doesn't include them).
- **The wall-clock limit restarts at the reply**; calls, tokens and cost carry across the pause (they are in the state).
- **Expired pauses are removed on the tenant's next chat or reply, and by the worker**: an idle worker sweeps every tenant once a minute (`purge_all_expired_pauses`), so a tenant that stops chatting does not keep a paused question's text (found by the repo audit). A run that doesn't pause deletes its checkpoint thread at once.
- **A failed reply** (budget, model error) removes the pause; the user asks again.
- **The evaluation runner never pauses**: `ask_with_details` pauses only when `chat` passes a pause target.
- **Not run:** PostgreSQL's saver (tested in CI only), the page against a real browser, and any real Gemini call.

## Questions for the owner (answered 2026-12-16: A; no, the clarifying question reads no documents; defaults accepted)
1. A (pause and resume, as above) or B (a plain follow-up)? I recommend A only if you want to learn LangGraph's persistence and `interrupt()`, which this project is partly for; B is better engineering if only the behavior matters.
2. Should the clarifying question be allowed to read documents at all (alternative D)? I recommend not.
3. TTL of 30 minutes, and one clarification per question: acceptable defaults?

## Revisit when
- A run shows the agent asking on specific questions: tighten the instruction or raise the bar (the model must name what is ambiguous).
- A checkpoint ever needs more than the question and sub-questions: stop and redesign (D), because the text-free property is what makes this safe.
