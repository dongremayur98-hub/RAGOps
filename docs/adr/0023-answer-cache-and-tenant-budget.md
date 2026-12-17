# 0023. An exact-match answer cache and a per-tenant daily budget

- **Status:** Accepted (the cache stays off until an evaluation run and a load test show it helps)
- **Date:** 2026-12-16
- **Builds on:** [ADR-0014](0014-authorization-prefilter-and-row-level-security.md) (authorization before retrieval), [ADR-0015](0015-audit-log-and-rate-limits.md)

## Context
M8.3 asks for an answer cache and a per-tenant daily budget. Until now the daily budget (`daily_budget_usd`) and the call caps were global, because the usage ledger had no tenant column, so one tenant could use up everybody's budget. The blueprint's cache key is (tenant, ACL-set hash, normalized question, index version, config hash), in-process while there is one replica, and it calls a semantic cache risky (false hits at threshold 0.65).

## Decision
- **Answer cache** (`answer_cache.py`): exact match only, in this process's memory, a least-recently-used map with a time limit (`answer_cache_entries`, 0 = off, the default; `answer_cache_ttl_seconds`).
- **The key** is a SHA-256 of: the tenant id; every document the caller may read with its current version id (this is the ACL set and the index version in one: a new upload, a new version, a deletion or a changed permission changes the key); the question lowercased with spacing collapsed; and a fingerprint of the answer-changing settings (a reviewed list, `ANSWER_AFFECTING_SETTINGS`) and the prompt versions.
- **What is cached:** only an answered question (`answer_found`), and only a first-turn question: a follow-up depends on its conversation. An abstention is asked again, since it costs one embedding and no generation.
- **A hit** skips retrieval and generation but is still traced (route `cache`), audited (`query`) and checked by the injection report, and gets a fresh trace id; its tokens and cost are 0, because nothing was spent.
- **Per-tenant budget:** the ledger gains a `tenant_id` column (an old file is migrated on open; its old rows count for no tenant). Every recorded call carries the current tenant scope. `tenant_daily_budget_usd` (unset = off) stops a tenant's calls once its own spend today reaches it (`TenantBudgetExceededError`, a `UsageLimitError`, shown as "Daily limit reached"). The global budget still applies to everyone together.

## Alternatives considered
- **A semantic cache:** a near-duplicate question can have a different answer; only with evaluation proof, and not now.
- **A shared cache (Postgres or Redis):** needed only with two or more replicas.
- **Keying by the ACL's text hash and an index counter:** the readable (document, version) pairs say the same thing in one value and need no counter to keep in step across processes (a worker in another process changes the versions, not a counter).
- **Caching abstentions:** a weak answer kept for an hour hides a document uploaded since only if the key ignored versions; it does not, but there is little to save.

## Consequences
- Easier: a repeated question costs nothing and answers in milliseconds; one tenant cannot spend another's budget.
- Harder: a cached answer holds source text in this process's memory until it expires or is pushed out; a purged document's text can stay there for up to the time limit (the key changes, so it is never served, but it is not erased). A restart clears it.
- A rating of a cached answer attaches to that answer's new trace id, like any other.

## Revisit when
There are several API replicas (move the cache to Postgres or Redis), when the hit rate on real traffic is known, or if secure deletion must also empty memory (evict on purge).

## Update: reserve before the call (repo audit, finding 3)
The first version checked the budgets and call caps, sent the request, and recorded the usage afterwards. Requests arriving together all passed the same check, so a cap was overshot by as many calls as ran in parallel. The ledger now holds a place first: `UsageLedger.reserve` checks the limits and writes a pending row with a worst-case cost estimate in one locked step (`BEGIN IMMEDIATE`, so it also holds across processes sharing the file). `settle` swaps in the real tokens and cost; `release` removes a reservation whose call failed before it was billed. Pending rows count in spend and call counts, and one older than an hour is ignored (its process died). A limit is still "reached" when the total is at or above it, so the last call may cross it, as before. Embedding and generation calls both reserve.
