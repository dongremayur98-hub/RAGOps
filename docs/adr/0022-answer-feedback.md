# 0022. Answer feedback: a thumbs rating keyed by trace id, no comments, scored in Langfuse

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0021](0021-langfuse-export-allowlist.md) (what is sent to Langfuse)

## Context
M8.2 asks for online scores from user feedback. The blueprint monitors quality as "online feedback plus weekly spot checks". `/chat` already returns each answer's `trace_id`, and each stored assistant message carries it.

## Decision
- **Table `answer_feedback`** (migration 0008, Row-Level Security like the other tenant tables): one row per answer (unique on `message_id`) with the user, a rating of 1 or -1, and two times. Rating again replaces the row.
- **`POST /feedback {trace_id, rating: "up"|"down"}`.** The answer is found by `trace_id` among the caller's own conversations. Another user's answer and an unknown id give the same 404, so ids cannot be probed. The route shares the chat's per-user rate limit.
- **No free-text comment.** The request model refuses unknown fields. A comment is user text that could hold anything, and ADR-0021 promises that no user text goes to Langfuse.
- **Langfuse:** when it is on, the rating is sent as the numeric score `user_feedback` (1 for up, 0 for down) on the answer's trace, next to `latency_seconds` and `answer_found`. A failed send is logged by class name and never loses the stored rating.
- **Streamlit:** a thumbs up and down under each answer; the chosen one is highlighted and clicking the other changes it.

## Alternatives considered
- **Key by message id:** needs the API to return message ids; the trace id is already returned and is what Langfuse needs.
- **Allow a short comment:** useful for debugging, but it is exactly the unreviewed text the allowlist keeps out.
- **A star scale:** more to read, and one tap is the likeliest to be used.

## Consequences
- Easier: a quality signal per answer, joined to cost and latency by trace id, and the local table works with Langfuse off.
- Harder: ratings are not tied to a version of the answer prompt except through the trace's `prompt_version`.
- Deleting a user or a document does not yet remove their feedback rows; they hold ids and a number only.

## Revisit when
Ratings are too sparse to use, or reviewers need to know why an answer was rated down: add a reason from a fixed list, not free text.
