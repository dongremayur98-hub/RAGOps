"""Sends concurrent chat requests to a running RAGOps API and reports latency and errors.

It SPENDS Gemini quota: each request is one question embedding and at most one LLM call, so
it refuses to run without --yes-spend. Run from the repo root, with the API up
(uv run python -m ragops.api) and the password in the environment, never on the command line:

    RAGOPS_LOAD_TEST_PASSWORD=... uv run python scripts/load_test.py \
        --email admin@example.com --question "How much leave do I get?" --yes-spend

Requests refused by the rate limit (429 rate_limited) are counted apart from real errors: the
default chat limit is 20 a minute per user, so a bigger run needs a raised limit or waits.
Exit status 1 when any request failed for another reason.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from ragops.api_client import ApiError, ClientSettings, RagOpsClient
from ragops.evaluation.retrieval_metrics import percentile

MAX_REQUESTS = 200  # a hard ceiling, so a typo cannot run up the bill


# One chat. Returns (seconds, outcome): "ok", "rate_limited", or "error: <code>". The client
# is logged in once and shared: its HTTP client is safe to use from several threads.
def one_request(client: RagOpsClient, question: str) -> tuple[float, str]:
    started = time.perf_counter()
    try:
        client.chat(question)
        outcome = "ok"
    except ApiError as error:
        outcome = "rate_limited" if error.code == "rate_limited" else f"error: {error.code}"
    except Exception as error:  # network failure, timeout
        outcome = f"error: {type(error).__name__}"
    return time.perf_counter() - started, outcome


# Counts by outcome, and p50, p95 and max seconds of the requests that succeeded.
def summarize(results: list[tuple[float, str]]) -> dict:
    counts = {}
    for _seconds, outcome in results:
        counts[outcome] = counts.get(outcome, 0) + 1
    ok_seconds = [seconds for seconds, outcome in results if outcome == "ok"]
    summary = {"requests": len(results), "outcomes": counts}
    if ok_seconds:
        summary.update(
            p50=round(percentile(ok_seconds, 0.5), 3),
            p95=round(percentile(ok_seconds, 0.95), 3),
            max=round(max(ok_seconds), 3),
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Load-test a running RAGOps API.")
    parser.add_argument("--email", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--yes-spend", action="store_true", help="I accept this spends quota")
    arguments = parser.parse_args()

    password = os.environ.get("RAGOPS_LOAD_TEST_PASSWORD")
    if not password:
        print("Set RAGOPS_LOAD_TEST_PASSWORD in the environment.", file=sys.stderr)
        return 2
    if not arguments.yes_spend:
        print("This spends Gemini quota; add --yes-spend to run it.", file=sys.stderr)
        return 2
    if not 1 <= arguments.requests <= MAX_REQUESTS:
        print(f"--requests must be between 1 and {MAX_REQUESTS}.", file=sys.stderr)
        return 2

    client = RagOpsClient(ClientSettings().api_url)
    client.login(arguments.email, password)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=arguments.concurrency) as pool:
        results = list(
            pool.map(
                lambda _number: one_request(client, arguments.question), range(arguments.requests)
            )
        )
    summary = summarize(results)
    summary["wall_seconds"] = round(time.perf_counter() - started, 1)
    print(summary)

    failed = [outcome for outcome in summary["outcomes"] if outcome.startswith("error")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
