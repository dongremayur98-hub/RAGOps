"""Compares two evaluation runs with a paired bootstrap 95% confidence interval. No API calls.

    uv run python scripts/compare_runs.py eval/runs/<baseline> eval/runs/<candidate>
    uv run python scripts/compare_runs.py eval/runs/<baseline> eval/runs/<candidate> --gate

Run A is the baseline, B the candidate; deltas are B - A. Needs both runs' items.jsonl
(kept locally, ignored by git). --gate exits with status 1 when B's Hit Rate@5 is more than
3 points below A's (the local regression gate, blueprint §8.6).
"""

import argparse
import sys
from pathlib import Path

from ragops.evaluation.compare import (
    comparability_warnings,
    compare_rows,
    format_table,
    load_run,
    regression_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two evaluation runs.")
    parser.add_argument("run_a", type=Path, help="the baseline run folder")
    parser.add_argument("run_b", type=Path, help="the candidate run folder")
    parser.add_argument("--gate", action="store_true", help="fail if hit@5 drops > 3 points")
    arguments = parser.parse_args()

    summary_a, rows_a = load_run(arguments.run_a)
    summary_b, rows_b = load_run(arguments.run_b)
    for warning in comparability_warnings(summary_a, summary_b):
        print(f"warning: {warning}")
    lines = compare_rows(rows_a, rows_b)
    print(f"A = {summary_a['run_id']}\nB = {summary_b['run_id']}\n")
    print(format_table(lines))

    if arguments.gate:
        passed, delta = regression_gate(lines)
        print(f"\nregression gate (hit@5 may drop at most 0.03): delta {delta}")
        if not passed:
            print("FAILED")
            return 1
        print("passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
