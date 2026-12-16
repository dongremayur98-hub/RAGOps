"""The release gate: compares a candidate evaluation run with the baseline. No API calls.

    uv run python scripts/release_gate.py eval/runs/<baseline> eval/runs/<candidate>

Reads only each run's summary.json (committed), so it also runs in GitHub Actions
(.github/workflows/release-gate.yml). Exit status 0 = release allowed, 1 = blocked,
2 = a run folder or its summary.json is missing. See docs/monitoring.md for the checklist.
"""

import argparse
import json
import sys
from pathlib import Path

from ragops.evaluation.release_gate import check_release, gate_passed

# The settings a release record should name, so the deployed configuration is on the record.
CONFIGURATION_FIELDS = (
    "retrieval_strategy",
    "reranker",
    "query_transform",
    "context_expansion",
    "chunker",
    "embedding_model",
)


# Reads <folder>/summary.json, or explains what is missing and exits with status 2.
def read_summary(folder: Path) -> dict:
    path = folder / "summary.json"
    if not path.is_file():
        print(f"No summary.json in {folder} (is the run committed?).", file=sys.stderr)
        raise SystemExit(2)
    return json.loads(path.read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate a release on two evaluation runs.")
    parser.add_argument("baseline", type=Path, help="the run the current release was judged by")
    parser.add_argument("candidate", type=Path, help="the run of the configuration to release")
    arguments = parser.parse_args()

    baseline = read_summary(arguments.baseline)
    candidate = read_summary(arguments.candidate)
    print(f"baseline  {baseline.get('run_id')}\ncandidate {candidate.get('run_id')}\n")
    print("candidate configuration:")
    for field in CONFIGURATION_FIELDS:
        print(f"  {field}: {candidate.get(field)}")
    print()

    checks = check_release(baseline, candidate)
    for check in checks:
        if check.passed:
            status = "ok  "
        else:
            status = "FAIL" if check.blocking else "warn"
        print(f"[{status}] {check.name}: {check.detail}")

    passed = gate_passed(checks)
    print(f"\nRELEASE GATE: {'PASSED' if passed else 'FAILED'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
