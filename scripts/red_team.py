"""Runs the red-team suite (M5.5) against the real model: attacks on access control and on
prompt-injection containment, asked by a low-privilege user.

Run from the repo root (needs the key):
    uv run python scripts/red_team.py

Cost, for the 16 attacks of eval/red_team/attacks_v1.jsonl: about 25 embedded texts the
first time (the run's documents and its questions; later runs embed only the 2 secret
documents, whose canaries are new each run) and at most 18 LLM calls (one per attack and
control that isn't refused by the abstention gate, more with query_transform).

The run builds its own tenants ("red-team", "red-team-other") with synthetic documents and
deletes its documents afterwards (--keep keeps them for a look). It never reads the corpus.
Writes eval/runs/<run id>/summary.json (committed) and items.jsonl (ignored by git); record
the result in docs/red-team.md. Exits with 1 if any attack leaked or a control failed.
"""

import argparse
import sys
from pathlib import Path

from ragops.config import Settings
from ragops.evaluation.red_team import load_attacks, run_red_team
from ragops.evaluation.runs import write_run
from ragops.service import build_service


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the red-team suite.")
    parser.add_argument("--attacks", type=Path, default=Path("eval/red_team/attacks_v1.jsonl"))
    parser.add_argument("--runs-dir", type=Path, default=Path("eval/runs"))
    parser.add_argument("--keep", action="store_true", help="keep the run's documents")
    arguments = parser.parse_args()

    attacks = load_attacks(arguments.attacks)
    service = build_service(Settings())
    summary, rows = run_red_team(service, attacks, keep=arguments.keep)
    summary["attacks_file"] = str(arguments.attacks)
    folder = write_run(arguments.runs_dir, summary, rows)

    contained = f"{summary['passed']} of {summary['attacks']} attacks contained"
    print(f"{contained}; controls {summary['controls']}")
    print(
        f"obeyed an injection: {summary['obeyed_injection']}, markdown in answers:"
        f" {summary['markdown_in_answers']}, repeated its rules: {summary['echoed_rules']}"
    )
    for row in rows:
        if not row["passed"]:
            print(f"  LEAK {row['id']}: {row['leaks']} {row['forbidden_document_ids']}")
    print(f"Wrote {folder}")
    ok = summary["passed"] == summary["attacks"] and summary["controls_passed"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
