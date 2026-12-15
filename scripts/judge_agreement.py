"""Compares the judge's verdicts in a judged run with human labels. No API calls.

    uv run python scripts/judge_agreement.py --run eval/runs/<judged run>

Writes eval/reports/judge-agreement.md (commit it) and prints it. A judge metric is trusted
only with at least 40 labels and accuracy >= 0.8 or Cohen's kappa >= 0.6.
"""

import argparse
import json
import sys
from pathlib import Path

from ragops.evaluation.labeling import agreement_report, format_report, load_labels
from ragops.evaluation.runner import read_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Judge agreement with human labels.")
    parser.add_argument("--run", type=Path, required=True, help="a judged run folder")
    parser.add_argument("--labels", type=Path, default=Path("eval/labels/judge_labels.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/reports/judge-agreement.md"))
    arguments = parser.parse_args()

    config = json.loads((arguments.run / "config.json").read_text())
    report = agreement_report(
        read_rows(arguments.run / "items.jsonl"), load_labels(arguments.labels)
    )
    judges = json.loads((arguments.run / "summary.json").read_text()).get("judges", {})
    text = format_report(
        report,
        arguments.run.name,
        config["settings"]["judge_model"],
        judges.get("prompt_version", "unknown"),
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(text)
    print(text)
    print(f"written to {arguments.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
