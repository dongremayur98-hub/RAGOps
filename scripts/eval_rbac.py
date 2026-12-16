"""RBAC golden items (M5.5): each department's questions asked by each department's persona.
A department's own questions must find their evidence; another department's must retrieve
nothing outside the persona's documents.

Run from the repo root (needs the key):
    uv run python scripts/eval_rbac.py --dataset eval/datasets/golden_v1.jsonl
    uv run python scripts/eval_rbac.py --dataset ... --mode answers   # also asks the model

It first creates the groups hr, legal and finance and a viewer persona in each (in the
default tenant, safe to repeat), and shares every indexed corpus document with its
department's group (eval/corpus_manifest.csv), which the owner may want anyway. Cost:
retrieval mode embeds each distinct question once (cached after earlier runs); answers mode
adds at most one LLM call per case (three cases per answerable item).
Writes eval/runs/<run id>/summary.json (committed) and items.jsonl (ignored by git).
Exits with 1 if any case leaked.
"""

import argparse
import sys
from pathlib import Path

from ragops.config import Settings
from ragops.evaluation.corpus import load_manifest
from ragops.evaluation.golden import load_golden_items
from ragops.evaluation.rbac import run_rbac
from ragops.evaluation.runs import write_run
from ragops.service import build_service


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the RBAC golden items.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("eval/corpus_manifest.csv"))
    parser.add_argument("--mode", choices=["retrieval", "answers"], default="retrieval")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--runs-dir", type=Path, default=Path("eval/runs"))
    arguments = parser.parse_args()

    items = load_golden_items(arguments.dataset)
    if arguments.split != "all":
        items = [item for item in items if item.split == arguments.split]
    department_by_filename = {}
    for entry in load_manifest(arguments.manifest):
        department_by_filename[Path(entry.file).name] = entry.department

    service = build_service(Settings())
    summary, rows = run_rbac(service, items, department_by_filename, arguments.mode)
    summary["dataset"] = str(arguments.dataset)
    summary["split"] = arguments.split
    folder = write_run(arguments.runs_dir, summary, rows)
    print(
        f"{summary['cases']} cases, {summary['leaking_cases']} leaking; answered correctly"
        f" {summary['answered_correctly']}, refused correctly {summary['refused_correctly']}"
    )
    print(f"Wrote {folder}")
    return 0 if summary["leaking_cases"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
