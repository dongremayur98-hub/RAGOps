"""Collects every evaluation run into one experiment table (M3.5). No API calls.

    uv run python scripts/experiment_report.py

Reads eval/runs/*/summary.json and config.json (both committed) and writes
docs/experiments.md: per run, the setup, quality (hit@5, MRR, recall@5, context precision,
faithfulness, correctness), p50/p95 seconds and cost per question. Runs are grouped by
dataset hash, split and indexed documents, because only runs within one group are comparable.
Confidence intervals need both runs' items.jsonl: use scripts/compare_runs.py for those.
"""

import argparse
import json
import sys
from pathlib import Path

COLUMNS = (
    "run",
    "setup",
    "mode",
    "items",
    "hit@5",
    "MRR",
    "recall@5",
    "ctx precision",
    "faithfulness",
    "correctness",
    "p50 s",
    "p95 s",
    "$/question",
)


# A short description of what a run changed: strategy, chunker, reranker, transforms.
def setup_label(summary: dict) -> str:
    parts = [summary.get("retrieval_strategy", "?")]
    if summary.get("retrieval_strategy") == "hybrid_relative":
        parts.append(f"alpha {summary.get('fusion_alpha')}")
    chunker = summary.get("chunker", "sentence")
    parts.append(
        f"{chunker}-{summary.get('chunk_size_tokens')}-{summary.get('chunk_overlap_tokens')}"
    )
    if summary.get("reranker", "none") != "none":
        parts.append(f"rerank {summary['reranker']}")
    if summary.get("query_transform", "none") != "none":
        parts.append(summary["query_transform"])
    if summary.get("context_expansion", "none") != "none":
        parts.append(f"context {summary['context_expansion']}")
    return ", ".join(parts)


# A number for the table: 3 decimals, or "-" when the run didn't measure it.
def cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


# One table row from a run's summary.
def row_for(summary: dict) -> list[str]:
    retrieval = summary.get("retrieval", {}).get("overall", {})
    answers = summary.get("answers", {})
    judges = summary.get("judges", {})
    cost = summary.get("cost_usd", {}).get("per_item")
    name = summary.get("name", summary["run_id"])
    if not summary.get("complete", True):
        name += " (incomplete)"
    return [
        name,
        setup_label(summary),
        summary.get("mode", "?"),
        cell(summary.get("items_done")),
        cell(retrieval.get("hit@5")),
        cell(retrieval.get("mrr")),
        cell(retrieval.get("recall@5")),
        cell(answers.get("context_precision")),
        cell(judges.get("faithfulness")),
        cell(judges.get("correctness_score")),
        cell(summary.get("seconds_p50", {}).get("total")),
        cell(summary.get("seconds_p95", {}).get("total")),
        "-" if cost is None else f"{cost:.5f}",
    ]


# The runner's runs (they have a config.json), oldest first.
def load_summaries(runs_dir: Path) -> list[dict]:
    summaries = []
    for run_folder in sorted(runs_dir.iterdir()) if runs_dir.exists() else []:
        if (run_folder / "summary.json").exists() and (run_folder / "config.json").exists():
            summaries.append(json.loads((run_folder / "summary.json").read_text()))
    return summaries


# The report: one table per comparable group (dataset, split, indexed documents).
def build_report(summaries: list[dict]) -> str:
    groups = {}
    for summary in summaries:
        key = (
            summary.get("dataset_sha256", "?")[:12],
            summary.get("split", "?"),
            len(summary.get("indexed_documents", [])),
        )
        groups.setdefault(key, []).append(summary)

    lines = [
        "# Experiments",
        "",
        "Written by `scripts/experiment_report.py` from `eval/runs/*/summary.json`. Compare runs",
        "only within one table, and check a difference with `scripts/compare_runs.py` before",
        "believing it: with this many questions, a few points is often noise.",
        "",
    ]
    if not groups:
        lines.append("No runs yet. Start with `scripts/run_eval.py --config eval/configs/...`.")
    for (dataset, split, document_count), group in groups.items():
        lines.append(f"## Dataset {dataset}…, split {split}, {document_count} indexed documents")
        lines.append("")
        lines.append("| " + " | ".join(COLUMNS) + " |")
        lines.append("|" + "---|" * len(COLUMNS))
        for summary in group:
            lines.append("| " + " | ".join(row_for(summary)) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect evaluation runs into one table.")
    parser.add_argument("--runs-dir", type=Path, default=Path("eval/runs"))
    parser.add_argument("--output", type=Path, default=Path("docs/experiments.md"))
    arguments = parser.parse_args()

    report = build_report(load_summaries(arguments.runs_dir))
    arguments.output.write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
