"""Compares two evaluation runs item by item, with a paired bootstrap 95% confidence interval.

Why paired: both runs answered the same questions, so each question gives one difference
(run B minus run A). Resampling those differences 1,000 times shows how much the average
difference moves by chance. If the interval contains 0, the change may be noise: with about
100 questions, a 2-point difference often is.

The seed is fixed, so the same two runs always give the same interval.
"""

import json
import random
from pathlib import Path

from ragops.evaluation.runner import CORRECTNESS_SCORES, read_rows

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0

# Metrics compared per item, in display order. Higher is better for all but seconds_total.
METRIC_NAMES = (
    "hit@1",
    "hit@3",
    "hit@5",
    "hit@10",
    "recall@5",
    "recall@10",
    "mrr",
    "context_precision",
    "context_recall",
    "faithfulness",
    "citation_accuracy",
    "correctness_score",
    "relevance",
    "seconds_total",
)

# Fields that must match before two runs' numbers mean the same thing.
COMPARABILITY_FIELDS = ("dataset_sha256", "split", "indexed_documents")


# The comparable numbers of one item row; a metric the row doesn't have is left out.
def item_values(row: dict) -> dict[str, float]:
    values = dict(row.get("metrics", {}))
    for name in ("context_precision", "context_recall"):
        if row.get(name) is not None:
            values[name] = row[name]
    judgement = row.get("judgement")
    if judgement:
        values["faithfulness"] = judgement["faithfulness"]
        values["citation_accuracy"] = judgement["citation_accuracy"]
        if judgement["correctness"] is not None:
            values["correctness_score"] = CORRECTNESS_SCORES[judgement["correctness"]]
        if judgement["relevance"] is not None:
            values["relevance"] = float(judgement["relevance"])
    if "stage_seconds" in row:
        values["seconds_total"] = row["stage_seconds"]["total"]
    return values


# The 2.5th and 97.5th percentiles of the mean of resampled differences.
def paired_bootstrap_interval(
    differences: list[float], resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    if not differences:
        raise ValueError("no paired items to compare")
    generator = random.Random(seed)
    count = len(differences)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += differences[generator.randrange(count)]
        means.append(total / count)
    means.sort()
    low = means[int(0.025 * resamples)]
    high = means[min(int(0.975 * resamples), resamples - 1)]
    return low, high


# One line per metric that both runs measured on at least one common item.
def compare_rows(rows_a: list[dict], rows_b: list[dict]) -> list[dict]:
    values_a = {row["id"]: item_values(row) for row in rows_a}
    values_b = {row["id"]: item_values(row) for row in rows_b}
    common_ids = sorted(values_a.keys() & values_b.keys())
    lines = []
    for name in METRIC_NAMES:
        pairs = []
        for item_id in common_ids:
            if name in values_a[item_id] and name in values_b[item_id]:
                pairs.append((values_a[item_id][name], values_b[item_id][name]))
        if not pairs:
            continue
        differences = [value_b - value_a for value_a, value_b in pairs]
        low, high = paired_bootstrap_interval(differences)
        lines.append(
            {
                "metric": name,
                "items": len(pairs),
                "mean_a": sum(value_a for value_a, _ in pairs) / len(pairs),
                "mean_b": sum(value_b for _, value_b in pairs) / len(pairs),
                "delta": sum(differences) / len(differences),
                "ci_low": low,
                "ci_high": high,
                # The interval excludes 0: the difference is unlikely to be chance.
                "significant": low > 0 or high < 0,
            }
        )
    return lines


# Reasons the two runs' numbers may not be comparable, from their summaries.
def comparability_warnings(summary_a: dict, summary_b: dict) -> list[str]:
    warnings = []
    for field in COMPARABILITY_FIELDS:
        if summary_a.get(field) != summary_b.get(field):
            warnings.append(f"{field} differs between the runs")
    for label, summary in (("A", summary_a), ("B", summary_b)):
        if not summary.get("complete", True):
            warnings.append(f"run {label} is incomplete ({summary.get('stopped_by')})")
    return warnings


# The regression gate (blueprint §8.6): fails when the candidate's Hit Rate@5 is more than
# max_drop below the baseline's. Returns (passed, delta).
def regression_gate(lines: list[dict], max_drop: float = 0.03) -> tuple[bool, float | None]:
    for line in lines:
        if line["metric"] == "hit@5":
            return line["delta"] >= -max_drop, line["delta"]
    return True, None  # no hit@5 measured: nothing to gate


# Reads a run folder's summary and rows.
def load_run(folder: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((folder / "summary.json").read_text())
    return summary, read_rows(folder / "items.jsonl")


# The comparison as a markdown table.
def format_table(lines: list[dict]) -> str:
    table = [
        "| metric | items | A | B | B - A | 95% CI | significant |",
        "|---|---|---|---|---|---|---|",
    ]
    for line in lines:
        table.append(
            f"| {line['metric']} | {line['items']} | {line['mean_a']:.3f} | {line['mean_b']:.3f}"
            f" | {line['delta']:+.3f} | [{line['ci_low']:+.3f}, {line['ci_high']:+.3f}]"
            f" | {'yes' if line['significant'] else 'no'} |"
        )
    return "\n".join(table)
