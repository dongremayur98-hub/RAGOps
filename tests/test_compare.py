"""Tests for comparing runs with a paired bootstrap confidence interval."""

import pytest

from ragops.evaluation.compare import (
    comparability_warnings,
    compare_rows,
    item_values,
    paired_bootstrap_interval,
    regression_gate,
)


def row(item_id, hit5, judgement=None, seconds=0.1):
    values = {"id": item_id, "metrics": {"hit@5": hit5}, "stage_seconds": {"total": seconds}}
    if judgement:
        values["judgement"] = judgement
    return values


def test_identical_runs_have_a_zero_interval():
    rows = [row(f"hr-{n:03d}", n % 2) for n in range(20)]

    (line,) = [line for line in compare_rows(rows, rows) if line["metric"] == "hit@5"]

    assert (line["delta"], line["ci_low"], line["ci_high"]) == (0.0, 0.0, 0.0)
    assert line["significant"] is False


def test_a_consistent_improvement_is_significant():
    rows_a = [row(f"hr-{n:03d}", 0.0) for n in range(30)]
    rows_b = [row(f"hr-{n:03d}", 1.0 if n < 20 else 0.0) for n in range(30)]

    (line,) = [line for line in compare_rows(rows_a, rows_b) if line["metric"] == "hit@5"]

    assert line["delta"] == pytest.approx(20 / 30)
    assert line["ci_low"] > 0
    assert line["significant"] is True


# One lucky question out of many is not evidence of a better system.
def test_a_single_item_difference_is_not_significant():
    rows_a = [row(f"hr-{n:03d}", 0.0) for n in range(30)]
    rows_b = [row(f"hr-{n:03d}", 1.0 if n == 0 else 0.0) for n in range(30)]

    (line,) = [line for line in compare_rows(rows_a, rows_b) if line["metric"] == "hit@5"]

    assert line["ci_low"] <= 0
    assert line["significant"] is False


def test_only_items_in_both_runs_are_paired():
    lines = compare_rows([row("hr-001", 1.0), row("hr-002", 0.0)], [row("hr-001", 1.0)])

    assert lines[0]["items"] == 1


def test_the_interval_is_the_same_every_time():
    differences = [0.0, 1.0, -1.0, 0.5, 0.0, 1.0]
    assert paired_bootstrap_interval(differences) == paired_bootstrap_interval(differences)


def test_judge_values_become_numbers():
    judgement = {
        "faithfulness": 0.5,
        "citation_accuracy": 1.0,
        "correctness": "partially_correct",
        "relevance": 4,
    }

    values = item_values(row("hr-001", 1.0, judgement))

    assert values["correctness_score"] == 0.5
    assert values["relevance"] == 4.0
    assert values["seconds_total"] == 0.1


def test_warnings_name_what_makes_runs_incomparable():
    summary_a = {"dataset_sha256": "a", "split": "dev", "indexed_documents": ["x.pdf"]}
    summary_b = {**summary_a, "indexed_documents": ["x.pdf", "y.pdf"], "complete": False}

    warnings = comparability_warnings(summary_a, summary_b)

    assert "indexed_documents differs between the runs" in warnings
    assert any("run B is incomplete" in warning for warning in warnings)


def test_regression_gate_allows_at_most_a_three_point_drop():
    assert regression_gate([{"metric": "hit@5", "delta": -0.03}]) == (True, -0.03)
    assert regression_gate([{"metric": "hit@5", "delta": -0.05}]) == (False, -0.05)
    assert regression_gate([]) == (True, None)
