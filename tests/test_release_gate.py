"""Tests for the release gate (M8.5): a pass/fail verdict from two runs' summary.json."""

import copy
import json
import subprocess
import sys
from pathlib import Path

from ragops.evaluation.release_gate import check_release, gate_passed

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "release_gate.py"


def make_summary(**overrides):
    summary = {
        "run_id": "20261216T100000Z-answers",
        "dataset_sha256": "abc",
        "split": "dev",
        "indexed_documents": ["a.pdf", "b.pdf"],
        "complete": True,
        "retrieval": {"overall": {"hit@5": 0.80}},
        "answers": {"citation_validity": 1.0, "unanswerable_abstained": 0.9},
        "seconds_p95": {"total": 2.0},
        "cost_usd": {"per_item": 0.001},
    }
    summary.update(overrides)
    return summary


def verdicts(baseline, candidate):
    return {check.name: check for check in check_release(baseline, candidate)}


def test_an_unchanged_candidate_passes_every_check():
    checks = check_release(make_summary(), make_summary())

    assert gate_passed(checks)
    assert all(check.passed for check in checks)


def test_a_hit_at_5_drop_beyond_three_points_fails_but_three_points_passes():
    baseline = make_summary()
    small_drop = make_summary(retrieval={"overall": {"hit@5": 0.77}})
    big_drop = make_summary(retrieval={"overall": {"hit@5": 0.76}})

    assert verdicts(baseline, small_drop)["hit@5"].passed
    assert not verdicts(baseline, big_drop)["hit@5"].passed
    assert not gate_passed(check_release(baseline, big_drop))


def test_worse_citation_validity_or_abstention_fails():
    baseline = make_summary()
    bad_citations = make_summary(answers={"citation_validity": 0.97, "unanswerable_abstained": 0.9})
    bad_abstention = make_summary(answers={"citation_validity": 1.0, "unanswerable_abstained": 0.8})

    assert not verdicts(baseline, bad_citations)["citation_validity"].passed
    assert not verdicts(baseline, bad_abstention)["unanswerable_abstained"].passed


# Runs on different questions, splits or documents say nothing about each other.
def test_runs_that_are_not_comparable_fail():
    baseline = make_summary()
    for change in (
        {"dataset_sha256": "other"},
        {"split": "test"},
        {"indexed_documents": ["a.pdf"]},
    ):
        assert not verdicts(baseline, make_summary(**change))["comparable"].passed


def test_an_incomplete_run_fails():
    incomplete = make_summary(complete=False, stopped_by="budget")

    assert not verdicts(make_summary(), incomplete)["complete"].passed
    assert not verdicts(incomplete, make_summary())["complete"].passed


# A release cannot be verified from a metric nobody measured.
def test_a_missing_metric_fails():
    retrieval_only = make_summary()
    del retrieval_only["answers"]
    no_hit = make_summary(retrieval={"overall": {}})

    assert not verdicts(make_summary(), retrieval_only)["citation_validity"].passed
    assert not verdicts(make_summary(), no_hit)["hit@5"].passed


def test_no_unanswerable_items_means_nothing_to_gate_there():
    answers = {"citation_validity": 1.0, "unanswerable_abstained": None}
    baseline = make_summary(answers=answers)

    assert verdicts(baseline, copy.deepcopy(baseline))["unanswerable_abstained"].passed


# Slower or dearer is reported, but only the quality checks block a release.
def test_latency_and_cost_increases_warn_without_blocking():
    slow = make_summary(seconds_p95={"total": 4.0}, cost_usd={"per_item": 0.01})

    checks = verdicts(make_summary(), slow)

    assert not checks["p95 latency"].passed and not checks["p95 latency"].blocking
    assert not checks["cost per item"].passed and not checks["cost per item"].blocking
    assert gate_passed(list(checks.values()))


def write_run(folder, summary):
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(summary))
    return folder


def run_script(baseline, candidate):
    command = [sys.executable, str(SCRIPT_PATH), str(baseline), str(candidate)]
    return subprocess.run(command, capture_output=True, text=True)


def test_the_script_exits_0_on_a_pass_and_1_on_a_failure(tmp_path):
    baseline = write_run(tmp_path / "base", make_summary())
    good = write_run(tmp_path / "good", make_summary())
    worse = write_run(tmp_path / "worse", make_summary(retrieval={"overall": {"hit@5": 0.5}}))

    passing = run_script(baseline, good)
    failing = run_script(baseline, worse)

    assert passing.returncode == 0 and "RELEASE GATE: PASSED" in passing.stdout
    assert failing.returncode == 1 and "RELEASE GATE: FAILED" in failing.stdout


def test_the_script_explains_a_missing_run_folder(tmp_path):
    baseline = write_run(tmp_path / "base", make_summary())

    result = run_script(baseline, tmp_path / "missing")

    assert result.returncode == 2 and "summary.json" in result.stderr
