"""Tests for human labels and judge agreement (M2.4), against hand-computed values."""

import pytest

from ragops.evaluation.labeling import (
    MIN_LABELS,
    agreement_report,
    answer_sha256,
    append_label,
    cohen_kappa,
    judge_decisions,
    labeling_queue,
    load_labels,
    new_label,
)


def judgement(faithfulness=1.0, citation_accuracy=1.0, correctness="correct", relevance=5):
    return {
        "faithfulness": faithfulness,
        "citation_accuracy": citation_accuracy,
        "correctness": correctness,
        "relevance": relevance,
    }


def row(item_id, verdict=None, text="Leave accrues monthly."):
    values = {"id": item_id, "sentences": [{"text": text, "source_ids": ["S1"]}]}
    if verdict is not None:
        values["judgement"] = verdict
    return values


def label(row_values, faithful=True, correctness="correct", relevant=True, supported=True):
    return new_label(
        row_values,
        "run-1",
        "MD",
        faithful=faithful,
        citations_supported=supported,
        correctness=correctness,
        relevant=relevant,
    )


# po = 3/4; chance = 0.75 * 0.5 + 0.25 * 0.5 = 0.5; kappa = (0.75 - 0.5) / 0.5 = 0.5.
def test_kappa_by_hand():
    pairs = [(True, True), (True, True), (True, False), (False, False)]
    assert cohen_kappa(pairs) == pytest.approx(0.5)


# A judge that always says "faithful" agrees 90% of the time when 90% are faithful, but it
# tells you nothing: kappa is 0.
def test_an_always_yes_judge_has_high_accuracy_but_zero_kappa():
    pairs = [(True, True)] * 9 + [(False, True)]
    assert cohen_kappa(pairs) == pytest.approx(0.0)


def test_kappa_is_undefined_when_everything_is_one_category():
    assert cohen_kappa([(True, True), (True, True)]) is None
    assert cohen_kappa([]) is None


def test_judge_scores_become_label_decisions():
    decisions = judge_decisions(judgement(faithfulness=0.75, relevance=4))

    assert decisions == {
        "faithful": False,  # one unsupported claim makes the answer unfaithful
        "citations_supported": True,
        "correctness": "correct",
        "relevant": True,
    }
    assert judge_decisions(judgement(correctness=None, relevance=None))["relevant"] is None


def test_the_answer_hash_changes_with_the_answer():
    assert answer_sha256(row("a")["sentences"]) != answer_sha256(
        row("a", text="Other.")["sentences"]
    )


def test_queue_holds_judged_unlabeled_answers_and_a_new_answer_needs_a_new_label():
    rows = [row("hr-002", judgement()), row("hr-001", judgement()), row("hr-003")]
    labels = [label(rows[1])]

    assert [r["id"] for r in labeling_queue(rows, labels)] == ["hr-002"]  # hr-003 isn't judged
    changed = [row("hr-001", judgement(), text="A different answer.")]
    assert [r["id"] for r in labeling_queue(changed, labels)] == ["hr-001"]


def test_labels_round_trip_and_the_newest_wins(tmp_path):
    path = tmp_path / "labels.jsonl"
    judged = row("hr-001", judgement(faithfulness=1.0))
    append_label(path, label(judged, faithful=False))
    append_label(path, label(judged, faithful=True))  # a correction

    labels = load_labels(path)
    report = agreement_report([judged], labels)

    assert len(labels) == 2
    assert report["faithful"] == {"labels": 1, "accuracy": 1.0, "kappa": None, "trusted": False}


def test_a_metric_is_trusted_only_with_enough_agreeing_labels():
    rows = []
    labels = []
    for number in range(MIN_LABELS):
        faithful = number % 4 != 0  # a mix, so kappa is defined
        judged = row(f"hr-{number:03d}", judgement(faithfulness=1.0 if faithful else 0.5))
        rows.append(judged)
        labels.append(label(judged, faithful=faithful))

    full = agreement_report(rows, labels)
    short = agreement_report(rows[: MIN_LABELS - 1], labels)

    assert full["faithful"]["accuracy"] == 1.0
    assert full["faithful"]["kappa"] == 1.0
    assert full["faithful"]["trusted"] is True
    assert short["faithful"]["trusted"] is False  # 39 labels are not enough


def test_disagreement_is_not_trusted():
    rows = []
    labels = []
    for number in range(MIN_LABELS):
        judged = row(f"hr-{number:03d}", judgement(faithfulness=1.0))  # judge always yes
        rows.append(judged)
        labels.append(label(judged, faithful=number % 2 == 0))  # humans say half are not

    report = agreement_report(rows, labels)

    assert report["faithful"]["accuracy"] == 0.5
    assert report["faithful"]["trusted"] is False
