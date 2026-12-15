"""Tests for the retrieval metrics, against hand-computed examples."""

import pytest

from ragops.evaluation.retrieval_metrics import (
    context_precision,
    context_recall,
    hit_rate_at_k,
    mean,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def test_hit_rate_counts_only_the_first_k_results():
    relevance = [False, False, True]

    assert hit_rate_at_k(relevance, 3) == 1.0
    assert hit_rate_at_k(relevance, 2) == 0.0  # relevant at rank 3 is outside the top 2


def test_hit_rate_without_any_relevant_result_is_zero():
    assert hit_rate_at_k([False, False], 5) == 0.0


def test_reciprocal_rank_uses_the_first_relevant_rank_counted_from_one():
    assert reciprocal_rank([True, True]) == 1.0
    assert reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert reciprocal_rank([False, False]) == 0.0


# Two chunks matching the same evidence item cover it once.
def test_recall_counts_each_evidence_item_once():
    matched = [{0}, {0}, set(), {1}]

    assert recall_at_k(matched, 2, 2) == 0.5
    assert recall_at_k(matched, 2, 4) == 1.0


def test_recall_with_no_evidence_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k([set()], 0, 5)


def test_context_precision_and_recall_by_hand():
    matched = [{0}, set(), set(), {0, 1}]

    assert context_precision(matched) == 0.5
    assert context_recall(matched, 3) == 2 / 3
    assert context_precision([]) is None  # nothing was sent


# "No items" must not be reported as a score of 0.
def test_mean_of_nothing_is_none():
    assert mean([]) is None
    assert mean([1.0, 0.0, 0.5]) == 0.5


# Nearest rank: p95 of 20 values is the 19th smallest; one value is its own every percentile.
def test_percentile_uses_the_nearest_rank():
    assert percentile([float(value) for value in range(20, 0, -1)], 0.95) == 19.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.50) == 2.0
    assert percentile([5.0], 0.95) == 5.0
