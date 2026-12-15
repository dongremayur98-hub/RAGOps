"""Tests for the retrieval metrics, against hand-computed examples."""

import pytest

from ragops.evaluation.retrieval_metrics import (
    hit_rate_at_k,
    mean,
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


# Two chunks from the same evidence page find one page, not two.
def test_recall_counts_each_relevant_page_once():
    retrieved = [("a.pdf", 4), ("a.pdf", 4), ("b.pdf", 1), ("a.pdf", 9)]
    relevant = {("a.pdf", 4), ("a.pdf", 9)}

    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert recall_at_k(retrieved, relevant, 4) == 1.0


def test_recall_with_no_relevant_pages_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k([("a.pdf", 1)], set(), 5)


# "No items" must not be reported as a score of 0.
def test_mean_of_nothing_is_none():
    assert mean([]) is None
    assert mean([1.0, 0.0, 0.5]) == 0.5
