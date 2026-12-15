"""Tests for hybrid-search fusion: reciprocal rank fusion and relative score fusion."""

import pytest

from ragops.retrieval.fusion import reciprocal_rank_fusion, relative_score_fusion


# Ranks count from 1, so the first chunk scores 1/(60+1), not 1/(60+0): the capstone's bug.
def test_rrf_counts_ranks_from_one():
    fused = reciprocal_rank_fusion([["a", "b"]], k=60)

    assert fused == [("a", pytest.approx(1 / 61)), ("b", pytest.approx(1 / 62))]


# A chunk both searches rank second beats a chunk only one search ranks first.
def test_rrf_rewards_chunks_found_by_both_searches():
    fused = reciprocal_rank_fusion([["a", "both"], ["b", "both"]], k=60)

    assert fused[0] == ("both", pytest.approx(2 / 62))


# Equal scores keep the order ids were first seen (the first list first), so runs repeat.
def test_rrf_ties_keep_first_seen_order():
    fused = reciprocal_rank_fusion([["vector-first"], ["keyword-first"]], k=60)

    assert [chunk_id for chunk_id, _score in fused] == ["vector-first", "keyword-first"]


def test_rrf_of_empty_lists_is_empty():
    assert reciprocal_rank_fusion([[], []], k=60) == []


# Scores are scaled to 0..1 per list; alpha weighs the vector list, 1 - alpha the keyword list.
def test_relative_score_fusion_scales_and_weighs_each_list():
    vector = [("a", 0.9), ("b", 0.5)]
    keyword = [("b", 12.0), ("c", 4.0)]

    fused = dict(relative_score_fusion(vector, keyword, alpha=0.75))

    assert fused["a"] == pytest.approx(0.75 * 1.0 + 0.25 * 0.0)
    assert fused["b"] == pytest.approx(0.75 * 0.0 + 0.25 * 1.0)
    assert fused["c"] == pytest.approx(0.0)


def test_relative_score_fusion_orders_best_first():
    vector = [("a", 0.9), ("b", 0.5)]
    keyword = [("b", 12.0), ("a", 4.0)]

    fused = relative_score_fusion(vector, keyword, alpha=0.3)

    assert [chunk_id for chunk_id, _score in fused] == ["b", "a"]


# A list whose scores are all equal (or has one entry) gives each of them full marks.
def test_relative_score_fusion_handles_equal_scores():
    fused = dict(relative_score_fusion([("a", 0.4)], [("b", 2.0), ("c", 2.0)], alpha=0.5))

    assert fused == {"a": pytest.approx(0.5), "b": pytest.approx(0.5), "c": pytest.approx(0.5)}


def test_relative_score_fusion_of_empty_lists_is_empty():
    assert relative_score_fusion([], [], alpha=0.5) == []
