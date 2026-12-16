"""Tests for context building: neighbor expansion and near-duplicate removal."""

from ragops.generation.answer import select_context
from ragops.models import RetrievedChunk
from ragops.retrieval.context import expand_with_neighbors, neighbor_chunk_ids


def hit(page, index, text="x", similarity=0.8):
    return RetrievedChunk(
        chunk_id=f"doc-1:{page}:{index}",
        document_id="doc-1",
        filename="leave.pdf",
        title="Leave Policy",
        page_number=page,
        chunk_index=index,
        text=text,
        similarity=similarity,
    )


def test_neighbor_ids_stay_on_the_same_page_and_skip_negative_indexes():
    ids = neighbor_chunk_ids([hit(3, 0)], window=1)

    assert ids == ["doc-1:3:1"]  # no "doc-1:3:-1", and never another page


def test_neighbor_ids_skip_chunks_already_retrieved_and_repeats():
    retrieved = [hit(3, 1), hit(3, 2)]

    ids = neighbor_chunk_ids(retrieved, window=1)

    assert ids == ["doc-1:3:0", "doc-1:3:3"]  # 1 and 2 are hits; each neighbor once


def test_window_zero_changes_nothing_and_fetches_nothing():
    calls = []
    retrieved = [hit(3, 1)]

    result = expand_with_neighbors(retrieved, 0, lambda ids: calls.append(ids) or [])

    assert result == retrieved and calls == []


def test_neighbors_come_after_all_hits_and_missing_ones_are_ignored():
    retrieved = [hit(3, 1, "a"), hit(7, 0, "b")]
    existing = {"doc-1:3:0": hit(3, 0, "n0"), "doc-1:7:1": hit(7, 1, "n1")}  # 3:2 does not exist

    def fetch(ids):
        return [existing[chunk_id] for chunk_id in ids if chunk_id in existing]

    result = expand_with_neighbors(retrieved, 1, fetch)

    assert [chunk.chunk_id for chunk in result] == [
        "doc-1:3:1",
        "doc-1:7:0",
        "doc-1:3:0",
        "doc-1:7:1",
    ]


def test_near_duplicate_chunks_are_dropped_when_threshold_is_below_one():
    first = hit(1, 0, "Annual leave accrues at two days per month of service worked")
    second = hit(2, 0, "Annual leave accrues at two days per month of service worked.")
    different = hit(3, 0, "Invoices need approval from a manager before payment")

    kept = select_context([first, second, different], 6000, near_duplicate_similarity=0.8)

    assert kept == [first, different]


def test_near_duplicates_are_kept_by_default():
    first = hit(1, 0, "Annual leave accrues at two days per month of service worked")
    second = hit(2, 0, "Annual leave accrues at two days per month of service worked.")

    assert select_context([first, second], 6000) == [first, second]
