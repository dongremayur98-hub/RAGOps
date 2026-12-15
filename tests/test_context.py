"""Tests for neighbor expansion of the context (M3.4)."""

from ragops.models import Chunk, RetrievedChunk
from ragops.retrieval.context import expand_with_neighbors


def chunk(index, page=1, text=None):
    return Chunk(f"d:{page}:{index}", "d", "a.pdf", "A", page, index, text or f"text {index}")


def retrieved(index, page=1):
    item = chunk(index, page)
    return RetrievedChunk(item.id, "d", "a.pdf", "A", page, index, item.text, 0.8)


def store(*chunks):
    by_id = {item.id: item for item in chunks}
    asked = []

    def get_chunks(ids):
        asked.append(list(ids))
        return [by_id[chunk_id] for chunk_id in ids if chunk_id in by_id]

    return get_chunks, asked


def test_neighbors_on_the_same_page_are_added_in_page_order():
    get_chunks, _asked = store(chunk(1), chunk(3))

    (expanded,) = expand_with_neighbors([retrieved(2)], get_chunks)

    assert expanded.text == "text 1\ntext 2\ntext 3"
    assert (expanded.chunk_id, expanded.similarity) == ("d:1:2", 0.8)  # citation unchanged


# A neighbor that is itself retrieved, or already added for a better chunk, appears once.
def test_no_text_is_repeated():
    get_chunks, _asked = store(chunk(0), chunk(1), chunk(2), chunk(3))

    first, second = expand_with_neighbors([retrieved(1), retrieved(2)], get_chunks)

    assert first.text == "text 0\ntext 1"  # 2 is retrieved itself, so not added to 1
    assert second.text == "text 2\ntext 3"


def test_the_first_chunk_of_a_page_has_no_earlier_neighbor_and_missing_ones_are_fine():
    get_chunks, asked = store()

    (expanded,) = expand_with_neighbors([retrieved(0, page=4)], get_chunks)

    assert expanded.text == "text 0"
    assert asked == [["d:4:1"]]  # index -1 is never asked for
