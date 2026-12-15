"""Tests for BM25 keyword search over chunk texts."""

from ragops.models import Chunk
from ragops.retrieval.keyword import keyword_search


def make_chunk(chunk_index, text, document_id="doc-a"):
    return Chunk(
        id=f"{document_id}:1:{chunk_index}",
        document_id=document_id,
        filename=f"{document_id}.pdf",
        title="Title",
        page_number=1,
        chunk_index=chunk_index,
        text=text,
    )


CHUNKS = [
    make_chunk(0, "Table 2-3 lists meal costs you can deduct."),
    make_chunk(1, "Table 1-1 lists baggage and shipping costs you can deduct."),
    make_chunk(2, "Employees accrue annual leave every month."),
]


def test_finds_the_chunk_that_shares_the_question_words():
    results = keyword_search(CHUNKS, "How does annual leave accrue?", top_k=3)

    assert results[0][0] == "doc-a:1:2"
    assert results[0][1] > 0


# Hyphenated IDs: LlamaIndex's default tokenizer drops one-character tokens, so "Table 1-1"
# and "Table 2-3" would both become just "tabl". Ours keeps the digits.
def test_hyphenated_ids_tell_chunks_apart():
    results = keyword_search(CHUNKS[:2], "What does Table 1-1 list?", top_k=2)

    assert results[0][0] == "doc-a:1:1"
    assert results[0][1] > results[1][1]


# A chunk with none of the question's words scores 0 and is left out, so fusion never gives
# it a rank it didn't earn.
def test_chunks_without_a_shared_word_are_left_out():
    results = keyword_search(CHUNKS, "annual leave", top_k=3)

    assert [chunk_id for chunk_id, _score in results] == ["doc-a:1:2"]


# The question is not stopword-filtered like the chunks; words that are in no chunk must
# simply not match, not crash.
def test_question_of_unknown_or_stop_words_finds_nothing():
    assert keyword_search(CHUNKS, "the of zebra", top_k=3) == []


def test_no_chunks_finds_nothing():
    assert keyword_search([], "annual leave", top_k=3) == []


def test_same_input_gives_the_same_ranking():
    first = keyword_search(CHUNKS, "costs you can deduct", top_k=3)
    second = keyword_search(CHUNKS, "costs you can deduct", top_k=3)

    assert first == second
    assert len(first) == 2
