"""Tests for chunk-independent relevance (blueprint §8.3)."""

from ragops.evaluation.golden import Evidence
from ragops.evaluation.relevance import chunk_matches_evidence, matched_evidence, quote_overlap
from ragops.models import RetrievedChunk

QUOTE = "Employees accrue 13 days of annual leave each year."


def evidence(file="hr/leave.pdf", page=4, quote=QUOTE):
    return Evidence(file=file, page=page, quote=quote)


def chunk(text, filename="leave.pdf", page=4):
    return RetrievedChunk("d:4:0", "d", filename, "t", page, 0, text, 0.9)


def test_chunk_holding_the_quote_on_the_evidence_page_is_relevant():
    assert chunk_matches_evidence("leave.pdf", 4, "Intro. " + QUOTE + " More.", evidence())


# A big chunk from the right page that doesn't hold the quote is not evidence; this is what
# keeps hit rates comparable between chunk sizes.
def test_same_page_without_the_quote_is_not_relevant():
    assert not chunk_matches_evidence("leave.pdf", 4, "Holidays are listed below.", evidence())


def test_wrong_file_or_page_is_not_relevant():
    assert not chunk_matches_evidence("other.pdf", 4, QUOTE, evidence())
    assert not chunk_matches_evidence("leave.pdf", 5, QUOTE, evidence())


# A chunk split in the middle of the quote still counts when it holds half its words.
def test_half_the_quote_is_enough():
    first_half = "Employees accrue 13 days of"  # 5 of the quote's 9 distinct words
    assert quote_overlap(first_half, QUOTE) == 5 / 9
    assert chunk_matches_evidence("leave.pdf", 4, first_half, evidence())
    assert not chunk_matches_evidence("leave.pdf", 4, "annual leave", evidence())


# Line breaks, hyphenation and case from the PDF don't stop a match.
def test_words_are_compared_after_normalization():
    pdf_text = "EMPLOYEES ac-\ncrue 13 days of annual\nleave each year"
    assert quote_overlap(pdf_text, QUOTE) == 1.0


def test_a_quote_without_words_falls_back_to_file_and_page():
    assert quote_overlap("anything", "-") is None
    assert chunk_matches_evidence("leave.pdf", 4, "anything", evidence(quote="-"))


def test_matched_evidence_lists_every_item_a_chunk_matches():
    items = [evidence(), evidence(page=9), evidence(quote="Leave is paid in full.")]
    chunks = [chunk(QUOTE + " Leave is paid in full."), chunk(QUOTE, page=9), chunk("x")]

    assert matched_evidence(chunks, items) == [{0, 2}, {1}, set()]
