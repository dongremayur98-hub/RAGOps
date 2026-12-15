"""Tests for citation validation: only provided sources may be cited, and every sentence
shown must cite one."""

from ragops.generation.citations import validate_citations
from ragops.models import AnswerSentence

PROVIDED = {"S1", "S2", "S3"}


def test_valid_citations_are_kept():
    sentences = [AnswerSentence("Twelve weeks.", ["S1"]), AnswerSentence("Paid.", ["S2", "S3"])]

    check = validate_citations(sentences, PROVIDED)

    assert check.sentences == sentences
    assert check.problems == []


def test_unknown_source_id_is_removed_and_reported():
    check = validate_citations([AnswerSentence("Twelve weeks.", ["S1", "S7"])], PROVIDED)

    assert check.sentences == [AnswerSentence("Twelve weeks.", ["S1"])]
    assert len(check.problems) == 1
    assert "S7" in check.problems[0]


# A claim without a valid source must not be shown as if it were grounded.
def test_sentence_without_a_valid_source_is_dropped_and_reported():
    sentences = [AnswerSentence("Grounded.", ["S1"]), AnswerSentence("Made up.", ["S9"])]

    check = validate_citations(sentences, PROVIDED)

    assert check.sentences == [AnswerSentence("Grounded.", ["S1"])]
    assert any("dropped" in problem for problem in check.problems)


def test_uncited_sentence_is_dropped():
    check = validate_citations([AnswerSentence("No sources.", [])], PROVIDED)

    assert check.sentences == []
    assert len(check.problems) == 1


def test_repeated_source_ids_are_collapsed():
    check = validate_citations([AnswerSentence("Twelve weeks.", ["S1", "S1"])], PROVIDED)

    assert check.sentences == [AnswerSentence("Twelve weeks.", ["S1"])]
