"""Tests for ragops.ingestion.cleaning.clean_text: one case per cleaning rule."""

import pytest

from ragops.ingestion.cleaning import clean_text


# Each row is (what PDF text extraction might give us, what the cleaned text must be).
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("ﬁle", "file", id="ligature becomes plain letters"),
        pytest.param("a b", "a b", id="no-break space becomes a normal space"),
        pytest.param("a\x07b\x00c", "a b c", id="control characters become spaces"),
        pytest.param("  a   b \t c  ", "a b c", id="spaces collapse and lines are trimmed"),
        pytest.param("a  \r\nb", "a\nb", id="windows line endings"),
        pytest.param("execu-\ntive", "executive", id="word split across lines is joined"),
        pytest.param("execu- \n  tive", "executive", id="split word with stray spaces"),
        pytest.param("12-\nmonth", "12-\nmonth", id="real hyphen after a digit is kept"),
        pytest.param("-\n$345.38", "-\n$345.38", id="minus sign is kept"),
        pytest.param("a\n\n\n\nb", "a\n\nb", id="at most one blank line in a row"),
        pytest.param("a\nb", "a\nb", id="single line break is kept"),
        pytest.param(" \n\t \n ", "", id="only whitespace becomes empty"),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected
