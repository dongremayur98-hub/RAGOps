"""Tests for redact_pii (M5.4): personal data is masked, ordinary text and numbers stay."""

import pytest

from ragops.redaction import redact_pii


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mail jane.doe+hr@example.co.uk today", "Mail [EMAIL] today"),
        ("SSN 123-45-6789 on file", "SSN [SSN] on file"),
        ("Card 4111 1111 1111 1111 expired", "Card [CARD] expired"),
        ("Card 4111-1111-1111-1111", "Card [CARD]"),
        ("Call (415) 555-0199 or +1 415 555 0199", "Call [PHONE] or [PHONE]"),
        ("From 192.168.10.20 at night", "From [IP] at night"),
    ],
)
def test_personal_data_is_masked(text, expected):
    assert redact_pii(text) == expected


# Numbers that are not personal data stay: dates, versions, sections, money, and a long
# number that fails the card checksum.
@pytest.mark.parametrize(
    "text",
    [
        "How much leave do I get after 2026-12-16?",
        "Python 3.12.1 and section 4.2.1",
        "A bonus of $1,250.00 per year",
        "Reference 1234 5678 9012 3456",
        "Clause 15 applies to 300 employees",
    ],
)
def test_ordinary_text_is_unchanged(text):
    assert redact_pii(text) == text
