"""Normalizes text extracted from PDFs, so later stages see clean, consistent input.

clean_text is a pure function: same input, same output, no files or network. It never drops
a page; a page whose text cleans down to nothing simply becomes an empty string.
"""

import re
import unicodedata

# ASCII control characters, except tab (\x09), newline (\x0a) and carriage return (\x0d).
# PDFs sometimes contain these: the evaluation corpus has \x07 (a "bell" character) in a bullet.
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# A hyphen at the end of a line, between two lowercase letters: a word split across lines
# ("execu-" / "tive"). Other line-end hyphens are real ("12-month") or minus signs ("-$345").
# shortcut: a genuine compound split at a line end ("self-" / "employed") loses its hyphen;
# revisit in Phase 3 if evaluation shows it matters.
WORD_SPLIT_ACROSS_LINES = re.compile(r"(?<=[a-z])-\n(?=[a-z])")

# Three or more line breaks in a row, i.e. more than one blank line.
REPEATED_BLANK_LINES = re.compile(r"\n{3,}")


# Cleans one page's text: plain Unicode, no control characters, single spaces, split words
# rejoined, at most one blank line in a row. Line breaks are kept for the chunker.
def clean_text(text: str) -> str:
    # NFKC turns look-alike characters into plain ones: "ﬁ" -> "fi", no-break space -> space.
    text = unicodedata.normalize("NFKC", text)
    text = CONTROL_CHARACTERS.sub(" ", text)

    # Inside each line, collapse runs of spaces and tabs to one space and trim both ends.
    # This runs before the hyphen rule, so "execu- " / "  tive" is joined as well.
    cleaned_lines = []
    for line in text.split("\n"):
        cleaned_lines.append(" ".join(line.split()))
    text = "\n".join(cleaned_lines)

    text = WORD_SPLIT_ACROSS_LINES.sub("", text)
    text = REPEATED_BLANK_LINES.sub("\n\n", text)
    return text.strip()
