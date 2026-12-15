"""Chunk-independent relevance (blueprint §8.3): is a retrieved chunk evidence for an item?

Golden evidence is a file, a page and a quote, never a chunk id. A chunk is relevant to one
evidence item when all three hold:
- it comes from the same file (base name, so "hr/leave.pdf" matches "leave.pdf");
- it is on the evidence page (chunks never cross a page, so its page is its page range);
- it shares at least half of the quote's distinct normalized words.

The quote rule is what keeps metrics comparable across chunk sizes: a 1,024-token chunk and a
256-token chunk from the same page are only relevant if they hold the evidence itself.
"""

import re
from pathlib import Path

from ragops.evaluation.golden import Evidence, normalize_text

# Share of the quote's distinct words a chunk must contain (§8.3).
QUOTE_OVERLAP_NEEDED = 0.5


# The distinct words of a text after normalize_text (case, quotes, hyphens, line breaks).
def normalized_words(text: str) -> set[str]:
    return set(re.findall(r"\w+", normalize_text(text)))


# The share of the quote's distinct words that the chunk contains, from 0.0 to 1.0. A quote
# with no words at all (for example "-") gives None: there is nothing to compare.
def quote_overlap(chunk_text: str, quote: str) -> float | None:
    quote_words = normalized_words(quote)
    if not quote_words:
        return None
    found = quote_words & normalized_words(chunk_text)
    return len(found) / len(quote_words)


# True when the chunk (its file, page and text) is evidence for this one evidence item.
def chunk_matches_evidence(filename: str, page_number: int, text: str, evidence: Evidence) -> bool:
    if Path(evidence.file).name != Path(filename).name:
        return False
    if evidence.page != page_number:
        return False
    overlap = quote_overlap(text, evidence.quote)
    if overlap is None:
        return True  # no usable quote: file and page decide
    return overlap >= QUOTE_OVERLAP_NEEDED


# For each chunk, the positions (0-based) of the evidence items it matches. An empty set
# means the chunk is not relevant. chunks are anything with filename, page_number and text.
def matched_evidence(chunks: list, evidence: list[Evidence]) -> list[set[int]]:
    matches = []
    for chunk in chunks:
        matched = set()
        for position, evidence_item in enumerate(evidence):
            if chunk_matches_evidence(chunk.filename, chunk.page_number, chunk.text, evidence_item):
                matched.add(position)
        matches.append(matched)
    return matches
