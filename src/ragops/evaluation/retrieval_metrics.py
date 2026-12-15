"""Retrieval metrics: did the search find the evidence, and how high did it rank it?

All functions are pure. A result's relevance is decided by the caller (Phase 1: its file
and page are one of the item's evidence pages). Ranks count from 1.
"""


# 1.0 if any of the first k results is relevant, else 0.0. Averaged over questions, this is
# the share of questions whose evidence appears in the top k.
def hit_rate_at_k(relevance: list[bool], k: int) -> float:
    for is_relevant in relevance[:k]:
        if is_relevant:
            return 1.0
    return 0.0


# 1 / rank of the first relevant result (1.0 at rank 1, 0.5 at rank 2, ...), 0.0 if none.
# Averaged over questions, this is the MRR.
def reciprocal_rank(relevance: list[bool]) -> float:
    for rank, is_relevant in enumerate(relevance, start=1):
        if is_relevant:
            return 1.0 / rank
    return 0.0


# The share of relevant pages found in the first k results. A page found by several chunks
# counts once.
def recall_at_k(
    retrieved_pages: list[tuple[str, int]], relevant_pages: set[tuple[str, int]], k: int
) -> float:
    if not relevant_pages:
        raise ValueError("recall needs at least one relevant page")
    found_pages = set(retrieved_pages[:k]) & relevant_pages
    return len(found_pages) / len(relevant_pages)


# The average, or None for an empty list, so "no items" is never reported as 0.
def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
