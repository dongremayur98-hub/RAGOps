"""Hybrid search: combines the vector ranking and the keyword (BM25) ranking into one.

Plain Python, so the math is visible and tested (CLAUDE.md: plain Python beats a framework).

- Reciprocal rank fusion (RRF) uses only positions: score = sum of 1 / (k + rank) over the
  lists a chunk appears in, ranks counted from 1. A chunk both searches rank fairly high
  beats one that only a single search ranks first. k = 60 damps the gap between ranks.
- Relative score fusion uses the scores: each list is scaled to 0..1 (best = 1, worst = 0),
  then fused = alpha * vector + (1 - alpha) * keyword. A chunk missing from a list gets 0.

Both return (chunk id, fused score) pairs, best first. Equal scores keep the order ids were
first seen (vector list first), so the same input always gives the same ranking.
"""


# Fuses ranked lists of chunk ids with RRF.
def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int) -> list[tuple[str, float]]:
    scores = {}
    for ranked_ids in ranked_lists:
        for position, chunk_id in enumerate(ranked_ids):
            rank = position + 1  # counting from 0 instead is the classic RRF off-by-one bug
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    # sorted() is stable even with reverse=True, so ties keep their first-seen order.
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# Scales one list's scores to 0..1. When all scores are equal they are all the best: 1.
def _scale_to_unit_range(scored: list[tuple[str, float]]) -> dict[str, float]:
    if not scored:
        return {}
    values = [score for _chunk_id, score in scored]
    lowest = min(values)
    spread = max(values) - lowest
    scaled = {}
    for chunk_id, score in scored:
        scaled[chunk_id] = 1.0 if spread == 0 else (score - lowest) / spread
    return scaled


# Fuses (chunk id, score) lists by their scaled scores; alpha is the vector list's weight.
def relative_score_fusion(
    vector_scored: list[tuple[str, float]],
    keyword_scored: list[tuple[str, float]],
    alpha: float,
) -> list[tuple[str, float]]:
    vector_scaled = _scale_to_unit_range(vector_scored)
    keyword_scaled = _scale_to_unit_range(keyword_scored)
    fused = {}
    for chunk_id in list(vector_scaled) + list(keyword_scaled):
        if chunk_id in fused:
            continue
        vector_part = alpha * vector_scaled.get(chunk_id, 0.0)
        keyword_part = (1 - alpha) * keyword_scaled.get(chunk_id, 0.0)
        fused[chunk_id] = vector_part + keyword_part
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)
