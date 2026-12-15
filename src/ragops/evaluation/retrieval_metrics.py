"""Retrieval metrics: did the search find the evidence, and how high did it rank it?

All functions are pure. A result's relevance is decided by the caller, with
evaluation/relevance.py (same file, same page, and at least half the quote's words).
Ranks count from 1.
"""

import math

from ragops.evaluation.golden import Evidence
from ragops.evaluation.relevance import matched_evidence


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


# The share of evidence items covered by the first k results. matched_evidence[i] is the set
# of evidence positions result i matches (relevance.matched_evidence); an item found by
# several chunks counts once.
def recall_at_k(matched_evidence: list[set[int]], evidence_count: int, k: int) -> float:
    if evidence_count <= 0:
        raise ValueError("recall needs at least one evidence item")
    covered = set()
    for matched in matched_evidence[:k]:
        covered |= matched
    return len(covered) / evidence_count


# The share of the chunks sent to the LLM that are relevant; None when nothing was sent.
def context_precision(matched_evidence: list[set[int]]) -> float | None:
    if not matched_evidence:
        return None
    relevant_count = sum(1 for matched in matched_evidence if matched)
    return relevant_count / len(matched_evidence)


# The share of evidence items present in the context sent to the LLM.
def context_recall(matched_evidence: list[set[int]], evidence_count: int) -> float:
    return recall_at_k(matched_evidence, evidence_count, len(matched_evidence))


# The average, or None for an empty list, so "no items" is never reported as 0.
def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


HIT_RATE_KS = (1, 3, 5, 10)
RECALL_KS = (5, 10)


# Computes every metric of one item from its retrieved chunks (best first) and its evidence.
def item_metrics(retrieved: list, evidence: list[Evidence]) -> dict:
    matches = matched_evidence(retrieved, evidence)
    relevance = [bool(matched) for matched in matches]
    metrics = {}
    for k in HIT_RATE_KS:
        metrics[f"hit@{k}"] = hit_rate_at_k(relevance, k)
    for k in RECALL_KS:
        metrics[f"recall@{k}"] = recall_at_k(matches, len(evidence), k)
    metrics["mrr"] = reciprocal_rank(relevance)
    return metrics


# Averages each metric over a group of items; None when the group is empty.
def averages(rows: list[dict]) -> dict:
    names = [f"hit@{k}" for k in HIT_RATE_KS] + [f"recall@{k}" for k in RECALL_KS] + ["mrr"]
    result = {}
    for name in names:
        value = mean([row["metrics"][name] for row in rows])
        result[name] = None if value is None else round(value, 4)
    result["items"] = len(rows)
    return result


# The value below which the given fraction of values fall (nearest rank), e.g. 0.95 for p95.
def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(math.ceil(fraction * len(ordered)) - 1, 0)]


# p50 and p95 seconds of each retrieval stage (and the total) over all items.
def latency_percentiles(rows: list[dict]) -> tuple[dict, dict]:
    seconds_by_stage = {}
    for row in rows:
        for stage, seconds in row["stage_seconds"].items():
            seconds_by_stage.setdefault(stage, []).append(seconds)
    p50 = {}
    p95 = {}
    for stage, values in seconds_by_stage.items():
        p50[stage] = round(percentile(values, 0.50), 4)
        p95[stage] = round(percentile(values, 0.95), 4)
    return p50, p95
