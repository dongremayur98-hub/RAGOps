"""The release gate (M8.5, ADR-0025): is this run safe to release, compared with a baseline?

It reads only the two runs' summary.json (committed, unlike items.jsonl), so it needs no API
key, no index and no corpus, and can run in CI. The runs themselves are made by hand
(scripts/run_eval.py) on the whole corpus; the gate judges what they recorded.

Blocking checks fail the release; a warning is reported and does not. Judge metrics
(faithfulness and the rest) are not gated: none is trusted until it agrees with human labels
(M2.4).
"""

from dataclasses import dataclass

from ragops.evaluation.compare import COMPARABILITY_FIELDS

# How far the candidate may fall below the baseline. Hit Rate@5 is the blueprint's number
# (§8.6); the other two are set the same way: a small noise margin, and no more.
HIT_AT_5_MAX_DROP = 0.03
CITATION_VALIDITY_MAX_DROP = 0.02
ABSTENTION_MAX_DROP = 0.05
# A warning when p95 latency or cost per item grows past this many times the baseline's.
WARN_RATIO = 1.5


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str
    blocking: bool = True


# The value at a path in a nested dict, or None when any step is missing.
def _find(summary: dict, *path):
    value = summary
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


# A check that the candidate's metric is no lower than the baseline's minus max_drop.
def _no_worse(name: str, baseline_value, candidate_value, max_drop: float) -> GateCheck:
    if baseline_value is None and candidate_value is None:
        return GateCheck(name, True, "not measured in either run (nothing to gate)")
    if baseline_value is None or candidate_value is None:
        return GateCheck(name, False, "not measured in both runs, so it cannot be verified")
    delta = candidate_value - baseline_value
    detail = f"baseline {baseline_value}, candidate {candidate_value}, change {delta:+.4f}"
    # round: 0.77 - 0.80 is -0.0300000000000000027 in floating point, and must pass at 0.03
    return GateCheck(name, round(delta, 6) >= -max_drop, f"{detail} (may drop {max_drop})")


# A warning when the candidate's number is more than WARN_RATIO times the baseline's.
def _not_much_more(name: str, baseline_value, candidate_value) -> GateCheck:
    if not baseline_value or candidate_value is None:
        return GateCheck(name, True, "not compared (missing or zero in the baseline)", False)
    ratio = candidate_value / baseline_value
    detail = f"baseline {baseline_value}, candidate {candidate_value}, {ratio:.2f} times"
    return GateCheck(name, ratio <= WARN_RATIO, detail, blocking=False)


# Every check, for a baseline and a candidate summary.
def check_release(baseline: dict, candidate: dict) -> list[GateCheck]:
    checks = []
    incomplete = [
        label
        for label, summary in (("baseline", baseline), ("candidate", candidate))
        if not summary.get("complete", True)
    ]
    checks.append(
        GateCheck(
            "complete",
            not incomplete,
            "both runs finished" if not incomplete else f"{', '.join(incomplete)} stopped early",
        )
    )
    differing = [
        field for field in COMPARABILITY_FIELDS if baseline.get(field) != candidate.get(field)
    ]
    checks.append(
        GateCheck(
            "comparable",
            not differing,
            "same dataset, split and documents"
            if not differing
            else f"{', '.join(differing)} differ between the runs",
        )
    )
    checks.append(
        _no_worse(
            "hit@5",
            _find(baseline, "retrieval", "overall", "hit@5"),
            _find(candidate, "retrieval", "overall", "hit@5"),
            HIT_AT_5_MAX_DROP,
        )
    )
    checks.append(
        _no_worse(
            "citation_validity",
            _find(baseline, "answers", "citation_validity"),
            _find(candidate, "answers", "citation_validity"),
            CITATION_VALIDITY_MAX_DROP,
        )
    )
    checks.append(
        _no_worse(
            "unanswerable_abstained",
            _find(baseline, "answers", "unanswerable_abstained"),
            _find(candidate, "answers", "unanswerable_abstained"),
            ABSTENTION_MAX_DROP,
        )
    )
    checks.append(
        _not_much_more(
            "p95 latency",
            _find(baseline, "seconds_p95", "total"),
            _find(candidate, "seconds_p95", "total"),
        )
    )
    checks.append(
        _not_much_more(
            "cost per item",
            _find(baseline, "cost_usd", "per_item"),
            _find(candidate, "cost_usd", "per_item"),
        )
    )
    return checks


# True when no blocking check failed.
def gate_passed(checks: list[GateCheck]) -> bool:
    return all(check.passed for check in checks if check.blocking)
