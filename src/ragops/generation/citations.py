"""Deterministic citation validation: no judge, no LLM, just set checks.

Two rules: a sentence may cite only sources that were given to the model, and every sentence
shown must cite at least one. Invalid ids are removed; a sentence left without a source is
dropped, because a claim without a source must not be shown as grounded. Each change is
reported, so the answer can be flagged.
"""

from dataclasses import dataclass

from ragops.models import AnswerSentence


@dataclass(frozen=True)
class CitationCheck:
    """The sentences that survived the check, and what was removed and why."""

    sentences: list[AnswerSentence]
    problems: list[str]


# Checks every sentence's citations against the ids that were provided in the prompt.
def validate_citations(sentences: list[AnswerSentence], provided_ids: set[str]) -> CitationCheck:
    kept_sentences = []
    problems = []
    for number, sentence in enumerate(sentences, start=1):
        valid_ids = []
        for cited_id in sentence.source_ids:
            if cited_id not in provided_ids:
                problems.append(f"sentence {number} cited unknown source {cited_id!r}")
            elif cited_id not in valid_ids:  # the same id twice counts once
                valid_ids.append(cited_id)

        if valid_ids:
            kept_sentences.append(AnswerSentence(text=sentence.text, source_ids=valid_ids))
        else:
            problems.append(f"sentence {number} dropped: it cites no provided source")
    return CitationCheck(sentences=kept_sentences, problems=problems)
