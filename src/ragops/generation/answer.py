"""Turns retrieved chunks into a grounded answer, or an honest "I don't know".

1. Abstention gate: no chunks, or the best one too dissimilar → abstain, no LLM call.
2. Context: drop duplicate texts, keep the ranking order, stay within a token budget.
3. Ask the model for JSON: {answer_found, sentences: [{text, source_ids}]}.
4. Validate citations; if no cited sentence survives, abstain.
"""

import math
from collections.abc import Callable

from pydantic import BaseModel

from ragops.config import Settings
from ragops.generation.citations import validate_citations
from ragops.generation.prompts import (
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    build_answer_prompt,
    source_id,
)
from ragops.models import Answer, AnswerSentence, Citation, RetrievedChunk

CHARACTERS_PER_TOKEN_ESTIMATE = 4  # English text averages about 4 characters per token


class ModelSentence(BaseModel):
    """One sentence as the model returns it."""

    text: str
    source_ids: list[str]


class ModelAnswer(BaseModel):
    """The JSON shape the model must return (passed to Gemini as the response schema)."""

    answer_found: bool
    sentences: list[ModelSentence]


# How much two texts share, from 0 to 1: the shared words divided by all the words used.
def _word_overlap(first_text: str, second_text: str) -> float:
    first_words = set(first_text.lower().split())
    second_words = set(second_text.lower().split())
    if not first_words or not second_words:
        return 0.0
    return len(first_words & second_words) / len(first_words | second_words)


# Picks the chunks to send: duplicates are dropped (the same text twice, or, when
# near_duplicate_similarity is below 1, a text sharing that much of its words with a kept
# chunk), the ranking order is kept, and chunks are added until the estimated token budget is
# used. The first chunk is always kept, so a question with any source gets at least one.
def select_context(
    retrieved: list[RetrievedChunk],
    max_context_tokens: int,
    near_duplicate_similarity: float = 1.0,
) -> list[RetrievedChunk]:
    selected = []
    seen_texts = set()
    used_tokens = 0
    for chunk in retrieved:
        normalized_text = chunk.text.strip()
        if normalized_text in seen_texts:
            continue
        if near_duplicate_similarity < 1.0 and any(
            _word_overlap(normalized_text, kept.text) >= near_duplicate_similarity
            for kept in selected
        ):
            continue
        estimated_tokens = math.ceil(len(chunk.text) / CHARACTERS_PER_TOKEN_ESTIMATE)
        if selected and used_tokens + estimated_tokens > max_context_tokens:
            break
        selected.append(chunk)
        seen_texts.add(normalized_text)
        used_tokens += estimated_tokens
    return selected


# An Answer that says "I don't know", with the reason and the sources that were found.
def _abstain(reason: str, sources: list[RetrievedChunk], **usage) -> Answer:
    return Answer(
        answer_found=False,
        sentences=[],
        citations=[],
        sources=sources,
        abstain_reason=reason,
        citation_problems=usage.pop("citation_problems", []),
        prompt_version=PROMPT_VERSION,
        **usage,
    )


# Answers one question from the retrieved chunks (best ranked first). generate_json is the
# Gemini provider's method, or a FakeLLM's in tests. The abstention gate looks only at the
# retrieved chunks; context_candidates (the hits plus their neighbors) are what the prompt is
# built from, so adding neighbors can never lift a weak question over the gate.
def answer_question(
    question: str,
    retrieved: list[RetrievedChunk],
    settings: Settings,
    generate_json: Callable,
    context_candidates: list[RetrievedChunk] | None = None,
) -> Answer:
    if not retrieved:
        return _abstain("no_sources", [])
    best_similarity = max(chunk.similarity for chunk in retrieved)
    if best_similarity < settings.min_similarity_to_answer:
        return _abstain("low_similarity", retrieved)

    context = select_context(
        context_candidates or retrieved,
        settings.max_context_tokens,
        settings.near_duplicate_similarity,
    )
    result = generate_json(
        build_answer_prompt(question, context), ModelAnswer, system_instruction=SYSTEM_INSTRUCTION
    )
    usage = {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
    }
    model_answer = result.value
    if not model_answer.answer_found:
        return _abstain("model_found_no_answer", context, **usage)

    sources_by_id = {}
    for position, chunk in enumerate(context):
        sources_by_id[source_id(position)] = chunk
    sentences = []
    for model_sentence in model_answer.sentences:
        sentences.append(AnswerSentence(model_sentence.text, list(model_sentence.source_ids)))
    check = validate_citations(sentences, set(sources_by_id))
    if not check.sentences:
        return _abstain("no_cited_sentences", context, citation_problems=check.problems, **usage)

    # Each cited source once, in the order the answer first cites it.
    citations = []
    cited_ids = []
    for sentence in check.sentences:
        for cited_id in sentence.source_ids:
            if cited_id in cited_ids:
                continue
            cited_ids.append(cited_id)
            chunk = sources_by_id[cited_id]
            citations.append(
                Citation(
                    source_id=cited_id,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    title=chunk.title,
                    page_number=chunk.page_number,
                )
            )

    return Answer(
        answer_found=True,
        sentences=check.sentences,
        citations=citations,
        sources=context,
        abstain_reason=None,
        citation_problems=check.problems,
        prompt_version=PROMPT_VERSION,
        **usage,
    )
