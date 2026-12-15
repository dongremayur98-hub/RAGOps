"""Tests for answering: the abstention gate, context selection and citation mapping."""

from ragops.config import Settings
from ragops.generation.answer import ModelAnswer, ModelSentence, answer_question, select_context
from ragops.models import RetrievedChunk

SETTINGS = Settings(_env_file=None, gemini_api_key="fake-key", min_similarity_to_answer=0.5)


def make_retrieved(index, similarity=0.8, text=None, page_number=None):
    return RetrievedChunk(
        chunk_id=f"doc-1:{index + 1}:0",
        document_id="doc-1",
        filename="leave.pdf",
        title="Leave Policy",
        page_number=page_number or index + 1,
        chunk_index=0,
        text=text or f"Fact number {index}.",
        similarity=similarity,
    )


def test_no_sources_abstains_without_calling_the_llm(fake_llm):
    answer = answer_question("Q?", [], SETTINGS, fake_llm.generate_json)

    assert answer.answer_found is False
    assert answer.abstain_reason == "no_sources"
    assert fake_llm.prompts == []


# The abstention gate: weak evidence means "I don't know", and saves the LLM call.
def test_low_similarity_abstains_without_calling_the_llm(fake_llm):
    retrieved = [make_retrieved(0, similarity=0.49), make_retrieved(1, similarity=0.3)]

    answer = answer_question("Q?", retrieved, SETTINGS, fake_llm.generate_json)

    assert answer.abstain_reason == "low_similarity"
    assert answer.sources == retrieved  # still shown, so the user can see what was found
    assert fake_llm.prompts == []


def test_cited_answer_maps_source_ids_to_file_and_page(fake_llm):
    retrieved = [make_retrieved(0, page_number=4), make_retrieved(1, page_number=9)]
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[ModelSentence(text="Leave is paid.", source_ids=["S2"])],
    )

    answer = answer_question("Is leave paid?", retrieved, SETTINGS, fake_llm.generate_json)

    assert answer.answer_found is True
    assert answer.abstain_reason is None
    assert [sentence.text for sentence in answer.sentences] == ["Leave is paid."]
    assert len(answer.citations) == 1
    citation = answer.citations[0]
    assert (citation.source_id, citation.filename, citation.page_number) == ("S2", "leave.pdf", 9)
    assert answer.input_tokens == 100
    assert "Is leave paid?" in fake_llm.prompts[0]


def test_model_saying_not_found_abstains(fake_llm):
    fake_llm.answer = ModelAnswer(answer_found=False, sentences=[])

    answer = answer_question("Q?", [make_retrieved(0)], SETTINGS, fake_llm.generate_json)

    assert answer.answer_found is False
    assert answer.abstain_reason == "model_found_no_answer"


# If every sentence cites a source that wasn't given, nothing grounded is left to show.
def test_answer_with_only_invalid_citations_abstains(fake_llm):
    fake_llm.answer = ModelAnswer(
        answer_found=True, sentences=[ModelSentence(text="Made up.", source_ids=["S9"])]
    )

    answer = answer_question("Q?", [make_retrieved(0)], SETTINGS, fake_llm.generate_json)

    assert answer.answer_found is False
    assert answer.abstain_reason == "no_cited_sentences"
    assert answer.sentences == []
    assert answer.citation_problems


def test_context_drops_duplicate_texts_and_keeps_order():
    retrieved = [
        make_retrieved(0, text="Same text."),
        make_retrieved(1, text="Other text."),
        make_retrieved(2, text="Same text."),
    ]

    context = select_context(retrieved, max_context_tokens=1000)

    assert [chunk.chunk_id for chunk in context] == ["doc-1:1:0", "doc-1:2:0"]


# 400 characters is about 100 tokens, so a 250-token budget fits two of them.
def test_context_stops_at_the_token_budget():
    retrieved = [make_retrieved(index, text=str(index) * 400) for index in range(4)]

    context = select_context(retrieved, max_context_tokens=250)

    assert len(context) == 2
