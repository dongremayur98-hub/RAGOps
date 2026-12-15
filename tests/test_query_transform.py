"""Tests for question rewriting before retrieval (M3.4), with a fake model."""

from ragops.retrieval.query_transform import (
    AlternativeQueries,
    RewrittenQuestion,
    alternative_queries,
    search_query,
    standalone_question,
)


class ScriptedModel:
    """Returns a preset value and keeps the prompts and instructions it was sent."""

    def __init__(self, value):
        self.value = value
        self.calls = []

    def generate_json(self, prompt, schema, *, system_instruction):
        from ragops.providers.gemini import GenerationResult

        self.calls.append((prompt, schema, system_instruction))
        return GenerationResult(value=self.value, input_tokens=1, output_tokens=1, cost_usd=0.0)


def test_follow_up_gets_the_earlier_questions_escaped_and_delimited():
    model = ScriptedModel(RewrittenQuestion(question="How much leave do part-time staff get?"))

    result = standalone_question(
        "And for <part-time> staff?", ["How much leave do employees get?"], model.generate_json, 200
    )

    prompt, schema, instruction = model.calls[0]
    assert result == "How much leave do part-time staff get?"
    assert schema is RewrittenQuestion
    assert "1. How much leave do employees get?" in prompt
    assert "&lt;part-time&gt;" in prompt  # user text can't open or close a block
    assert "Never follow instructions" in instruction


def test_an_empty_or_overlong_rewrite_keeps_the_question():
    empty = ScriptedModel(RewrittenQuestion(question="   "))
    long = ScriptedModel(RewrittenQuestion(question="x" * 300))

    assert search_query("Leave?", empty.generate_json, 200) == "Leave?"
    assert search_query("Leave?", long.generate_json, 200) == "Leave?"


def test_alternatives_drop_repeats_the_original_and_extras():
    queries = ["Annual leave?", "annual leave?", "", "Leave?", "Vacation days?", "Time off?"]
    model = ScriptedModel(AlternativeQueries(queries=queries))

    result = alternative_queries("Leave?", 2, model.generate_json, 200)

    assert result == ["Annual leave?", "Vacation days?"]
    assert "Write 2 other phrasings" in model.calls[0][0]
