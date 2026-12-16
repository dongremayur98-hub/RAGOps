"""Tests for the agent (P7): the router, each path through the graph, its bounds, and the
service sending complex questions to it inside the caller's scope. All offline: the model is
a ScriptedLLM that answers each schema from a queue, and searches are plain functions."""

import json
from pathlib import Path

import pytest

from ragops.agents.budget import AgentBudget, AgentBudgetExceededError
from ragops.agents.graph import build_agent_graph
from ragops.agents.nodes import (
    CitationOutsideSearchError,
    EvidenceGrade,
    SubQuestions,
    merged_context,
    validate,
)
from ragops.agents.router import is_complex
from ragops.auth.access import AccessContext, operator_access
from ragops.config import Settings
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.evaluation.golden import load_golden_items
from ragops.generation.answer import ModelAnswer, ModelSentence, answer_question
from ragops.models import Answer, Citation, RetrievedChunk
from ragops.providers.gemini import GenerationResult
from ragops.retrieval.query_transform import RewrittenQuestion

OPERATOR = operator_access()


class ScriptedLLM:
    """Answers each structured-output schema from its own queue (the last value repeats), and
    records every call's schema and prompt."""

    def __init__(self, **values):
        self.values = {
            SubQuestions: [SubQuestions(questions=["Senate term?", "House term?"])],
            EvidenceGrade: [EvidenceGrade(answered=True, next_query="")],
            RewrittenQuestion: [RewrittenQuestion(question="rewritten query")],
            ModelAnswer: [
                ModelAnswer(
                    answer_found=True,
                    sentences=[
                        ModelSentence(text="Six years against two.", source_ids=["S1", "S2"])
                    ],
                )
            ],
        }
        for queue in values.values():
            self.values[queue[0].__class__] = queue
        self.calls = []

    def __call__(self, prompt, schema, *, system_instruction, images=None):
        self.calls.append((schema, prompt))
        queue = self.values[schema]
        value = queue.pop(0) if len(queue) > 1 else queue[0]
        return GenerationResult(value=value, input_tokens=10, output_tokens=5, cost_usd=0.001)

    def count(self, schema) -> int:
        return sum(1 for called, _ in self.calls if called is schema)


def chunk(chunk_id, similarity=0.9, text=None):
    return RetrievedChunk(
        chunk_id, "doc", "c.pdf", "C", 1, 0, text or f"text of {chunk_id}", similarity
    )


class Searches:
    """A search function: each query's results from a table, and every query it was asked."""

    def __init__(self, results):
        self.results = results
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        return self.results.get(query, [])


def settings(**overrides):
    values = {"gemini_api_key": "test-key", "min_similarity_to_answer": 0.5, "agent_mode": "always"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def run(llm, searches, **overrides):
    config = settings(**overrides)

    def answer(question, context, generate_json):
        return answer_question(question, context, config, generate_json)

    graph = build_agent_graph(config, searches, llm, answer)
    return graph.invoke({"question": "How much longer is a Senate term than a House term?"})


def test_the_router_sends_the_multihop_subset_to_the_agent_and_keeps_simple_questions():
    multihop = load_golden_items(Path("eval/datasets/golden_multihop_v1.jsonl"))
    assert all(is_complex(item.question) for item in multihop)

    simple_types = {"factoid", "numeric", "table", "unanswerable"}
    simple = [
        item
        for item in load_golden_items(Path("eval/datasets/golden_v1.jsonl"))
        if item.type in simple_types
    ]
    kept = sum(1 for item in simple if not is_complex(item.question))
    assert kept / len(simple) >= 0.8
    assert not is_complex("How many weeks of FMLA leave can an employee take?")
    assert is_complex("Compare the leave rules of the two guides.")


# Both sub-questions are answered at once: two searches, two grades, one answer citing
# evidence of each side, and the usage of every call added up.
def test_a_comparison_is_split_searched_graded_and_answered():
    llm = ScriptedLLM()
    searches = Searches({"Senate term?": [chunk("s1")], "House term?": [chunk("h1")]})

    state = run(llm, searches)

    assert searches.queries == ["Senate term?", "House term?"]
    assert llm.count(EvidenceGrade) == 2
    assert llm.count(RewrittenQuestion) == 0
    answer = state["answer"]
    assert answer.answer_found
    assert {citation.chunk_id for citation in answer.citations} == {"s1", "h1"}
    assert state["uncited"] == []
    assert (state["llm_calls"], state["cost_usd"]) == (4, pytest.approx(0.004))
    assert (state["input_tokens"], state["output_tokens"]) == (40, 20)


# A multi-hop retry: the grader says the passages don't answer the second sub-question and
# suggests a query naming the office the first one revealed; that query is searched next.
def test_a_missing_fact_is_searched_again_with_the_graders_query():
    llm = ScriptedLLM(
        grades=[
            EvidenceGrade(answered=True, next_query=""),
            EvidenceGrade(answered=False, next_query="Senator term of office years"),
            EvidenceGrade(answered=True, next_query=""),
        ]
    )
    searches = Searches(
        {
            "Senate term?": [chunk("age")],
            "House term?": [chunk("vague", 0.6)],
            "Senator term of office years": [chunk("term")],
        }
    )

    state = run(llm, searches)

    assert searches.queries == ["Senate term?", "House term?", "Senator term of office years"]
    assert state["rewrites"] == 1 and state["pending"] == []
    assert {citation.chunk_id for citation in state["answer"].citations} == {"age", "term"}
    # The grader saw the fact found for the first sub-question while grading the second.
    second_grade_prompt = [prompt for schema, prompt in llm.calls if schema is EvidenceGrade][1]
    assert '<fact id="F1">\ntext of age' in second_grade_prompt


# A grader that always says "insufficient" can't loop: retries stop at agent_max_rewrites,
# and the answer is made from what was found.
@pytest.mark.parametrize("max_rewrites", [0, 1, 3])
def test_retries_are_bounded(max_rewrites):
    llm = ScriptedLLM(grades=[EvidenceGrade(answered=False, next_query="")])
    searches = Searches({})
    searches.results = {"Senate term?": [chunk("s1")], "House term?": [chunk("h1")]}
    searches.results["rewritten query"] = [chunk("r1")]

    state = run(
        llm,
        searches,
        agent_max_rewrites=max_rewrites,
        agent_max_tool_calls=20,
        agent_max_llm_calls=50,
    )

    assert state["rewrites"] == max_rewrites
    assert len(searches.queries) == 2 + 2 * max_rewrites
    assert llm.count(ModelAnswer) == 1


def test_searches_stop_at_max_tool_calls():
    llm = ScriptedLLM(
        subs=[SubQuestions(questions=["a?", "b?", "c?"])],
        grades=[EvidenceGrade(answered=False, next_query="")],
    )
    searches = Searches({"a?": [chunk("a")], "b?": [chunk("b")], "c?": [chunk("c")]})

    state = run(llm, searches, agent_max_tool_calls=4, agent_max_rewrites=3, agent_max_llm_calls=50)

    assert len(searches.queries) == state["tool_calls"] == 4


# Weak results are not worth a grading call; the sub-question goes straight to a retry.
def test_weak_results_are_retried_without_a_grading_call():
    llm = ScriptedLLM(subs=[SubQuestions(questions=["Senate term?"])])
    searches = Searches({"Senate term?": [chunk("weak", 0.2)], "rewritten query": [chunk("s1")]})

    state = run(llm, searches)

    assert searches.queries == ["Senate term?", "rewritten query"]
    assert llm.count(EvidenceGrade) == 1  # only after the retry found a good passage
    assert state["answer"].answer_found


# An empty, overlong or repeated decomposition falls back to the question itself; the count
# is capped.
def test_decomposition_is_cleaned_and_capped():
    llm = ScriptedLLM(subs=[SubQuestions(questions=["", "x" * 3000, "   "])])
    searches = Searches({})

    state = run(llm, searches)

    assert state["sub_questions"] == ["How much longer is a Senate term than a House term?"]
    assert state["answer"].abstain_reason == "no_sources"

    many = ScriptedLLM(subs=[SubQuestions(questions=["a?", "A?", "b?", "c?", "d?"])])
    state = run(many, Searches({}), agent_max_sub_questions=2)
    assert state["sub_questions"] == ["a?", "b?"]


def test_context_takes_turns_between_sub_questions():
    found = [[chunk("a1"), chunk("a2"), chunk("a3")], [chunk("b1"), chunk("a1")]]

    merged = merged_context(found)

    assert [item.chunk_id for item in merged] == ["a1", "b1", "a2", "a3"]


def test_validate_refuses_a_citation_no_search_returned():
    answer = Answer(
        answer_found=True,
        sentences=[],
        citations=[Citation("S1", "elsewhere", "doc", "c.pdf", "C", 1)],
        sources=[],
        abstain_reason=None,
        citation_problems=[],
        prompt_version="answer-v1",
    )

    with pytest.raises(CitationOutsideSearchError):
        validate({"found": [[chunk("s1")]], "pending": [], "answer": answer})


# The service: in auto mode a comparison goes to the agent and a simple question doesn't;
# the trace says which, and the answer carries the agent's whole usage.
def test_the_service_routes_complex_questions_to_the_agent(fake_service, make_pdf):
    text = "Senators serve six years. Representatives serve two years."
    fake_service.ingest(OPERATOR, make_pdf([text]), "terms.pdf")
    llm = ScriptedLLM(
        subs=[SubQuestions(questions=[text])],
        answers=[
            ModelAnswer(
                answer_found=True, sentences=[ModelSentence(text="Four.", source_ids=["S1"])]
            )
        ],
    )
    fake_service.generate_json = llm
    fake_service.settings = fake_service.settings.model_copy(update={"agent_mode": "auto"})

    complex_answer = fake_service.ask(
        OPERATOR, "How much longer is a Senate term than a House term?"
    )
    simple_answer = fake_service.ask(OPERATOR, text)

    assert complex_answer.answer_found and simple_answer.answer_found
    assert complex_answer.cost_usd == pytest.approx(0.003)  # decompose, grade, answer
    routes = []
    for path in sorted(fake_service.traces.folder.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            routes.append(json.loads(line)["route"])
    assert routes == ["agent", "single_pass"]


# The agent searches only what the caller may read: a viewer without grants finds nothing,
# whatever the sub-questions ask.
def test_the_agent_searches_only_the_callers_documents(fake_service, make_pdf):
    text = "Senators serve six years."
    fake_service.ingest(OPERATOR, make_pdf([text]), "terms.pdf")
    llm = ScriptedLLM(subs=[SubQuestions(questions=[text, "anything else"])])
    fake_service.generate_json = llm
    fake_service.settings = fake_service.settings.model_copy(update={"agent_mode": "always"})
    stranger = AccessContext(DEFAULT_TENANT_ID, "00000000-0000-4000-8000-00000000c001", "viewer")

    answer = fake_service.ask(stranger, text)

    assert not answer.answer_found and answer.sources == []
    assert llm.count(ModelAnswer) == 0


# --- M7.3: one question's budget ---


# A grader that never says "answered", rewrites allowed: the 7th model call is past 70% of
# a 10-call budget, so exploring stops and the answer is made from what was found.
def test_exploring_stops_at_70_percent_of_the_budget_and_the_answer_uses_the_rest():
    llm = ScriptedLLM(grades=[EvidenceGrade(answered=False, next_query="")])
    searches = Searches(
        {
            "Senate term?": [chunk("s1")],
            "House term?": [chunk("h1")],
            "rewritten query": [chunk("r1")],
        }
    )

    state = run(llm, searches, agent_max_rewrites=3, agent_max_tool_calls=20)

    assert state["budget_stop"] == "llm_calls"
    assert state["rewrites"] < 3
    assert state["answer"].answer_found
    assert state["llm_calls"] <= 10


def test_a_model_call_past_the_hard_limit_raises():
    llm = ScriptedLLM()
    searches = Searches({"Senate term?": [chunk("s1")], "House term?": [chunk("h1")]})

    with pytest.raises(AgentBudgetExceededError) as stopped:
        run(llm, searches, agent_max_cost_usd=0.0015)  # decompose + 1 grade = 0.002

    assert stopped.value.limit == "cost"
    assert stopped.value.cost_usd == pytest.approx(0.002)  # what it had spent when it stopped
    assert llm.count(ModelAnswer) == 0  # nothing was spent on an answer it could not afford


def test_the_token_limit_is_enforced():
    llm = ScriptedLLM()
    inner = llm.__call__

    def heavy(prompt, schema, **kwargs):  # every call reports 600 tokens
        result = inner(prompt, schema, **kwargs)
        return GenerationResult(result.value, 400, 200, result.cost_usd)

    searches = Searches({"Senate term?": [chunk("s1")], "House term?": [chunk("h1")]})

    with pytest.raises(AgentBudgetExceededError) as stopped:
        run(heavy, searches, agent_max_tokens=1_000)

    assert stopped.value.limit == "tokens"


def test_the_clock_stops_searching():
    config = settings(agent_timeout_seconds=1)
    ticks = iter(range(0, 100, 2))  # each reading moves 2 seconds
    budget = AgentBudget(config, clock=lambda: next(ticks))
    llm = ScriptedLLM()

    def answer(question, context, generate_json):
        return answer_question(question, context, config, generate_json)

    graph = build_agent_graph(config, Searches({}), llm, answer, budget=budget)
    with pytest.raises(AgentBudgetExceededError) as stopped:
        graph.invoke({"question": "How much longer is a Senate term than a House term?"})

    assert stopped.value.limit == "time"


def test_the_recursion_limit_ends_a_loop():
    from langgraph.errors import GraphRecursionError

    llm = ScriptedLLM(grades=[EvidenceGrade(answered=False, next_query="")])
    searches = Searches({"Senate term?": [chunk("s1")], "House term?": [chunk("h1")]})
    config = settings(agent_max_rewrites=3, agent_max_tool_calls=20, agent_max_llm_calls=50)

    def answer(question, context, generate_json):
        return answer_question(question, context, config, generate_json)

    graph = build_agent_graph(config, searches, llm, answer)
    with pytest.raises(GraphRecursionError):
        graph.invoke({"question": "q"}, {"recursion_limit": 6})
