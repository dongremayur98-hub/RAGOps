"""The agent's graph (P7): decompose → retrieve → grade → (rewrite → retrieve)* → synthesize →
validate. Built per question from injected parts, like Lead Finder's build_graph.
"""

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from ragops.agents.budget import AgentBudget
from ragops.agents.nodes import (
    make_decompose,
    make_grade,
    make_retrieve,
    make_rewrite,
    make_synthesize,
    validate,
)
from ragops.agents.state import AgentState
from ragops.config import Settings
from ragops.models import Answer, RetrievedChunk


# After grading: retry the pending sub-questions while rewrites and searches remain, else
# answer with what was found.
def _after_grade(settings: Settings):
    def route(state: AgentState) -> str:
        retries_left = state["rewrites"] < settings.agent_max_rewrites
        searches_left = state["tool_calls"] < settings.agent_max_tool_calls
        if state["pending"] and retries_left and searches_left and not state["budget_stop"]:
            return "rewrite"
        return "synthesize"

    return route


# The compiled graph. search(query) is the caller's authorized retrieval; answer(question,
# context, generate_json) is the single-pass answer step; generate_json is the model.
def build_agent_graph(
    settings: Settings,
    search: Callable[[str], list[RetrievedChunk]],
    generate_json: Callable,
    answer: Callable[[str, list[RetrievedChunk], Callable], Answer],
    checkpointer=None,
    budget: AgentBudget | None = None,
):
    max_chars = settings.max_question_chars
    budget = budget or AgentBudget(settings)
    builder = StateGraph(AgentState)
    builder.add_node(
        "decompose",
        make_decompose(generate_json, settings.agent_max_sub_questions, max_chars, budget),
    )
    builder.add_node("retrieve", make_retrieve(search, settings.agent_max_tool_calls, budget))
    builder.add_node(
        "grade", make_grade(generate_json, settings.min_similarity_to_answer, max_chars, budget)
    )
    builder.add_node("rewrite", make_rewrite(generate_json, max_chars, budget))
    builder.add_node("synthesize", make_synthesize(answer, generate_json, budget))
    builder.add_node("validate", validate)
    builder.add_edge(START, "decompose")
    builder.add_edge("decompose", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges("grade", _after_grade(settings), ["rewrite", "synthesize"])
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("synthesize", "validate")
    builder.add_edge("validate", END)
    return builder.compile(checkpointer=checkpointer)
