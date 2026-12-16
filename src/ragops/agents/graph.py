"""The agent's graphs (P7): decompose → [clarify] on the front, then retrieve → grade →
(rewrite → retrieve)* → synthesize → validate on the back. Built per question from injected
parts, like Lead Finder's build_graph.

Two graphs, not one, so that the only graph with a checkpointer (the front) can never hold a
document's text: it decomposes and may pause to ask the user, and has no node that searches
(ADR-0028). The back graph reads documents and is never checkpointed.
"""

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from ragops.agents.budget import AgentBudget
from ragops.agents.nodes import (
    make_clarify,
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

# The key LangGraph adds to a result when the graph paused.
INTERRUPT_KEY = "__interrupt__"


class ClarificationRequested(Exception):
    """The agent paused to ask the user something. Raised by the service, carried to the API."""

    def __init__(self, clarification_id: str, question: str):
        super().__init__("the agent needs the user to clarify the question")
        self.clarification_id = clarification_id
        self.question = question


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


# After decomposing: ask the user when the model found the question ambiguous (and may ask).
def _after_decompose(state: AgentState) -> str:
    return "clarify" if state.get("clarifying_question") else END


class AgentGraph:
    """The two graphs run one after the other. invoke() returns the final state, or, when the
    front graph paused, its state with INTERRUPT_KEY (the back graph is not run); resume()
    continues a paused run with the user's reply."""

    def __init__(self, front, back):
        self.front = front
        self.back = back

    def invoke(self, inputs, config: dict | None = None) -> dict:
        state = self.front.invoke(inputs, config)
        if INTERRUPT_KEY in state:
            return state
        return self.back.invoke(state, config)

    # Continues the run paused under config's thread_id with the user's reply.
    def resume(self, reply: str, config: dict) -> dict:
        return self.invoke(Command(resume=reply), config)


# The compiled graphs. search(query) is the caller's authorized retrieval; answer(question,
# context, generate_json) is the single-pass answer step; generate_json is the model. With
# clarification on, the front graph may pause; that needs a checkpointer (and a thread_id in
# the config of every invoke), which only the front graph gets.
def build_agent_graph(
    settings: Settings,
    search: Callable[[str], list[RetrievedChunk]],
    generate_json: Callable,
    answer: Callable[[str, list[RetrievedChunk], Callable], Answer],
    checkpointer=None,
    budget: AgentBudget | None = None,
    clarification: bool = False,
) -> AgentGraph:
    if clarification and checkpointer is None:
        raise ValueError("pausing to ask the user needs a checkpointer")
    max_chars = settings.max_question_chars
    budget = budget or AgentBudget(settings)

    front = StateGraph(AgentState)
    front.add_node(
        "decompose",
        make_decompose(
            generate_json, settings.agent_max_sub_questions, max_chars, budget, clarification
        ),
    )
    front.add_node("clarify", make_clarify(max_chars))
    front.add_edge(START, "decompose")
    front.add_conditional_edges("decompose", _after_decompose, ["clarify", END])
    front.add_edge("clarify", "decompose")

    back = StateGraph(AgentState)
    back.add_node("retrieve", make_retrieve(search, settings.agent_max_tool_calls, budget))
    back.add_node(
        "grade", make_grade(generate_json, settings.min_similarity_to_answer, max_chars, budget)
    )
    back.add_node("rewrite", make_rewrite(generate_json, max_chars, budget))
    back.add_node("synthesize", make_synthesize(answer, generate_json, budget))
    back.add_node("validate", validate)
    back.add_edge(START, "retrieve")
    back.add_edge("retrieve", "grade")
    back.add_conditional_edges("grade", _after_grade(settings), ["rewrite", "synthesize"])
    back.add_edge("rewrite", "retrieve")
    back.add_edge("synthesize", "validate")
    back.add_edge("validate", END)
    return AgentGraph(front.compile(checkpointer=checkpointer), back.compile())
