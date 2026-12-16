"""What one complex question carries from node to node (P7).

Keys without a reducer are replaced by a node's update; the usage counters are added up, so
each node reports only what it spent.
"""

import operator
from typing import Annotated, TypedDict

from ragops.models import Answer, RetrievedChunk


class AgentState(TypedDict, total=False):
    question: str  # the cleaned question, as asked
    sub_questions: list[str]  # from decompose; at least one
    queries: list[str]  # what to search next for each sub-question (rewritten on retry)
    found: list[list[RetrievedChunk]]  # the latest search results of each sub-question
    pending: list[int]  # sub-questions still without enough evidence
    next_queries: list[str]  # the grader's suggestions, one per sub-question ("" for none)
    rewrites: int  # rewrite rounds done
    tool_calls: int  # searches run
    llm_calls: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    cost_usd: Annotated[float, operator.add]
    budget_stop: str  # the limit that ended exploring early ("" when none did)
    answer: Answer  # from synthesize
    uncited: list[int]  # answered sub-questions whose evidence the answer doesn't cite
