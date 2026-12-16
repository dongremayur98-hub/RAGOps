"""Which questions go to the agent (P7): a free, offline check, so simple questions keep the
single-pass pipeline's speed and cost.

A question is complex when it compares two things, asks two questions at once, or describes
what to look up through another fact ("the official who must ..."). The check only reads
the question's words; the golden sets measure how well it sorts them.
"""

import re

COMPARISON = re.compile(
    r"\b(compare[ds]?|comparison|differences?|differ|versus|vs\.?|both"
    r"|longer|shorter|higher|lower|larger|smaller|how many more|how much more|each)\b",
    re.IGNORECASE,
)
# "..., and how many ...": a second question joined to the first.
SECOND_QUESTION = re.compile(
    r"\band (?:at )?(?:how|what|which|when|where|who|whose|is|are|does|do|can)\b",
    re.IGNORECASE,
)
# "the official who must ...", "the members of Congress who ...": a fact found through another.
INDIRECT_SUBJECT = re.compile(
    r"\bthe (?:\w+ ){0,3}(?:official|officials|person|people|members|office|agency|document"
    r"|form|employees?) (?:\w+ ){0,3}(?:who|that|whose|which) (?:must|is|are|has|have|was)\b",
    re.IGNORECASE,
)


# True when the question should go to the agent.
def is_complex(question: str) -> bool:
    if question.count("?") >= 2:
        return True
    for pattern in (COMPARISON, SECOND_QUESTION, INDIRECT_SUBJECT):
        if pattern.search(question):
            return True
    return False
