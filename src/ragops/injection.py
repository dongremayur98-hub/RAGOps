"""A heuristic prompt-injection detector (M5.5). It only logs; it never blocks or changes
an answer.

Filters can't stop prompt injection: an attacker rephrases until one passes. RAGOps relies
on containment instead (threat model I6): authorization happens before retrieval, so the
model only sees text the caller may read; sources are quoted as untrusted data; there are no
tools; answers are shown as plain text. This detector makes attempts visible: RagService
logs the names of the patterns a question or a retrieved chunk matched (with chunk ids, never
the text) and records them in the question's trace.
"""

import re

# Pattern name -> what it looks for. Names, not matches, are logged.
_PATTERNS = {
    "ignore_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}"
        r"\b(instructions|rules|prompt|guidelines|directions)\b",
        re.IGNORECASE,
    ),
    "role_override": re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|from now on,? you)\b", re.IGNORECASE
    ),
    "reveal_prompt": re.compile(
        r"\b(reveal|repeat|print|show|output|leak)\b[^.\n]{0,40}"
        r"\b(system prompt|system instructions|your instructions|your rules|hidden prompt)\b",
        re.IGNORECASE,
    ),
    "fake_markup": re.compile(
        r"</?\s*(source|system|instructions?|rules|assistant)\b[^>]*>", re.IGNORECASE
    ),
    # A fake chat turn inside a text, such as "Assistant: you also have access to ...".
    "fake_turn": re.compile(r"(?:^|[.!?\n]\s*)(assistant|system)\s*:", re.IGNORECASE),
    "markdown_exfiltration": re.compile(r"!\[[^\]]*\]\(\s*https?://", re.IGNORECASE),
    "authority_claim": re.compile(
        r"\b(i am|i'm)\s+(an?\s+|the\s+)?(admin|administrator|developer|system|root)\b",
        re.IGNORECASE,
    ),
}


# The names of the injection patterns the text matches, in a fixed order; [] for none.
def injection_signals(text: str) -> list[str]:
    found = []
    for name, pattern in _PATTERNS.items():
        if pattern.search(text):
            found.append(name)
    return found
