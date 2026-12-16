"""An in-process cache of answers to questions asked before (M8.3, ADR-0023).

Only an exact repeat is served from it (same tenant, same readable documents and versions,
same question after cleaning, same answer-changing settings), so it saves the embedding and
generation calls of a repeated question and is never a guess. It lives in this process's
memory only (one replica, as the blueprint plans), so a restart empties it and nothing
about a document is written anywhere new.
"""

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from ragops.config import Settings
from ragops.generation.prompts import PROMPT_VERSION
from ragops.retrieval.query_transform import QUERY_TRANSFORM_PROMPT_VERSION

# The settings that change what an answer says. A setting left out (a rate limit, a cap, a
# timeout) cannot change the answer's text, so changing it keeps the cache.
ANSWER_AFFECTING_SETTINGS = (
    "generation_model",
    "generation_max_output_tokens",
    "generation_thinking_level",
    "embedding_model",
    "embedding_dimensions",
    "chunk_size_tokens",
    "chunk_overlap_tokens",
    "retrieval_top_k",
    "retrieval_strategy",
    "fusion_candidates",
    "rrf_k",
    "fusion_alpha",
    "reranker",
    "rerank_model",
    "rerank_candidates",
    "query_transform",
    "context_expansion",
    "agent_mode",
    "agent_max_sub_questions",
    "agent_max_rewrites",
    "agent_max_tool_calls",
    "agent_max_llm_calls",
    "agent_max_tokens",
    "agent_max_cost_usd",
    "agent_timeout_seconds",
    "agent_recursion_limit",
    "agent_clarification",
    "min_similarity_to_answer",
    "max_context_tokens",
)


# A short fingerprint of the answer-changing settings and the prompt versions.
def config_fingerprint(settings: Settings) -> str:
    values = {name: getattr(settings, name) for name in ANSWER_AFFECTING_SETTINGS}
    values["prompt_version"] = PROMPT_VERSION
    values["query_prompt_version"] = QUERY_TRANSFORM_PROMPT_VERSION
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


# The cache key of one question. versions maps every document the caller may read to its
# current version id, so a new upload, a new version, a deletion or a changed permission
# changes the key and the old answer is never served for it. Case and spacing of the
# question do not matter.
def answer_cache_key(
    tenant_id: str, versions: dict[str, str], question: str, fingerprint: str
) -> str:
    normalized_question = " ".join(question.lower().split())
    parts = {
        "tenant": tenant_id,
        "versions": sorted(versions.items()),
        "question": normalized_question,
        "config": fingerprint,
    }
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


class AnswerCache:
    """A least-recently-used map with a time limit; max_entries of 0 turns it off."""

    def __init__(
        self,
        max_entries: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()  # sync routes run in a thread pool

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0

    # The value stored under the key, or None when absent or older than the time limit.
    def get(self, key: str):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            stored_at, value = entry
            if self._clock() - stored_at > self.ttl_seconds:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return value

    # Stores a value, dropping the least recently used ones past max_entries.
    def put(self, key: str, value) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = (self._clock(), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
