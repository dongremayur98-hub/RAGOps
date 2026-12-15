"""Gemini, called directly through google-genai (ADR-0004). The only module that imports it.

M1.3 adds document embedding. M1.4 adds query embedding and structured answers.

Three safeguards wrap every embedding request:
- the daily budget is checked first, and an exhausted budget stops the request (fail loudly);
- requests are paced by tokens per minute, so the free-tier quota isn't hit and retried;
- the response is checked: one vector per chunk, each of the configured size (ADR-0005).
"""

import math
import time
from collections.abc import Callable

from google import genai
from google.genai import types

from ragops.config import ModelPrice, Settings
from ragops.models import Chunk
from ragops.storage.usage_ledger import UsageLedger

EMBEDDING_CALL_KIND = "embedding"  # how embedding calls are labeled in the usage ledger

# Verified on 2026-12-15: 100 texts in one request give the same vectors as one at a time.
MAX_TEXTS_PER_EMBED_REQUEST = 100
# Room per chunk for the "title: ... | text: " prefix and for Gemini's tokenizer counting
# differently from the chunker's.
EXTRA_TOKENS_PER_CHUNK = 32
# Used only if a response has no token count: about 3 characters per token, slightly more
# tokens than English text usually has, so the estimate errs on the safe side.
CHARACTERS_PER_TOKEN_ESTIMATE = 3


class CostCapExceededError(RuntimeError):
    """Today's estimated spend has reached the daily budget, so no request was sent."""


class UnexpectedEmbeddingResponseError(RuntimeError):
    """Gemini returned the wrong number of vectors, or vectors of the wrong size."""


# Timeout and retries for every Gemini request. Each retry field is set explicitly, so an SDK
# upgrade can't change them silently. Waits of 5, 10, 20 and 40 seconds (about 75 seconds in
# all) are enough for a per-minute quota to refill.
def build_http_options() -> types.HttpOptions:
    return types.HttpOptions(
        timeout=60_000,  # milliseconds
        retry_options=types.HttpRetryOptions(
            attempts=5,  # including the first request
            initial_delay=5.0,
            max_delay=60.0,
            exp_base=2.0,
            jitter=1.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        ),
    )


# Creates the Gemini client. It makes no request until it is used.
def build_client(settings: Settings) -> genai.Client:
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        http_options=build_http_options(),
    )


# Turns token counts into an estimated paid-tier cost, so the budget cap already works when
# billing is switched on (free-tier calls cost nothing).
def estimate_cost_usd(price: ModelPrice, input_tokens: int, output_tokens: int) -> float:
    input_cost = input_tokens * price.input_usd_per_million_tokens
    output_cost = output_tokens * price.output_usd_per_million_tokens
    return (input_cost + output_cost) / 1_000_000


# How many chunks go in one request: as many as fit in one minute's token budget, at least
# 1 and at most 100. With the defaults, 30,000 // (512 + 32) = 55.
def chunks_per_request(settings: Settings) -> int:
    tokens_per_chunk = settings.chunk_size_tokens + EXTRA_TOKENS_PER_CHUNK
    fitting_chunks = settings.max_embed_tokens_per_minute // tokens_per_chunk
    return max(1, min(MAX_TEXTS_PER_EMBED_REQUEST, fitting_chunks))


# The text Gemini embeds for a chunk, in the document format gemini-embedding-2 expects.
def document_text_for_embedding(chunk: Chunk) -> str:
    return f"title: {chunk.title} | text: {chunk.text}"


class GeminiProvider:
    """Embeds chunks with Gemini, within the budget and the per-minute limits."""

    # sleep and monotonic are passed in so tests can check the waits without waiting.
    def __init__(
        self,
        client: genai.Client,
        settings: Settings,
        ledger: UsageLedger,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.settings = settings
        self.ledger = ledger
        self.sleep = sleep
        self.monotonic = monotonic
        self.chunks_per_request = chunks_per_request(settings)
        # The earliest moment (monotonic seconds) the next request may start. It is kept
        # between calls, so a folder of small documents is paced as one stream of requests.
        self.next_request_allowed_at = 0.0

    # Returns one vector per chunk, in the same order as the chunks.
    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(chunks), self.chunks_per_request):
            batch = chunks[start : start + self.chunks_per_request]
            vectors.extend(self._embed_batch(batch))
        return vectors

    # Sends one request: wait for our turn, check the budget, send, record, check the answer.
    def _embed_batch(self, batch: list[Chunk]) -> list[list[float]]:
        self._wait_for_turn()
        self._check_budget()

        texts = []
        contents = []
        for chunk in batch:
            text = document_text_for_embedding(chunk)
            texts.append(text)
            # One Content per text: a plain list of strings would return one averaged vector.
            contents.append(types.Content(parts=[types.Part(text=text)]))

        started_at = self.monotonic()
        response = self.client.models.embed_content(
            model=self.settings.embedding_model,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=self.settings.embedding_dimensions
            ),
        )

        # Record first: the request is billed even if its answer turns out to be unusable.
        input_tokens = self._input_tokens(response, texts)
        price = self.settings.model_prices[self.settings.embedding_model]
        self.ledger.record(
            EMBEDDING_CALL_KIND,
            self.settings.embedding_model,
            input_tokens,
            0,
            estimate_cost_usd(price, input_tokens, 0),
        )
        self.next_request_allowed_at = started_at + self._seconds_between_requests(input_tokens)

        return self._checked_vectors(response, len(batch))

    # Sleeps until the next request may start, if that moment hasn't come yet.
    def _wait_for_turn(self) -> None:
        seconds_to_wait = self.next_request_allowed_at - self.monotonic()
        if seconds_to_wait > 0:
            self.sleep(seconds_to_wait)

    # Refuses to send anything once today's estimated spend has reached the daily budget.
    def _check_budget(self) -> None:
        spent = self.ledger.spent_today_usd()
        budget = self.settings.daily_budget_usd
        if spent >= budget:
            raise CostCapExceededError(
                f"today's estimated spend ${spent:.4f} has reached the daily budget"
                f" ${budget:.2f}; raise RAGOPS_DAILY_BUDGET_USD or wait until tomorrow (UTC)"
            )

    # The gap after a request that keeps us within both per-minute limits.
    def _seconds_between_requests(self, input_tokens: int) -> float:
        request_gap = 60 / self.settings.max_embed_requests_per_minute
        token_gap = 60 * input_tokens / self.settings.max_embed_tokens_per_minute
        return max(request_gap, token_gap)

    # The request's token count from Gemini, or an estimate if the response has none.
    # Counting it as 0 would silently switch off both the budget cap and the pacing.
    def _input_tokens(self, response: types.EmbedContentResponse, texts: list[str]) -> int:
        usage = response.usage_metadata
        if usage is not None and usage.prompt_token_count:
            return usage.prompt_token_count
        total_characters = 0
        for text in texts:
            total_characters += len(text)
        return math.ceil(total_characters / CHARACTERS_PER_TOKEN_ESTIMATE)

    # Returns the vectors after checking there is one per text, each of the configured size.
    def _checked_vectors(
        self, response: types.EmbedContentResponse, expected_count: int
    ) -> list[list[float]]:
        embeddings = response.embeddings or []
        if len(embeddings) != expected_count:
            raise UnexpectedEmbeddingResponseError(
                f"Gemini returned {len(embeddings)} vectors for {expected_count} texts"
            )
        vectors = []
        for embedding in embeddings:
            values = list(embedding.values or [])
            if len(values) != self.settings.embedding_dimensions:
                raise UnexpectedEmbeddingResponseError(
                    f"Gemini returned a vector of {len(values)} values; expected"
                    f" {self.settings.embedding_dimensions}"
                )
            vectors.append(values)
        return vectors
