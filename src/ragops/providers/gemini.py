"""Gemini, called directly through google-genai (ADR-0004). The only module that imports it.

It embeds documents and questions, generates structured (JSON) answers, and reads images
(P6: scanned pages and figures) into structured JSON.

Safeguards around every request:
- the daily budget is checked first, and an exhausted budget stops the request (fail loudly);
  generation also stops at the daily LLM call cap;
- embedding requests are paced by tokens per minute, so the free-tier quota isn't hit;
- every vector is kept in the embedding cache as soon as it arrives, and a text already in
  the cache is never sent again (the free tier embeds only 1,000 texts a day);
- every call is recorded in the usage ledger, and every response is checked (ADR-0005).
"""

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from ragops.config import ModelPrice, Settings
from ragops.db.tenancy import current_tenant_id
from ragops.models import Chunk
from ragops.storage.embedding_cache import EmbeddingCache
from ragops.storage.usage_ledger import LimitReached, UsageLedger

logger = logging.getLogger(__name__)

# How calls are labeled in the usage ledger.
EMBEDDING_CALL_KIND = "embedding"
QUERY_EMBEDDING_CALL_KIND = "query_embedding"
GENERATION_CALL_KIND = "generation"
JUDGE_CALL_KIND = "judge"
VISION_CALL_KIND = "vision"

# Verified on 2026-12-15: 100 texts in one request give the same vectors as one at a time.
MAX_TEXTS_PER_EMBED_REQUEST = 100
# Room per chunk for the "title: ... | text: " prefix and for Gemini's tokenizer counting
# differently from the chunker's.
EXTRA_TOKENS_PER_CHUNK = 32
# Used only if a response has no token count: about 3 characters per token, slightly more
# tokens than English text usually has, so the estimate errs on the safe side.
CHARACTERS_PER_TOKEN_ESTIMATE = 3
# Tokens reserved for each picture sent with a prompt, before the real count is known.
ESTIMATED_TOKENS_PER_IMAGE = 2000


class UsageLimitError(RuntimeError):
    """A daily cap or quota stops this call; nothing more will succeed until it resets."""


class CostCapExceededError(UsageLimitError):
    """Today's estimated spend has reached the daily budget, so no request was sent."""


class TenantBudgetExceededError(UsageLimitError):
    """This tenant's estimated spend today has reached tenant_daily_budget_usd, so no request
    was sent. Other tenants are not affected."""


class CallCapExceededError(UsageLimitError):
    """Today's LLM calls have reached max_llm_calls_per_day, so no request was sent."""


class DailyQuotaExceededError(UsageLimitError):
    """Gemini refused the call because the project's daily quota for the model is used up.

    The free tier counts every embedded text: 1,000 per day for gemini-embedding-2
    (measured 2026-12-15), so one ingested document of 300 chunks uses 300.
    """


# Errors that mean Gemini or the network is unavailable right now (a 5xx such as "high
# demand", or a dropped connection). They reach the caller only after the SDK's own retries
# are used up, so waiting and trying again later is the right response, not a code change.
# google-genai sends its requests with httpx2 (a hard dependency of it), whose errors are a
# separate class tree from httpx's, so both are listed.
PROVIDER_UNAVAILABLE_ERRORS = (
    errors.ServerError,
    httpx.TransportError,
    httpx2.TransportError,
)


class UnexpectedEmbeddingResponseError(RuntimeError):
    """Gemini returned the wrong number of vectors, or vectors of the wrong size."""


class UnexpectedGenerationResponseError(RuntimeError):
    """Gemini's answer could not be read as the requested JSON (for example it was cut off)."""


@dataclass(frozen=True)
class GenerationResult:
    """A parsed structured answer, with what it used and cost."""

    value: BaseModel
    input_tokens: int
    output_tokens: int  # thinking tokens included, as Gemini bills them
    cost_usd: float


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


# The shorter limits for calls a person is waiting on (M8.3 part 2): at most
# interactive_max_attempts requests of interactive_timeout_seconds each, 2 s apart. With the
# defaults that is about 42 s in the worst case, not the 6 minutes of build_http_options.
# They go on each request, over the client's patient defaults.
def interactive_http_options(settings: Settings) -> types.HttpOptions:
    return types.HttpOptions(
        timeout=int(settings.interactive_timeout_seconds * 1000),
        retry_options=types.HttpRetryOptions(
            attempts=settings.interactive_max_attempts,
            initial_delay=2.0,
            max_delay=10.0,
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


# Turns a 429 for an exhausted *daily* quota into DailyQuotaExceededError, so callers can
# stop instead of failing every remaining item. Per-minute 429s pass after a wait, so they
# are left as they are (the SDK retries them).
def _daily_quota_error(error: errors.ClientError, model: str) -> Exception:
    if error.code == 429 and "PerDay" in json.dumps(error.details):
        return DailyQuotaExceededError(
            f"Gemini's daily quota for {model} is used up; it resets at midnight Pacific"
            " time. Enabling billing in AI Studio raises it."
        )
    return error


# The text Gemini embeds for a chunk, in the document format gemini-embedding-2 expects.
def document_text_for_embedding(chunk: Chunk) -> str:
    return f"title: {chunk.title} | text: {chunk.text}"


# The text Gemini embeds for a question, in the query format gemini-embedding-2 expects.
def query_text_for_embedding(question: str) -> str:
    return f"task: search result | query: {question}"


class GeminiProvider:
    """Embeds chunks and questions, and generates JSON answers, within the caps."""

    # sleep and monotonic are passed in so tests can check the waits without waiting.
    def __init__(
        self,
        client: genai.Client,
        settings: Settings,
        ledger: UsageLedger,
        embedding_cache: EmbeddingCache,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self.client = client
        self.settings = settings
        self.ledger = ledger
        self.embedding_cache = embedding_cache
        self.sleep = sleep
        self.monotonic = monotonic
        self.chunks_per_request = chunks_per_request(settings)
        # The earliest moment (monotonic seconds) the next request may start. It is kept
        # between calls, so a folder of small documents is paced as one stream of requests.
        self.next_request_allowed_at = 0.0

    # Returns one vector per chunk, in the same order as the chunks.
    def embed_documents(self, chunks: list[Chunk]) -> list[list[float]]:
        texts = []
        for chunk in chunks:
            texts.append(document_text_for_embedding(chunk))
        return self._embed_with_cache(texts, EMBEDDING_CALL_KIND)

    # Returns the vector of one question. It shares the pacing with document embedding,
    # because both count against the same per-minute quota.
    def embed_query(self, question: str) -> list[float]:
        return self._embed_with_cache(
            [query_text_for_embedding(question)], QUERY_EMBEDDING_CALL_KIND
        )[0]

    # Returns one vector per text, in order. Cached texts cost nothing; the rest go to Gemini
    # in batches, and each batch is cached as soon as it arrives, so when a later batch fails
    # (the daily quota, a crash) a retry pays only for what is still missing. A text that
    # appears twice is sent once.
    def _embed_with_cache(self, texts: list[str], kind: str) -> list[list[float]]:
        model = self.settings.embedding_model
        dimensions = self.settings.embedding_dimensions
        vectors_by_text = self.embedding_cache.get_many(model, dimensions, texts)
        missing = []
        for text in texts:
            if text not in vectors_by_text and text not in missing:
                missing.append(text)

        for start in range(0, len(missing), self.chunks_per_request):
            batch = missing[start : start + self.chunks_per_request]
            batch_vectors = self._embed_texts(batch, kind)
            self.embedding_cache.put_many(model, dimensions, batch, batch_vectors)
            for text, vector in zip(batch, batch_vectors, strict=True):
                vectors_by_text[text] = vector

        vectors = []
        for text in texts:
            vectors.append(vectors_by_text[text])
        return vectors

    # Asks the generation model for JSON matching schema (a pydantic model) and returns it
    # parsed. The budget and the daily LLM call cap are checked before anything is sent.
    def generate_json(
        self,
        prompt: str,
        schema: type[BaseModel],
        *,
        system_instruction: str,
        images: list[bytes] | None = None,
    ) -> GenerationResult:
        return self._generate_json(
            prompt,
            schema,
            system_instruction,
            model=self.settings.generation_model,
            thinking_level=self.settings.generation_thinking_level,
            max_output_tokens=self.settings.generation_max_output_tokens,
            kind=GENERATION_CALL_KIND,
            max_calls=self.settings.max_llm_calls_per_day,
            cap_variable="RAGOPS_MAX_LLM_CALLS_PER_DAY",
            images=images,
        )

    # The same for the answer judges (evaluation only): the judge model, its own thinking
    # level and output limit, and its own daily call cap. The daily budget is shared.
    def judge_json(
        self, prompt: str, schema: type[BaseModel], *, system_instruction: str
    ) -> GenerationResult:
        return self._generate_json(
            prompt,
            schema,
            system_instruction,
            model=self.settings.judge_model,
            thinking_level=self.settings.judge_thinking_level,
            max_output_tokens=self.settings.judge_max_output_tokens,
            kind=JUDGE_CALL_KIND,
            max_calls=self.settings.max_judge_calls_per_day,
            cap_variable="RAGOPS_MAX_JUDGE_CALLS_PER_DAY",
        )

    # Reads one PNG image (a scanned page, a figure) with the vision model and returns JSON
    # matching schema. Its own daily call cap; the daily budget is shared.
    def read_image_json(
        self, prompt: str, schema: type[BaseModel], image_png: bytes, *, system_instruction: str
    ) -> GenerationResult:
        return self._generate_json(
            prompt,
            schema,
            system_instruction,
            model=self.settings.vision_model,
            thinking_level=self.settings.vision_thinking_level,
            max_output_tokens=self.settings.vision_max_output_tokens,
            kind=VISION_CALL_KIND,
            max_calls=self.settings.max_vision_calls_per_day,
            cap_variable="RAGOPS_MAX_VISION_CALLS_PER_DAY",
            images=[image_png],
        )

    # Checks the caps, sends one structured-output request, records its usage, and returns
    # the parsed reply. kind is the ledger label whose calls today count against max_calls.
    # images (PNG bytes), when given, are sent after the prompt, in order.
    def _generate_json(
        self,
        prompt: str,
        schema: type[BaseModel],
        system_instruction: str,
        *,
        model: str,
        thinking_level: str,
        max_output_tokens: int,
        kind: str,
        max_calls: int,
        cap_variable: str,
        images: list[bytes] | None = None,
    ) -> GenerationResult:
        # Hold a place before sending, so parallel requests cannot all pass the same check.
        # The estimate is the worst case: the prompt's size and the full output allowance.
        estimated_input_tokens = (
            len(prompt) + len(system_instruction)
        ) // CHARACTERS_PER_TOKEN_ESTIMATE
        estimated_input_tokens += ESTIMATED_TOKENS_PER_IMAGE * len(images or [])
        estimated_cost = estimate_cost_usd(
            self.settings.model_prices[model], estimated_input_tokens, max_output_tokens
        )
        reservation_id = self._reserve(kind, estimated_cost, max_calls, cap_variable)
        try:
            return self._send_generation(
                reservation_id,
                prompt,
                schema,
                system_instruction,
                model,
                thinking_level,
                max_output_tokens,
                kind,
                images,
            )
        except BaseException:
            # A call that failed before it was billed gives its place back; a billed one was
            # already settled, and release() then finds nothing to remove.
            self.ledger.release(reservation_id)
            raise

    # Sends the reserved generation request, settles the reservation with the real usage and
    # returns the parsed reply.
    def _send_generation(
        self,
        reservation_id: int,
        prompt: str,
        schema: type[BaseModel],
        system_instruction: str,
        model: str,
        thinking_level: str,
        max_output_tokens: int,
        kind: str,
        images: list[bytes] | None,
    ) -> GenerationResult:
        contents = prompt
        if images:
            contents = [prompt]
            for image in images:
                contents.append(types.Part.from_bytes(data=image, mime_type="image/png"))
        # An answer is awaited by a person (short limits) and may use a second model.
        interactive = kind == GENERATION_CALL_KIND
        models_to_try = [model]
        fallback = self.settings.generation_fallback_model
        if interactive and fallback is not None and fallback != model:
            models_to_try.append(fallback)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(thinking_level.upper())
            ),
            max_output_tokens=max_output_tokens,
            http_options=interactive_http_options(self.settings) if interactive else None,
        )
        for position, model_name in enumerate(models_to_try):
            has_fallback_left = position + 1 < len(models_to_try)
            try:
                response = self.client.models.generate_content(
                    model=model_name, contents=contents, config=config
                )
                model = model_name
                break
            except errors.ClientError as error:
                # Only a rate limit is worth another model; a bad request fails the same way.
                if has_fallback_left and error.code == 429:
                    self._log_fallback(model_name, models_to_try[position + 1], error)
                    continue
                raise _daily_quota_error(error, model_name) from error
            except PROVIDER_UNAVAILABLE_ERRORS as error:
                if has_fallback_left:
                    self._log_fallback(model_name, models_to_try[position + 1], error)
                    continue
                raise

        # Record first: the call is billed even if its answer is unusable.
        usage = response.usage_metadata
        input_tokens = (usage.prompt_token_count or 0) if usage else 0
        output_tokens = 0
        if usage:
            output_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
        cost = estimate_cost_usd(self.settings.model_prices[model], input_tokens, output_tokens)
        self.ledger.settle(reservation_id, model, input_tokens, output_tokens, cost)

        if not isinstance(response.parsed, schema):
            finish_reason = "unknown"
            if response.candidates and response.candidates[0].finish_reason:
                finish_reason = response.candidates[0].finish_reason.name
            raise UnexpectedGenerationResponseError(
                f"the model's answer could not be read as JSON (finish reason: {finish_reason})"
            )
        return GenerationResult(response.parsed, input_tokens, output_tokens, cost)

    # Says that the generation model failed and another will be tried; the error's class only.
    def _log_fallback(self, failed_model: str, next_model: str, error: Exception) -> None:
        logger.warning(
            "generation model failed, trying the fallback",
            extra={
                "fields": {
                    "failed_model": failed_model,
                    "fallback_model": next_model,
                    "error": type(error).__name__,
                }
            },
        )

    # Sends one embedding request: wait for our turn, check the budget, send, record, check.
    def _embed_texts(self, texts: list[str], kind: str) -> list[list[float]]:
        self._wait_for_turn()
        estimated_tokens = self._input_tokens_estimate(texts)
        price = self.settings.model_prices[self.settings.embedding_model]
        reservation_id = self._reserve(kind, estimate_cost_usd(price, estimated_tokens, 0))
        try:
            return self._send_embeddings(reservation_id, texts, kind)
        except BaseException:
            self.ledger.release(reservation_id)
            raise

    # Sends the reserved embedding request and settles the reservation with the real usage.
    def _send_embeddings(
        self, reservation_id: int, texts: list[str], kind: str
    ) -> list[list[float]]:
        contents = []
        for text in texts:
            # One Content per text: a plain list of strings would return one averaged vector.
            contents.append(types.Content(parts=[types.Part(text=text)]))

        started_at = self.monotonic()
        try:
            response = self.client.models.embed_content(
                model=self.settings.embedding_model,
                contents=contents,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.settings.embedding_dimensions,
                    # A question's vector is awaited by a person; a document's is not.
                    http_options=(
                        interactive_http_options(self.settings)
                        if kind == QUERY_EMBEDDING_CALL_KIND
                        else None
                    ),
                ),
            )
        except errors.ClientError as error:
            raise _daily_quota_error(error, self.settings.embedding_model) from error

        # Record first: the request is billed even if its answer turns out to be unusable.
        input_tokens = self._input_tokens(response, texts)
        price = self.settings.model_prices[self.settings.embedding_model]
        self.ledger.settle(
            reservation_id,
            self.settings.embedding_model,
            input_tokens,
            0,
            estimate_cost_usd(price, input_tokens, 0),
        )
        self.next_request_allowed_at = started_at + self._seconds_between_requests(input_tokens)

        return self._checked_vectors(response, len(texts))

    # Sleeps until the next request may start, if that moment hasn't come yet.
    def _wait_for_turn(self) -> None:
        seconds_to_wait = self.next_request_allowed_at - self.monotonic()
        if seconds_to_wait > 0:
            self.sleep(seconds_to_wait)

    # Holds a place in the ledger for one call, or refuses it: once today's estimated spend (and
    # the current tenant's, when tenant_daily_budget_usd is set) has reached its budget, or
    # when max_calls of this kind have been made. Pending calls count, so requests arriving
    # together cannot all pass the same check. Returns the reservation's id.
    def _reserve(
        self,
        kind: str,
        estimated_cost: float,
        max_calls: int | None = None,
        cap_variable: str = "",
    ) -> int:
        tenant_id = current_tenant_id()
        try:
            return self.ledger.reserve(
                kind,
                estimated_cost,
                tenant_id,
                daily_budget=self.settings.daily_budget_usd,
                tenant_budget=self.settings.tenant_daily_budget_usd,
                max_calls=max_calls,
            )
        except LimitReached as reached:
            if reached.limit == "tenant_budget":
                raise TenantBudgetExceededError(
                    f"this tenant's estimated spend today ${reached.used:.4f} has reached its"
                    f" daily budget ${reached.allowed:.2f}; raise RAGOPS_TENANT_DAILY_BUDGET_USD"
                    " or wait until tomorrow (UTC)"
                ) from None
            if reached.limit == "daily_budget":
                raise CostCapExceededError(
                    f"today's estimated spend ${reached.used:.4f} has reached the daily budget"
                    f" ${reached.allowed:.2f}; raise RAGOPS_DAILY_BUDGET_USD or wait until"
                    " tomorrow (UTC)"
                ) from None
            raise CallCapExceededError(
                f"{int(reached.used)} {kind} calls today reached the daily cap of"
                f" {int(reached.allowed)}; raise {cap_variable} or wait until tomorrow (UTC)"
            ) from None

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
        return self._input_tokens_estimate(texts)

    # A safe over-estimate of the tokens in these texts, from their length alone.
    def _input_tokens_estimate(self, texts: list[str]) -> int:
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
