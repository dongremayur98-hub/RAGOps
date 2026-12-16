"""Tests for the Gemini provider: request shape, batching, cost cap, ledger and pacing.

The offline tests use a fake client that returns real google-genai response objects, so no
network call is made. The one live test (pytest -m live) embeds two made-up sentences.
"""

import math

import pytest
from google.genai import types

from ragops.config import ModelPrice, Settings
from ragops.models import Chunk
from ragops.providers.gemini import (
    EMBEDDING_CALL_KIND,
    CostCapExceededError,
    GeminiProvider,
    UnexpectedEmbeddingResponseError,
    build_client,
    build_http_options,
    chunks_per_request,
    estimate_cost_usd,
)
from ragops.storage.embedding_cache import EmbeddingCache
from ragops.storage.usage_ledger import UsageLedger


class FakeClock:
    """A clock that only moves when the code under test sleeps (or the test moves it)."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self):
        return self.now


class FakeEmbeddingModels:
    """Stands in for client.models: records each request and answers like the real API."""

    def __init__(self, tokens_per_text, dimensions, vectors_to_drop, report_usage):
        self.tokens_per_text = tokens_per_text
        self.dimensions = dimensions
        self.vectors_to_drop = vectors_to_drop
        self.report_usage = report_usage
        self.requests = []
        self.vectors_sent = 0  # the first value of each vector counts up, so order can be checked

    def embed_content(self, *, model, contents, config):
        texts = []
        for content in contents:
            texts.append(content.parts[0].text)
        self.requests.append(
            {
                "model": model,
                "texts": texts,
                "output_dimensionality": config.output_dimensionality,
            }
        )

        embeddings = []
        for _ in range(len(texts) - self.vectors_to_drop):
            values = [float(self.vectors_sent)] + [0.0] * (self.dimensions - 1)
            embeddings.append(types.ContentEmbedding(values=values))
            self.vectors_sent += 1

        usage = None
        if self.report_usage:
            usage = types.UsageMetadata(prompt_token_count=self.tokens_per_text * len(texts))
        return types.EmbedContentResponse(embeddings=embeddings, usage_metadata=usage)


class FakeClient:
    """Has the one attribute the provider uses: models."""

    def __init__(self, tokens_per_text=500, dimensions=768, vectors_to_drop=0, report_usage=True):
        self.models = FakeEmbeddingModels(
            tokens_per_text, dimensions, vectors_to_drop, report_usage
        )


def make_settings(**overrides):
    values = {"gemini_api_key": "fake-key"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_chunks(count, title="Leave Policy"):
    chunks = []
    for index in range(count):
        chunks.append(
            Chunk(
                id=f"doc-1:1:{index}",
                document_id="doc-1",
                filename="leave.pdf",
                title=title,
                page_number=1,
                chunk_index=index,
                text=f"Chunk number {index} about leave.",
            )
        )
    return chunks


# Builds a provider with a fake client, a fake clock and a real ledger in tmp_path.
def make_provider(tmp_path, settings=None, client=None):
    settings = settings or make_settings()
    client = client or FakeClient()
    ledger = UsageLedger(tmp_path / "usage.sqlite3")
    clock = FakeClock()
    cache = EmbeddingCache(tmp_path / "embedding_cache.sqlite3")
    provider = GeminiProvider(
        client, settings, ledger, cache, sleep=clock.sleep, monotonic=clock.monotonic
    )
    return provider, client, ledger, clock


# Without explicit retries the SDK never retries, and its defaults could change on upgrade.
def test_http_options_set_timeout_and_every_retry_field():
    options = build_http_options()

    assert options.timeout == 60_000
    retry = options.retry_options
    assert retry.attempts == 5
    assert retry.initial_delay == 5.0
    assert retry.max_delay == 60.0
    assert retry.exp_base == 2.0
    assert retry.jitter == 1.0
    assert 429 in retry.http_status_codes
    assert 503 in retry.http_status_codes


def test_estimate_cost_usd():
    price = ModelPrice(input_usd_per_million_tokens=0.30, output_usd_per_million_tokens=2.50)

    assert estimate_cost_usd(price, 1_000_000, 1_000_000) == pytest.approx(2.80)


# A request holds as many chunks as fit in one minute's token budget, never 0 and at most 100.
@pytest.mark.parametrize(
    ("tokens_per_minute", "expected"), [(30_000, 55), (100, 1), (1_000_000, 100)]
)
def test_chunks_per_request(tokens_per_minute, expected):
    settings = make_settings(max_embed_tokens_per_minute=tokens_per_minute)

    assert chunks_per_request(settings) == expected


# A plain list of strings would give one averaged vector (ADR-0005): each chunk is one Content.
def test_each_chunk_is_sent_as_its_own_titled_content(tmp_path):
    provider, client, _, _ = make_provider(tmp_path)
    chunks = make_chunks(2)

    vectors = provider.embed_documents(chunks)

    assert len(client.models.requests) == 1
    request = client.models.requests[0]
    assert request["texts"] == [
        "title: Leave Policy | text: Chunk number 0 about leave.",
        "title: Leave Policy | text: Chunk number 1 about leave.",
    ]
    assert request["model"] == "gemini-embedding-2"
    assert request["output_dimensionality"] == 768
    assert len(vectors) == 2
    assert len(vectors[0]) == 768


def test_chunks_are_batched_and_returned_in_order(tmp_path):
    provider, client, _, _ = make_provider(tmp_path)

    vectors = provider.embed_documents(make_chunks(60))

    request_sizes = []
    for request in client.models.requests:
        request_sizes.append(len(request["texts"]))
    assert request_sizes == [55, 5]
    first_values = []
    for vector in vectors:
        first_values.append(vector[0])
    assert first_values == list(range(60))


def test_usage_is_recorded_in_the_ledger(tmp_path):
    provider, _, ledger, _ = make_provider(tmp_path)

    provider.embed_documents(make_chunks(2))

    assert ledger.calls_today(EMBEDDING_CALL_KIND) == 1
    assert ledger.spent_today_usd() == pytest.approx(1000 * 0.20 / 1_000_000)


# Counting an unknown usage as 0 tokens would silently switch off the cap and the pacing.
def test_missing_usage_metadata_is_charged_an_estimate(tmp_path):
    provider, _, ledger, _ = make_provider(tmp_path, client=FakeClient(report_usage=False))

    provider.embed_documents(make_chunks(1))

    assert ledger.spent_today_usd() > 0


# A missing vector would shift every later chunk onto the wrong vector.
def test_wrong_number_of_vectors_raises(tmp_path):
    provider, _, ledger, _ = make_provider(tmp_path, client=FakeClient(vectors_to_drop=1))

    with pytest.raises(UnexpectedEmbeddingResponseError):
        provider.embed_documents(make_chunks(2))
    assert ledger.calls_today(EMBEDDING_CALL_KIND) == 1  # billed even though unusable


# Vectors of another size would end up in a collection named for 768 dimensions.
def test_wrong_vector_size_raises(tmp_path):
    provider, _, _, _ = make_provider(tmp_path, client=FakeClient(dimensions=3072))

    with pytest.raises(UnexpectedEmbeddingResponseError):
        provider.embed_documents(make_chunks(2))


def test_spent_budget_stops_before_any_request(tmp_path):
    provider, client, ledger, _ = make_provider(tmp_path)
    ledger.record(EMBEDDING_CALL_KIND, "gemini-embedding-2", 0, 0, 1.00)

    with pytest.raises(CostCapExceededError):
        provider.embed_documents(make_chunks(2))
    assert client.models.requests == []


# M8.3: a tenant that has used its own daily budget is stopped, and another tenant is not.
def test_a_tenant_budget_stops_that_tenant_only(tmp_path):
    from ragops.db.tenancy import tenant_scope
    from ragops.providers.gemini import TenantBudgetExceededError

    settings = make_settings(tenant_daily_budget_usd=0.10)
    provider, client, ledger, _ = make_provider(tmp_path, settings=settings)
    ledger.record(EMBEDDING_CALL_KIND, "gemini-embedding-2", 0, 0, 0.10, tenant_id="tenant-a")

    with tenant_scope("tenant-a"), pytest.raises(TenantBudgetExceededError):
        provider.embed_documents(make_chunks(2))
    assert client.models.requests == []

    with tenant_scope("tenant-b"):
        provider.embed_documents(make_chunks(2))  # tenant-b has spent nothing
    assert len(client.models.requests) == 1


def test_budget_reached_mid_document_stops_the_next_request(tmp_path):
    settings = make_settings(daily_budget_usd=0.001)
    provider, client, _, _ = make_provider(tmp_path, settings=settings)

    with pytest.raises(CostCapExceededError):
        provider.embed_documents(make_chunks(60))
    assert len(client.models.requests) == 1


# 55 chunks x 500 tokens = 27,500 tokens; at 30,000 tokens per minute that is 55 seconds.
def test_wait_follows_the_token_budget(tmp_path):
    provider, _, _, clock = make_provider(tmp_path)

    provider.embed_documents(make_chunks(60))

    assert clock.sleeps == [55.0]


# With few tokens, 30 requests per minute means 2 seconds between requests.
def test_wait_follows_the_request_budget_when_tokens_are_few(tmp_path):
    settings = make_settings(max_embed_tokens_per_minute=1088)  # 2 chunks per request
    provider, _, _, clock = make_provider(
        tmp_path, settings=settings, client=FakeClient(tokens_per_text=1)
    )

    provider.embed_documents(make_chunks(3))

    assert clock.sleeps == [2.0]


# A folder of small PDFs makes one call per document; the waits must carry over between them.
def test_pacing_carries_over_to_the_next_call_unless_time_has_passed(tmp_path):
    provider, _, _, clock = make_provider(tmp_path)

    provider.embed_documents(make_chunks(1, title="First"))
    provider.embed_documents(make_chunks(1, title="Second"))
    assert clock.sleeps == [2.0]

    clock.now += 100
    provider.embed_documents(make_chunks(1, title="Third"))
    assert clock.sleeps == [2.0]


# Embedding the same chunks again costs nothing: no request, no ledger entry, same vectors.
def test_texts_embedded_before_come_from_the_cache(tmp_path):
    provider, client, ledger, _ = make_provider(tmp_path)
    first = provider.embed_documents(make_chunks(3))

    second = provider.embed_documents(make_chunks(3))

    assert second == first
    assert len(client.models.requests) == 1
    assert ledger.calls_today(EMBEDDING_CALL_KIND) == 1


# Each batch is cached as soon as it arrives, so when a later batch fails (the daily quota,
# say), a retry sends only what is still missing.
def test_a_retry_after_a_failure_sends_only_the_missing_batches(tmp_path):
    provider, client, _, _ = make_provider(tmp_path)
    real_embed_content = client.models.embed_content

    def fail_on_second_request(**request):
        if len(client.models.requests) == 1:
            raise RuntimeError("daily quota used up")
        return real_embed_content(**request)

    client.models.embed_content = fail_on_second_request
    with pytest.raises(RuntimeError):
        provider.embed_documents(make_chunks(60))
    client.models.embed_content = real_embed_content

    vectors = provider.embed_documents(make_chunks(60))

    request_sizes = []
    for request in client.models.requests:
        request_sizes.append(len(request["texts"]))
    assert request_sizes == [55, 5]
    assert len(vectors) == 60


# The same text twice (a repeated header chunk, say) is sent once and used for both.
def test_a_repeated_text_is_sent_once(tmp_path):
    provider, client, _, _ = make_provider(tmp_path)
    chunks = make_chunks(2)
    chunks[1] = Chunk("doc-1:1:1", "doc-1", "a.pdf", chunks[0].title, 1, 1, chunks[0].text)

    vectors = provider.embed_documents(chunks)

    assert client.models.requests[0]["texts"] == [
        "title: Leave Policy | text: Chunk number 0 about leave."
    ]
    assert vectors[0] == vectors[1]


# Evaluation runs ask the same questions every time; after the first run they are free.
def test_a_repeated_question_is_embedded_once(tmp_path):
    provider, client, _, _ = make_provider(tmp_path)

    first = provider.embed_query("How long is FMLA leave?")
    second = provider.embed_query("How long is FMLA leave?")

    assert second == first
    assert len(client.models.requests) == 1


# Proves the real API returns one normalized 768-value vector per chunk. Sends made-up text.
@pytest.mark.live
def test_live_embeds_two_chunks(tmp_path):
    settings = Settings()
    ledger = UsageLedger(tmp_path / "usage.sqlite3")
    cache = EmbeddingCache(tmp_path / "embedding_cache.sqlite3")
    provider = GeminiProvider(build_client(settings), settings, ledger, cache)
    chunks = [
        Chunk("doc-1:1:0", "doc-1", "sample.pdf", "Sample", 1, 0, "The Eiffel Tower is in Paris."),
        Chunk("doc-1:1:1", "doc-1", "sample.pdf", "Sample", 1, 1, "Invoices need approval."),
    ]

    vectors = provider.embed_documents(chunks)

    assert len(vectors) == 2
    for vector in vectors:
        assert len(vector) == settings.embedding_dimensions
        norm = math.sqrt(sum(value * value for value in vector))
        assert abs(norm - 1.0) < 0.01
    assert ledger.calls_today(EMBEDDING_CALL_KIND) == 1
