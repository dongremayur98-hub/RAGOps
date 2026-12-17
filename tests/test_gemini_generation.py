"""Tests for query embedding and structured generation in the Gemini provider.

The offline tests use a fake client that returns real google-genai response objects.
The live test (pytest -m live) makes one tiny generation and one query embedding.
"""

import pytest
from google.genai import types
from pydantic import BaseModel

from ragops.config import Settings
from ragops.models import Chunk
from ragops.providers.gemini import (
    GENERATION_CALL_KIND,
    JUDGE_CALL_KIND,
    QUERY_EMBEDDING_CALL_KIND,
    VISION_CALL_KIND,
    CallCapExceededError,
    CostCapExceededError,
    DailyQuotaExceededError,
    GeminiProvider,
    UnexpectedGenerationResponseError,
    UsageLimitError,
    build_client,
)
from ragops.storage.embedding_cache import EmbeddingCache
from ragops.storage.usage_ledger import UsageLedger


class Verdict(BaseModel):
    """A tiny structured-output schema for the tests."""

    answer_found: bool
    answer: str


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self):
        return self.now


class FakeModels:
    """Records requests and answers like client.models of the real SDK."""

    def __init__(self, parsed, finish_reason):
        self.parsed = parsed
        self.finish_reason = finish_reason
        self.embed_requests = []
        self.generate_requests = []

    def embed_content(self, *, model, contents, config):
        texts = [content.parts[0].text for content in contents]
        self.embed_requests.append(texts)
        embeddings = []
        for _ in texts:
            embeddings.append(types.ContentEmbedding(values=[1.0] + [0.0] * 767))
        return types.EmbedContentResponse(
            embeddings=embeddings,
            usage_metadata=types.UsageMetadata(prompt_token_count=10 * len(texts)),
        )

    def generate_content(self, *, model, contents, config):
        self.generate_requests.append({"model": model, "contents": contents, "config": config})
        return types.GenerateContentResponse(
            candidates=[types.Candidate(finish_reason=self.finish_reason)],
            parsed=self.parsed,
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100, candidates_token_count=20, thoughts_token_count=30
            ),
        )


class FakeClient:
    def __init__(self, parsed=None, finish_reason=types.FinishReason.STOP):
        if parsed is None and finish_reason == types.FinishReason.STOP:
            parsed = Verdict(answer_found=True, answer="1889")
        self.models = FakeModels(parsed, finish_reason)


def make_settings(**overrides):
    values = {"gemini_api_key": "fake-key"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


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


def test_embed_query_uses_the_query_prefix_and_ledger_kind(tmp_path):
    provider, client, ledger, _ = make_provider(tmp_path)

    vector = provider.embed_query("How long is FMLA leave?")

    assert client.models.embed_requests == [
        ["task: search result | query: How long is FMLA leave?"]
    ]
    assert len(vector) == 768
    assert ledger.calls_today(QUERY_EMBEDDING_CALL_KIND) == 1


# Query and document embeddings share one per-minute quota, so they share the pacing.
def test_embed_query_is_paced_with_document_embeddings(tmp_path):
    provider, _, _, clock = make_provider(tmp_path)
    chunk = Chunk("doc-1:1:0", "doc-1", "a.pdf", "A", 1, 0, "Some text.")

    provider.embed_documents([chunk])
    provider.embed_query("A question?")

    assert clock.sleeps == [2.0]


def test_generate_json_sends_schema_thinking_level_and_limits(tmp_path):
    settings = make_settings(generation_thinking_level="low", generation_max_output_tokens=512)
    provider, client, _, _ = make_provider(tmp_path, settings=settings)

    result = provider.generate_json("the prompt", Verdict, system_instruction="the rules")

    request = client.models.generate_requests[0]
    config = request["config"]
    assert request["model"] == "gemini-3.5-flash-lite"
    assert request["contents"] == "the prompt"
    assert config.system_instruction == "the rules"
    assert config.response_mime_type == "application/json"
    assert config.response_schema is Verdict
    assert config.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert config.max_output_tokens == 512
    assert result.value == Verdict(answer_found=True, answer="1889")


# Gemini bills thinking tokens as output tokens.
def test_generate_json_records_thinking_tokens_as_output(tmp_path):
    provider, _, ledger, _ = make_provider(tmp_path)

    result = provider.generate_json("the prompt", Verdict, system_instruction="the rules")

    assert result.input_tokens == 100
    assert result.output_tokens == 50
    expected_cost = (100 * 0.30 + 50 * 2.50) / 1_000_000
    assert result.cost_usd == pytest.approx(expected_cost)
    assert ledger.calls_today(GENERATION_CALL_KIND) == 1
    assert ledger.spent_today_usd() == pytest.approx(expected_cost)


def test_generate_json_stops_at_the_budget(tmp_path):
    provider, client, ledger, _ = make_provider(tmp_path)
    ledger.record(GENERATION_CALL_KIND, "gemini-3.5-flash-lite", 0, 0, 1.00)

    with pytest.raises(CostCapExceededError):
        provider.generate_json("the prompt", Verdict, system_instruction="the rules")
    assert client.models.generate_requests == []


def test_generate_json_stops_at_the_daily_call_cap(tmp_path):
    provider, client, ledger, _ = make_provider(
        tmp_path, settings=make_settings(max_llm_calls_per_day=2)
    )
    ledger.record(GENERATION_CALL_KIND, "gemini-3.5-flash-lite", 1, 1, 0.0)
    ledger.record(GENERATION_CALL_KIND, "gemini-3.5-flash-lite", 1, 1, 0.0)

    with pytest.raises(CallCapExceededError):
        provider.generate_json("the prompt", Verdict, system_instruction="the rules")
    assert client.models.generate_requests == []


# An answer cut off at the token limit has no parsed JSON; that must not look like "no answer".
def test_generate_json_without_parsed_output_raises(tmp_path):
    client = FakeClient(parsed=None, finish_reason=types.FinishReason.MAX_TOKENS)
    provider, _, ledger, _ = make_provider(tmp_path, client=client)

    with pytest.raises(UnexpectedGenerationResponseError, match="MAX_TOKENS"):
        provider.generate_json("the prompt", Verdict, system_instruction="the rules")
    assert ledger.calls_today(GENERATION_CALL_KIND) == 1  # billed even though unusable


def test_judge_json_uses_the_judge_model_settings_and_ledger_kind(tmp_path):
    settings = make_settings(judge_thinking_level="medium", judge_max_output_tokens=3000)
    provider, client, ledger, _ = make_provider(tmp_path, settings=settings)

    result = provider.judge_json("the prompt", Verdict, system_instruction="the rules")

    request = client.models.generate_requests[0]
    assert request["model"] == "gemini-3.8-flash"
    assert request["config"].thinking_config.thinking_level == types.ThinkingLevel.MEDIUM
    assert request["config"].max_output_tokens == 3000
    assert request["config"].response_schema is Verdict
    assert result.cost_usd == pytest.approx((100 * 1.50 + 50 * 7.50) / 1_000_000)
    assert ledger.calls_today(JUDGE_CALL_KIND) == 1
    assert ledger.calls_today(GENERATION_CALL_KIND) == 0


def test_judge_json_stops_at_its_own_daily_cap(tmp_path):
    provider, client, ledger, _ = make_provider(
        tmp_path, settings=make_settings(max_judge_calls_per_day=1)
    )
    ledger.record(JUDGE_CALL_KIND, "gemini-3.8-flash", 1, 1, 0.0)

    with pytest.raises(CallCapExceededError, match="RAGOPS_MAX_JUDGE_CALLS_PER_DAY"):
        provider.judge_json("the prompt", Verdict, system_instruction="the rules")
    assert client.models.generate_requests == []


# A judged run must not use up the calls the app needs to answer questions, and the reverse.
def test_judge_calls_and_answer_calls_have_separate_caps(tmp_path):
    provider, _, ledger, _ = make_provider(
        tmp_path, settings=make_settings(max_llm_calls_per_day=1, max_judge_calls_per_day=1)
    )
    ledger.record(GENERATION_CALL_KIND, "gemini-3.5-flash-lite", 1, 1, 0.0)

    provider.judge_json("the prompt", Verdict, system_instruction="the rules")
    with pytest.raises(CallCapExceededError, match="RAGOPS_MAX_LLM_CALLS_PER_DAY"):
        provider.generate_json("the prompt", Verdict, system_instruction="the rules")


def test_judge_json_stops_at_the_shared_budget(tmp_path):
    provider, client, ledger, _ = make_provider(tmp_path)
    ledger.record(GENERATION_CALL_KIND, "gemini-3.5-flash-lite", 0, 0, 1.00)

    with pytest.raises(CostCapExceededError):
        provider.judge_json("the prompt", Verdict, system_instruction="the rules")
    assert client.models.generate_requests == []


# A scanned page goes after the prompt as an inline PNG part, to the vision model (P6).
def test_read_image_json_sends_the_image_to_the_vision_model(tmp_path):
    settings = make_settings(vision_thinking_level="minimal", vision_max_output_tokens=2048)
    provider, client, ledger, _ = make_provider(tmp_path, settings=settings)

    provider.read_image_json(
        "Transcribe page 1.", Verdict, b"\x89PNG fake", system_instruction="the rules"
    )

    request = client.models.generate_requests[0]
    prompt, image = request["contents"]
    assert prompt == "Transcribe page 1."
    assert (image.inline_data.data, image.inline_data.mime_type) == (b"\x89PNG fake", "image/png")
    assert request["model"] == settings.vision_model
    assert request["config"].thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert request["config"].max_output_tokens == 2048
    assert request["config"].system_instruction == "the rules"
    assert ledger.calls_today(VISION_CALL_KIND) == 1
    assert ledger.calls_today(GENERATION_CALL_KIND) == 0


# Figure pictures go with an answer request after the prompt, in order (P6), and count as an
# answer call.
def test_generate_json_can_send_images_after_the_prompt(tmp_path):
    provider, client, ledger, _ = make_provider(tmp_path)

    provider.generate_json(
        "the prompt", Verdict, system_instruction="the rules", images=[b"first", b"second"]
    )

    prompt, first, second = client.models.generate_requests[0]["contents"]
    assert prompt == "the prompt"
    assert (first.inline_data.data, second.inline_data.data) == (b"first", b"second")
    assert ledger.calls_today(GENERATION_CALL_KIND) == 1


# Reading a long scan must not use up the calls the app needs to answer questions.
def test_read_image_json_stops_at_its_own_daily_cap(tmp_path):
    provider, client, ledger, _ = make_provider(
        tmp_path, settings=make_settings(max_vision_calls_per_day=1)
    )
    ledger.record(VISION_CALL_KIND, "gemini-3.5-flash-lite", 1, 1, 0.0)

    with pytest.raises(CallCapExceededError, match="RAGOPS_MAX_VISION_CALLS_PER_DAY"):
        provider.read_image_json("p", Verdict, b"png", system_instruction="the rules")
    assert client.models.generate_requests == []
    provider.generate_json("the prompt", Verdict, system_instruction="the rules")


# One real call of each kind, with made-up text only.
@pytest.mark.live
def test_live_generate_json_and_embed_query(tmp_path):
    settings = Settings()
    provider = GeminiProvider(
        build_client(settings),
        settings,
        UsageLedger(tmp_path / "u.db"),
        EmbeddingCache(tmp_path / "cache.db"),
    )

    result = provider.generate_json(
        "Source S1: The Eiffel Tower was completed in 1889.\n"
        "Question: When was the Eiffel Tower completed?",
        Verdict,
        system_instruction="Answer only from the source. Reply as JSON.",
    )
    vector = provider.embed_query("When was the Eiffel Tower completed?")

    assert result.value.answer_found is True
    assert "1889" in result.value.answer
    assert len(vector) == settings.embedding_dimensions


def quota_error(quota_id):
    from google.genai import errors

    return errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [{"quotaId": quota_id}],
                    }
                ],
            }
        },
    )


class QuotaClient(FakeClient):
    """Every call fails with the given 429 error."""

    def __init__(self, error):
        super().__init__()
        self.error = error

        def fail(**_):
            raise self.error

        self.models.embed_content = fail
        self.models.generate_content = fail


# The free tier allows 1,000 embedded texts per day; once that is used up, nothing more
# succeeds until midnight Pacific time, so callers must be able to stop cleanly.
def test_daily_quota_error_becomes_a_usage_limit_error(tmp_path):
    error = quota_error("EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier")
    provider, _, _, _ = make_provider(tmp_path, client=QuotaClient(error))

    with pytest.raises(DailyQuotaExceededError) as raised:
        provider.embed_query("Q?")
    assert isinstance(raised.value, UsageLimitError)
    with pytest.raises(DailyQuotaExceededError):
        provider.generate_json("the prompt", Verdict, system_instruction="the rules")


# A per-minute limit passes after a wait, so it stays an ordinary (retryable) API error.
def test_per_minute_quota_error_is_not_a_daily_limit(tmp_path):
    from google.genai import errors

    error = quota_error("EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier")
    provider, _, _, _ = make_provider(tmp_path, client=QuotaClient(error))

    with pytest.raises(errors.ClientError):
        provider.embed_query("Q?")


def test_budget_and_call_caps_are_usage_limits():
    assert issubclass(CostCapExceededError, UsageLimitError)
    assert issubclass(CallCapExceededError, UsageLimitError)


# Finding 3 of the repo audit: a request that arrives while another is still being answered
# must see that call against the cap, not only calls already recorded.
def test_a_call_in_flight_counts_against_the_daily_call_cap(tmp_path):
    provider, client, ledger, _ = make_provider(
        tmp_path, settings=make_settings(max_llm_calls_per_day=1)
    )
    refused = []
    original = client.models.generate_content

    def generate_while_another_arrives(**request):
        try:
            provider.generate_json("second", Verdict, system_instruction="rules")
        except CallCapExceededError as error:
            refused.append(error)
        return original(**request)

    client.models.generate_content = generate_while_another_arrives

    provider.generate_json("first", Verdict, system_instruction="rules")

    assert len(refused) == 1
    assert ledger.calls_today(GENERATION_CALL_KIND) == 1


def test_a_call_in_flight_counts_against_the_daily_budget(tmp_path):
    provider, client, _, _ = make_provider(
        tmp_path, settings=make_settings(daily_budget_usd=0.0001)
    )
    refused = []
    original = client.models.generate_content

    def generate_while_another_arrives(**request):
        try:
            provider.generate_json("second", Verdict, system_instruction="rules")
        except CostCapExceededError as error:
            refused.append(error)
        return original(**request)

    client.models.generate_content = generate_while_another_arrives

    provider.generate_json("first", Verdict, system_instruction="rules")

    assert len(refused) == 1


# A call that fails before it is billed gives its place back.
def test_a_failed_call_releases_its_reservation(tmp_path):
    provider, client, ledger, _ = make_provider(
        tmp_path, settings=make_settings(max_llm_calls_per_day=1)
    )

    def fail(**request):
        raise RuntimeError("network down")

    original = client.models.generate_content
    client.models.generate_content = fail
    with pytest.raises(RuntimeError):
        provider.generate_json("first", Verdict, system_instruction="rules")
    assert ledger.calls_today(GENERATION_CALL_KIND) == 0

    client.models.generate_content = original
    provider.generate_json("second", Verdict, system_instruction="rules")
    assert ledger.calls_today(GENERATION_CALL_KIND) == 1


# A billed call whose answer cannot be read stays in the ledger (it was paid for).
def test_an_unreadable_answer_still_counts_as_a_call(tmp_path):
    client = FakeClient(parsed=None, finish_reason=types.FinishReason.MAX_TOKENS)
    provider, _, ledger, _ = make_provider(tmp_path, client=client)

    with pytest.raises(UnexpectedGenerationResponseError):
        provider.generate_json("the prompt", Verdict, system_instruction="rules")

    assert ledger.calls_today(GENERATION_CALL_KIND) == 1
    assert ledger.spent_today_usd() > 0
