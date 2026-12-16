"""Tests for M8.3 part 2: shorter timeouts for chat calls and an optional fallback model."""

import httpx
import pytest
from google.genai import errors
from pydantic import ValidationError
from test_gemini_generation import FakeClient, FakeModels, make_provider, make_settings

from ragops.config import Settings
from ragops.providers.gemini import build_http_options, interactive_http_options

FALLBACK = "gemini-3.8-flash"  # priced in the default model prices


class RecordingModels(FakeModels):
    """FakeModels that keeps each request's config, and fails the models in `failures`."""

    def __init__(self, parsed, finish_reason, failures=None):
        super().__init__(parsed, finish_reason)
        self.configs = []
        self.failures = failures or {}

    def embed_content(self, *, model, contents, config):
        self.configs.append(config)
        return super().embed_content(model=model, contents=contents, config=config)

    def generate_content(self, *, model, contents, config):
        self.configs.append(config)
        if model in self.failures:
            raise self.failures[model]
        return super().generate_content(model=model, contents=contents, config=config)


def client_that_fails(failures):
    client = FakeClient()
    client.models = RecordingModels(client.models.parsed, client.models.finish_reason, failures)
    return client


def server_error():
    return errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}})


def rate_error():
    return errors.ClientError(
        429, {"error": {"message": "slow down", "status": "RESOURCE_EXHAUSTED"}}
    )


def generate(provider):
    from test_gemini_generation import Verdict

    return provider.generate_json("Q?", Verdict, system_instruction="s")


# Waiting for chat: a few seconds, not minutes. Background work keeps the patient settings.
def test_chat_calls_use_a_short_timeout_and_few_attempts():
    chat = interactive_http_options(Settings(_env_file=None, gemini_api_key="fake-key"))
    background = build_http_options()

    assert chat.timeout == 20_000 and chat.retry_options.attempts == 2
    assert background.timeout == 60_000 and background.retry_options.attempts == 5


def test_only_chat_calls_carry_the_short_options(tmp_path):
    client = client_that_fails({})
    provider, client, _, _ = make_provider(tmp_path, client=client)

    generate(provider)  # chat: the answer
    provider.embed_query("What is leave?")  # chat: the question's vector
    provider.judge_json("Q?", _verdict(), system_instruction="s")  # background
    provider.embed_documents(_chunks())  # background

    http_options = [config.http_options for config in client.models.configs]
    assert [options is not None for options in http_options] == [True, True, False, False]
    assert http_options[0].timeout == 20_000


def _verdict():
    from test_gemini_generation import Verdict

    return Verdict


def _chunks():
    from ragops.models import Chunk

    return [Chunk("d:1:0", "d", "f.pdf", "T", 1, 0, "some text")]


def test_without_a_fallback_model_a_server_error_is_raised(tmp_path):
    client = client_that_fails({"gemini-3.5-flash-lite": server_error()})
    provider, _, _, _ = make_provider(tmp_path, client=client)

    with pytest.raises(errors.ServerError):
        generate(provider)


@pytest.mark.parametrize(
    "failure",
    [server_error(), rate_error(), httpx.ReadTimeout("timed out")],
    ids=["server error", "rate limit", "timeout"],
)
def test_the_fallback_model_answers_when_the_main_one_fails(tmp_path, failure):
    client = client_that_fails({"gemini-3.5-flash-lite": failure})
    settings = make_settings(generation_fallback_model=FALLBACK)
    provider, client, ledger, _ = make_provider(tmp_path, settings=settings, client=client)

    result = generate(provider)

    assert result.value.answer == "1889"
    # the request that worked, and what the ledger bills, name the fallback model
    assert len(client.models.configs) == 2  # the main model was tried, then the fallback
    assert len(client.models.generate_requests) == 1  # only the fallback's request completed
    assert client.models.generate_requests[0]["model"] == FALLBACK
    assert ledger.calls_today("generation") == 1


def test_a_bad_request_does_not_fall_back(tmp_path):
    bad_request = errors.ClientError(400, {"error": {"message": "bad", "status": "INVALID"}})
    client = client_that_fails({"gemini-3.5-flash-lite": bad_request})
    settings = make_settings(generation_fallback_model=FALLBACK)
    provider, _, _, _ = make_provider(tmp_path, settings=settings, client=client)

    with pytest.raises(errors.ClientError):
        generate(provider)


def test_when_the_fallback_fails_too_its_error_is_raised(tmp_path):
    client = client_that_fails(
        {"gemini-3.5-flash-lite": server_error(), FALLBACK: httpx.ReadTimeout("timed out")}
    )
    settings = make_settings(generation_fallback_model=FALLBACK)
    provider, _, _, _ = make_provider(tmp_path, settings=settings, client=client)

    with pytest.raises(httpx.ReadTimeout):
        generate(provider)


def test_judge_calls_never_fall_back(tmp_path):
    client = client_that_fails({"gemini-3.8-flash": server_error()})
    settings = make_settings(generation_fallback_model="gemini-3.5-flash-lite")
    provider, _, _, _ = make_provider(tmp_path, settings=settings, client=client)

    with pytest.raises(errors.ServerError):
        provider.judge_json("Q?", _verdict(), system_instruction="s")


def test_a_fallback_model_must_have_a_price():
    with pytest.raises(ValidationError, match="No price for model"):
        make_settings(generation_fallback_model="unpriced-model")
