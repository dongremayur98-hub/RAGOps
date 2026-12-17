"""Tests for the answer cache (M8.3): the cache itself, and how the service uses it."""

import json

import pytest

from ragops.answer_cache import AnswerCache, answer_cache_key, config_fingerprint
from ragops.auth.access import operator_access
from ragops.config import Settings

OPERATOR = operator_access()
LEAVE_TEXT = "Employees accrue annual leave every month."


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_a_stored_value_is_returned_until_it_expires():
    clock = Clock()
    cache = AnswerCache(max_entries=10, ttl_seconds=60, clock=clock)
    cache.put("k", "value")

    assert cache.get("k") == "value"
    clock.now = 61
    assert cache.get("k") is None


def test_the_least_recently_used_entry_goes_first():
    cache = AnswerCache(max_entries=2, ttl_seconds=60, clock=Clock())
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")  # a is now the most recent
    cache.put("c", 3)

    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)


def test_zero_entries_means_the_cache_is_off():
    cache = AnswerCache(max_entries=0, ttl_seconds=60, clock=Clock())
    cache.put("k", "value")

    assert cache.get("k") is None and cache.enabled is False


# Every part of the key matters: tenant, the documents and versions readable, the question
# (case and spacing do not), and the settings that change answers.
def test_the_key_changes_with_each_input():
    base = ("tenant-1", {"doc-1": "v1"}, "What is leave?", "cfg")
    keys = {
        answer_cache_key(*base),
        answer_cache_key("tenant-2", *base[1:]),
        answer_cache_key(base[0], {"doc-1": "v2"}, *base[2:]),
        answer_cache_key(base[0], {"doc-1": "v1", "doc-2": "v1"}, *base[2:]),
        answer_cache_key(*base[:3], "other-config"),
        answer_cache_key(*base[:2], "A different question", base[3]),
    }
    assert len(keys) == 6
    assert answer_cache_key(*base[:2], "  what IS   leave? ", base[3]) == answer_cache_key(*base)


def test_the_config_fingerprint_follows_answer_changing_settings_only():
    base = Settings(_env_file=None, gemini_api_key="fake-key")
    other_top_k = Settings(_env_file=None, gemini_api_key="fake-key", retrieval_top_k=3)
    other_limit = Settings(
        _env_file=None, gemini_api_key="fake-key", chat_requests_per_minute_per_user=5
    )

    assert config_fingerprint(base) != config_fingerprint(other_top_k)
    assert config_fingerprint(base) == config_fingerprint(other_limit)


@pytest.fixture
def cached_service(fake_service, make_pdf):
    fake_service.settings = fake_service.settings.model_copy(update={"answer_cache_entries": 10})
    fake_service.answer_cache = AnswerCache(10, 3600)
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    return fake_service


def test_the_same_question_is_answered_from_the_cache_at_no_cost(cached_service, fake_llm):
    first = cached_service.ask(OPERATOR, LEAVE_TEXT)
    calls_after_first = len(fake_llm.prompts)

    second = cached_service.ask(OPERATOR, LEAVE_TEXT)

    assert first.answer_found and second.answer_found
    assert len(fake_llm.prompts) == calls_after_first  # no second LLM call
    assert second.sentences == first.sentences and second.citations == first.citations
    assert second.cost_usd == 0 and second.input_tokens == 0
    assert second.trace_id != first.trace_id  # each question still gets its own trace


def test_a_cache_hit_is_traced_and_audited(cached_service, tmp_path):
    cached_service.ask(OPERATOR, LEAVE_TEXT)
    cached_service.ask(OPERATOR, LEAVE_TEXT)

    records = [
        line
        for path in (tmp_path / "traces").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert [json.loads(line)["route"] for line in records] == ["single_pass", "cache"]


# A new document changes what is readable, so an old answer is not served for it.
def test_new_documents_and_new_versions_miss_the_cache(cached_service, fake_llm, make_pdf):
    cached_service.ask(OPERATOR, LEAVE_TEXT)
    before = len(fake_llm.prompts)

    cached_service.ingest(
        OPERATOR, make_pdf(["Invoices need approval."], filename="b.pdf"), "b.pdf"
    )
    cached_service.ask(OPERATOR, LEAVE_TEXT)

    assert len(fake_llm.prompts) > before


# Someone who cannot read the document must not get its answer from another user's cache.
def test_another_user_without_access_never_gets_the_cached_answer(
    cached_service, make_user, fake_llm
):
    from ragops.auth.access import AccessContext

    cached_service.ask(OPERATOR, LEAVE_TEXT)
    stranger = make_user("viewer")
    stranger_access = AccessContext(stranger.tenant_id, stranger.id, "viewer", frozenset())

    answer = cached_service.ask(stranger_access, LEAVE_TEXT)

    assert answer.answer_found is False  # sees no documents, so nothing to answer from


def test_follow_ups_are_not_cached(cached_service, fake_llm):
    cached_service.ask_with_details(OPERATOR, LEAVE_TEXT, None, ["Earlier question?"])
    before = len(fake_llm.prompts)

    cached_service.ask_with_details(OPERATOR, LEAVE_TEXT, None, ["Earlier question?"])

    assert len(fake_llm.prompts) > before


def test_an_abstention_is_not_cached(cached_service, fake_llm):
    from ragops.generation.answer import ModelAnswer

    fake_llm.answer = ModelAnswer(answer_found=False, sentences=[])
    cached_service.ask(OPERATOR, LEAVE_TEXT)
    before = len(fake_llm.prompts)

    answer = cached_service.ask(OPERATOR, LEAVE_TEXT)

    assert answer.abstain_reason == "model_found_no_answer"
    assert len(fake_llm.prompts) > before  # asked again, not served from the cache


# A setting that changes what the agent does changes the answer, so it must change the cache
# key. Every agent_* setting is one (a new one added later fails here until it is listed).
def test_every_agent_setting_is_part_of_the_cache_fingerprint():
    from ragops.answer_cache import ANSWER_AFFECTING_SETTINGS
    from ragops.config import Settings

    agent_settings = {name for name in Settings.model_fields if name.startswith("agent_")}

    assert agent_settings <= set(ANSWER_AFFECTING_SETTINGS)
