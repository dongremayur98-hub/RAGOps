"""Tests for ragops.config.Settings: defaults, secret hiding and startup validation."""

import os
import re
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragops.config import ModelPrice, Settings

FAKE_API_KEY = "test-key-not-real"
ENV_EXAMPLE_PATH = Path(__file__).parent.parent / ".env.example"


# Removes any RAGOPS_ variables set in the real shell, so each test sees only what it sets itself.
@pytest.fixture(autouse=True)
def clear_ragops_environment_variables(monkeypatch):
    for variable_name in list(os.environ):
        if variable_name.startswith("RAGOPS_"):
            monkeypatch.delenv(variable_name)


# Builds Settings with a fake key and no .env file, so tests never read the developer's real key.
def make_settings(**overrides):
    values = {"gemini_api_key": FAKE_API_KEY}
    values.update(overrides)
    return Settings(_env_file=None, **values)


# The defaults are the starting values chosen in the plan.
def test_defaults_match_the_plan():
    settings = make_settings()

    assert settings.generation_model == "gemini-3.5-flash-lite"
    assert settings.judge_model == "gemini-3.8-flash"
    assert settings.embedding_model == "gemini-embedding-2"
    assert settings.embedding_dimensions == 768
    assert settings.chunk_size_tokens == 512
    assert settings.chunk_overlap_tokens == 64
    assert settings.max_question_chars == 2000
    assert settings.max_embed_tokens_per_minute == 30_000
    assert settings.retrieval_top_k == 6
    assert settings.retrieval_strategy == "vector"  # until an evaluation run picks another
    assert settings.fusion_candidates == 30
    assert settings.rrf_k == 60
    assert settings.fusion_alpha == 0.5
    assert settings.max_context_tokens == 6000
    assert settings.generation_max_output_tokens == 1024
    assert settings.generation_thinking_level == "minimal"
    assert 0 < settings.min_similarity_to_answer < 1
    assert settings.data_dir == Path("data")


# Default prices are the paid-tier prices verified on the official pricing page.
def test_default_prices_cover_every_default_model():
    settings = make_settings()

    lite_price = settings.model_prices["gemini-3.5-flash-lite"]
    assert lite_price.input_usd_per_million_tokens == 0.30
    assert lite_price.output_usd_per_million_tokens == 2.50
    assert settings.model_prices["gemini-embedding-2"].input_usd_per_million_tokens == 0.20
    assert settings.prices_checked_on == date(2026, 12, 15)


# A model without a price would be costed at $0, which would silently disable the budget cap.
def test_model_without_a_price_fails():
    with pytest.raises(ValidationError):
        make_settings(generation_model="gemini-new-model-without-price")


# Prices for a newly chosen model can be supplied as JSON in the environment.
def test_prices_for_a_new_model_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("RAGOPS_GEMINI_API_KEY", FAKE_API_KEY)
    monkeypatch.setenv("RAGOPS_EMBEDDING_MODEL", "gemini-embedding-9")
    monkeypatch.setenv(
        "RAGOPS_MODEL_PRICES",
        '{"gemini-3.5-flash-lite": {"input_usd_per_million_tokens": 0.3,'
        ' "output_usd_per_million_tokens": 2.5},'
        ' "gemini-3.8-flash": {"input_usd_per_million_tokens": 1.5,'
        ' "output_usd_per_million_tokens": 7.5},'
        ' "gemini-embedding-9": {"input_usd_per_million_tokens": 0.1,'
        ' "output_usd_per_million_tokens": 0}}',
    )

    settings = Settings(_env_file=None)

    assert settings.model_prices["gemini-embedding-9"].input_usd_per_million_tokens == 0.1


# A negative price makes no sense and would make cost estimates go down with usage.
def test_negative_price_fails():
    with pytest.raises(ValidationError):
        ModelPrice(input_usd_per_million_tokens=-1, output_usd_per_million_tokens=0)


# Printing or serializing settings must never reveal the API key, because settings end up in logs.
def test_api_key_is_hidden_when_printed():
    settings = make_settings()

    assert FAKE_API_KEY not in repr(settings)
    assert FAKE_API_KEY not in str(settings)
    assert FAKE_API_KEY not in settings.model_dump_json()
    assert settings.gemini_api_key.get_secret_value() == FAKE_API_KEY


# Without a key nothing works, so the app must refuse to start instead of failing at the first call.
def test_missing_api_key_fails():
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


# A blank key (for example a copied .env.example) is as useless as a missing one.
def test_empty_api_key_fails():
    with pytest.raises(ValidationError):
        make_settings(gemini_api_key="")


# Each out-of-range value must be rejected at startup.
@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("generation_model", ""),
        ("embedding_dimensions", 64),
        ("embedding_dimensions", 4096),
        ("chunk_size_tokens", 0),
        ("chunk_overlap_tokens", -1),
        ("max_upload_mb", 0),
        ("max_pages", 0),
        ("max_question_chars", 0),
        ("max_llm_calls_per_day", 0),
        ("max_embed_requests_per_minute", 0),
        ("max_embed_tokens_per_minute", 0),
        ("retrieval_top_k", 0),
        ("retrieval_strategy", "semantic"),
        ("rrf_k", 0),
        ("fusion_alpha", 1.5),
        ("min_similarity_to_answer", 1.5),
        ("max_context_tokens", 0),
        ("generation_max_output_tokens", 0),
        ("generation_thinking_level", "extreme"),
        ("daily_budget_usd", 0),
    ],
)
def test_out_of_range_value_fails(field_name, bad_value):
    with pytest.raises(ValidationError):
        make_settings(**{field_name: bad_value})


# An overlap as large as the chunk would make the chunker repeat itself forever.
def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        make_settings(chunk_size_tokens=100, chunk_overlap_tokens=100)


# Fusion keeps the best retrieval_top_k of each search's candidates, so it needs at least that many.
def test_fusion_candidates_cannot_be_fewer_than_retrieval_top_k():
    with pytest.raises(ValidationError):
        make_settings(retrieval_top_k=10, fusion_candidates=5)


# Settings are read from a .env file using the RAGOPS_ prefix.
def test_reads_prefixed_values_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RAGOPS_GEMINI_API_KEY=key-from-file\nRAGOPS_MAX_PAGES=42\n")

    settings = Settings(_env_file=env_file)

    assert settings.gemini_api_key.get_secret_value() == "key-from-file"
    assert settings.max_pages == 42


# A typo in .env must stop the app, otherwise the setting would silently keep its default.
def test_misspelled_setting_in_env_file_fails(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RAGOPS_GEMINI_API_KEY=key-from-file\nRAGOPS_MAX_PAGE=42\n")

    with pytest.raises(ValidationError):
        Settings(_env_file=env_file)


# Environment variables work too, and a key without the RAGOPS_ prefix is ignored.
def test_reads_prefixed_environment_variables_only(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "key-from-another-project")
    monkeypatch.setenv("RAGOPS_GEMINI_API_KEY", "key-from-environment")
    monkeypatch.setenv("RAGOPS_EMBEDDING_DIMENSIONS", "1536")

    settings = Settings(_env_file=None)

    assert settings.gemini_api_key.get_secret_value() == "key-from-environment"
    assert settings.embedding_dimensions == 1536


# .env.example documents every setting, so it must list exactly the fields Settings has.
def test_env_example_documents_every_setting():
    env_example_text = ENV_EXAMPLE_PATH.read_text()
    documented_names = set(
        re.findall(r"^#?\s*(RAGOPS_[A-Z0-9_]+)=", env_example_text, re.MULTILINE)
    )

    expected_names = set()
    for field_name in Settings.model_fields:
        expected_names.add("RAGOPS_" + field_name.upper())

    assert documented_names == expected_names


def test_reranker_rules():
    from pydantic import ValidationError

    from ragops.config import Settings

    with pytest.raises(ValidationError, match="RAGOPS_COHERE_API_KEY"):
        Settings(_env_file=None, gemini_api_key="k", reranker="cohere")
    with pytest.raises(ValidationError, match="rerank_candidates"):
        Settings(_env_file=None, gemini_api_key="k", rerank_candidates=3, retrieval_top_k=6)
    settings = Settings(
        _env_file=None, gemini_api_key="k", reranker="cohere", cohere_api_key="cohere-secret-123"
    )
    assert "cohere-secret-123" not in repr(settings)  # the Cohere key is a secret too


# pgvector needs a PostgreSQL URL and the vector size its column has; the URL is secret.
def test_vector_store_rules():
    postgres_url = "postgresql+psycopg://ragops:db-secret-456@localhost:5432/ragops"
    with pytest.raises(ValidationError, match="PostgreSQL RAGOPS_DATABASE_URL"):
        Settings(_env_file=None, gemini_api_key="k", vector_store="pgvector")
    with pytest.raises(ValidationError, match="PostgreSQL RAGOPS_DATABASE_URL"):
        Settings(
            _env_file=None,
            gemini_api_key="k",
            vector_store="pgvector",
            database_url="sqlite:///data/ragops.sqlite3",
        )
    with pytest.raises(ValidationError, match="768"):
        Settings(
            _env_file=None,
            gemini_api_key="k",
            vector_store="pgvector",
            database_url=postgres_url,
            embedding_dimensions=1536,
        )
    settings = Settings(
        _env_file=None, gemini_api_key="k", vector_store="pgvector", database_url=postgres_url
    )
    assert "db-secret-456" not in repr(settings)
