"""All RAGOps settings in one place, read from RAGOPS_* environment variables and the .env file.

Values are checked when Settings() is created, so a bad setting stops the app at startup
instead of failing later in the middle of a request.
"""

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    """Paid-tier price of one model, in US dollars per 1 million tokens."""

    # Frozen because the default price objects are shared by every Settings instance.
    model_config = ConfigDict(frozen=True)

    input_usd_per_million_tokens: float = Field(ge=0)
    # Gemini bills thinking tokens as output tokens.
    output_usd_per_million_tokens: float = Field(ge=0)


# Source: https://ai.google.dev/gemini-api/docs/pricing (Standard, paid tier, text input).
DEFAULT_MODEL_PRICES = {
    "gemini-3.5-flash-lite": ModelPrice(
        input_usd_per_million_tokens=0.30, output_usd_per_million_tokens=2.50
    ),
    # Already the price from 2027-01-01 (until then 0.75 / 3.75): the judge is first used in P2.
    "gemini-3.8-flash": ModelPrice(
        input_usd_per_million_tokens=1.50, output_usd_per_million_tokens=7.50
    ),
    # Embedding models have no output tokens.
    "gemini-embedding-2": ModelPrice(
        input_usd_per_million_tokens=0.20, output_usd_per_million_tokens=0.0
    ),
}


class Settings(BaseSettings):
    """Every value RAGOps can be configured with. .env.example documents each one."""

    # Only RAGOPS_ variables are read, so a key another project left in the shell is never used.
    # Unknown names in .env are rejected (pydantic-settings' default), which catches typos.
    model_config = SettingsConfigDict(env_prefix="RAGOPS_", env_file=".env")

    # Secret: SecretStr shows ********** when printed, so the key never lands in logs.
    gemini_api_key: SecretStr = Field(min_length=1)

    # Models. Codes change often, so they live only here, never in other modules.
    generation_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    judge_model: str = Field(default="gemini-3.8-flash", min_length=1)
    embedding_model: str = Field(default="gemini-embedding-2", min_length=1)
    # gemini-embedding-2 supports 128 to 3072 dimensions; 768 is one of Google's recommended sizes.
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)

    # Chunking: starting values from the plan, tuned by experiment in Phase 3.
    chunk_size_tokens: int = Field(default=512, gt=0)
    chunk_overlap_tokens: int = Field(default=64, ge=0)
    # How pages are split (M3.1): "sentence" splits plain page text by sentences; "markdown"
    # reads each page as Markdown and splits at its headings first, so a chunk stays in one
    # section. Each setup gets its own vector collection.
    chunker: Literal["sentence", "markdown"] = "sentence"

    # Retrieval and answering.
    retrieval_top_k: int = Field(default=6, gt=0)  # chunks retrieved per question
    # How chunks are found (P3): "vector" (embedding similarity), "bm25" (keyword search), or
    # both fused: "hybrid_rrf" (by rank) or "hybrid_relative" (by scaled score). The default is
    # "hybrid_rrf", chosen on the dev and test splits (ADR-0029).
    retrieval_strategy: Literal["vector", "bm25", "hybrid_rrf", "hybrid_relative"] = "hybrid_rrf"
    # Chunks each search returns before fusion keeps the best retrieval_top_k.
    fusion_candidates: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, gt=0)  # RRF score = sum of 1 / (rrf_k + rank)
    # hybrid_relative: the vector score's weight; the BM25 score gets 1 - fusion_alpha.
    fusion_alpha: float = Field(default=0.5, ge=0, le=1)
    # Reranking (M3.3): "none", or "cohere" (Cohere's rerank API; sends chunk text to Cohere,
    # so public documents only on a trial key). The reranker orders rerank_candidates chunks
    # and the best retrieval_top_k are kept. It stays "none" until an evaluation run shows
    # it helps.
    reranker: Literal["none", "cohere"] = "none"
    rerank_model: str = Field(default="rerank-v4.0-fast", min_length=1)
    rerank_candidates: int = Field(default=30, gt=0)
    rerank_timeout_seconds: float = Field(default=10.0, gt=0)
    cohere_api_key: SecretStr | None = None
    # Query side (M3.4). A follow-up ("and for part-time staff?") is rewritten into a
    # standalone question when there are earlier questions: one LLM call, only then.
    follow_up_rewriting: bool = True
    # "rewrite": one LLM call turns the question into a search query. "multi_query": one LLM
    # call writes multi_query_count other phrasings, each searched (one query embedding
    # each) and fused with RRF. Off until an evaluation run shows a gain.
    query_transform: Literal["none", "rewrite", "multi_query"] = "none"
    multi_query_count: int = Field(default=3, ge=1, le=5)
    # "neighbors": each chunk sent to the LLM also holds the chunks before and after it on
    # its page. Changes what the model sees, not what retrieval finds.
    context_expansion: Literal["none", "neighbors"] = "none"
    # Agentic RAG (P7). "auto": comparison and multi-part questions (agents/router.py) go to
    # the LangGraph agent, the rest to the single-pass pipeline; "always": every question.
    # Off until the multi-hop subset shows a gain. The agent splits a question into at most
    # agent_max_sub_questions, searches each (at most agent_max_tool_calls searches, one
    # query embedding each), grades the evidence (one LLM call per sub-question with any
    # good passage), retries what is missing at most agent_max_rewrites times, then answers.
    agent_mode: Literal["off", "auto", "always"] = "off"
    agent_max_sub_questions: int = Field(default=3, ge=1, le=5)
    agent_max_rewrites: int = Field(default=1, ge=0, le=3)
    agent_max_tool_calls: int = Field(default=6, ge=1, le=20)
    # One question's whole budget (M7.3): model calls, tokens (input + output), estimated cost
    # in USD and seconds. Exploring stops at 70% of any of them and the answer uses the rest;
    # a model call that would start past a limit raises AgentBudgetExceededError. The
    # recursion limit caps graph steps (the longest normal path is about 14).
    agent_max_llm_calls: int = Field(default=10, ge=1, le=50)
    agent_max_tokens: int = Field(default=60_000, ge=1_000)
    agent_max_cost_usd: float = Field(default=0.10, gt=0)
    agent_timeout_seconds: float = Field(default=90, gt=0)
    agent_recursion_limit: int = Field(default=25, ge=5, le=100)
    # The agent may pause once to ask the user a clarifying question (M7.3 part 2, ADR-0028).
    # Off until a run shows it helps. A paused run waits clarification_ttl_minutes.
    agent_clarification: bool = False
    clarification_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    # Abstention gate: if the best chunk's cosine similarity is below this, the system says
    # it doesn't know without calling the LLM. Calibrated on golden_v0 in M1.4; P2 recalibrates.
    min_similarity_to_answer: float = Field(default=0.55, ge=0, le=1)
    # Answer cache (M8.3, ADR-0023): an exact repeat of a first-turn question, by the same
    # tenant over the same readable documents, is answered from memory with no API call.
    # 0 entries = off (the default; a cache is turned on only after it is measured).
    answer_cache_entries: int = Field(default=0, ge=0)
    answer_cache_ttl_seconds: float = Field(default=3600.0, gt=0)
    max_context_tokens: int = Field(default=6000, gt=0)  # sources sent to the LLM, estimated
    # Includes thinking tokens, so it also caps what thinking can cost.
    # Reliability of chat calls (M8.3 part 2, ADR-0024). A person is waiting, so the answer,
    # the follow-up rewrite and the question's embedding give up sooner than ingestion does
    # (which keeps the patient 60 s x 5 attempts of build_http_options).
    interactive_timeout_seconds: float = Field(default=20.0, gt=0)
    interactive_max_attempts: int = Field(default=2, ge=1, le=5)
    # A second model for answers, tried once when the generation model fails with a server
    # error, a timeout or a rate limit (never for judges or vision). None = no fallback. It
    # needs a price in model_prices, like every configured model.
    generation_fallback_model: str | None = Field(default=None, min_length=1)
    generation_max_output_tokens: int = Field(default=1024, gt=0)
    generation_thinking_level: Literal["minimal", "low", "medium", "high"] = "minimal"
    # Answer judges (P2). Fixed, so judge results stay comparable between runs; claim lists
    # are longer than answers, and judging is worth some thinking.
    judge_max_output_tokens: int = Field(default=2048, gt=0)
    judge_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"

    # Multimodal ingestion (P6). Each step is off until an evaluation run shows it helps.
    # Images go to vision_model, a Gemini model that reads images; its calls have their own
    # daily cap and share the daily budget.
    vision_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    vision_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    vision_max_output_tokens: int = Field(default=4096, gt=0)
    max_vision_calls_per_day: int = Field(default=100, gt=0)
    # Scanned pages (too little text) are rendered and transcribed by vision_model, at most
    # max_ocr_pages_per_document per document; the rest stay empty. Transcribed chunks are
    # marked "ocr", because a model can misread.
    ocr_scanned_pages: bool = False
    max_ocr_pages_per_document: int = Field(default=50, ge=1)
    page_image_dpi: int = Field(default=150, ge=72, le=300)
    # Tables found by PyMuPDF become table assets and Markdown table chunks (header repeated
    # in each piece of a long table), next to the page's text chunks. Local, no API calls,
    # but about half a second a page. It changes which chunks exist, so the chunker id (and
    # the collection name) gets "-tables".
    extract_tables: bool = False
    # Figures (pictures, and charts drawn as vector graphics) covering at least
    # min_figure_area_ratio of their page are described by vision_model: one call each, a
    # picture repeated in the document once, at most max_figures_per_document calls per
    # document. Descriptions become "figure" chunks; like tables they change the chunk set,
    # so the chunker id gets "-figures".
    describe_figures: bool = False
    max_figures_per_document: int = Field(default=20, ge=1)
    min_figure_area_ratio: float = Field(default=0.04, gt=0, lt=1)
    # Sends the pictures of up to max_attached_images figures in the answer's context along
    # with the question, so the answer model reads the chart itself, not only its description.
    attach_figure_images: bool = False
    max_attached_images: int = Field(default=3, ge=1, le=10)

    # Limits on what users can send.
    max_upload_mb: int = Field(default=25, gt=0)
    max_pages: int = Field(default=500, gt=0)
    max_question_chars: int = Field(default=2000, gt=0)

    # Cost and usage caps. The owner kept these defaults in M0.2 (2026-12-15). Lower them in
    # .env if your project's limits in AI Studio are smaller.
    max_llm_calls_per_day: int = Field(default=200, gt=0)
    # Judge calls have their own cap, so an evaluation run can't use up the app's answers.
    max_judge_calls_per_day: int = Field(default=250, gt=0)
    max_embed_requests_per_minute: int = Field(default=30, gt=0)
    # The free tier allowed about 39,000-51,000 embedding tokens per minute when measured
    # (2026-12-15). Ingestion paces itself below this, so requests aren't refused with 429.
    max_embed_tokens_per_minute: int = Field(default=30_000, gt=0)
    daily_budget_usd: float = Field(default=1.0, gt=0)
    # Each tenant's own daily share of the estimated spend (M8.3); None = no per-tenant cap,
    # only daily_budget_usd for everyone together.
    tenant_daily_budget_usd: float | None = Field(default=None, gt=0)

    # Paid-tier prices, used to estimate cost even on the free tier, so the budget cap
    # already works when billing is switched on. Re-check them when prices_checked_on is old.
    model_prices: dict[str, ModelPrice] = Field(default_factory=lambda: dict(DEFAULT_MODEL_PRICES))
    prices_checked_on: date = date(2026, 12, 15)

    # Uploaded originals, the database file and the vector index live under this folder.
    data_dir: Path = Path("data")
    # The database for documents, jobs and conversations. None means a SQLite file,
    # data_dir/ragops.sqlite3. A PostgreSQL URL looks like
    # postgresql+psycopg://user:password@localhost:5432/ragops; it holds a password, so it is
    # secret.
    database_url: SecretStr | None = None
    # Where chunks and vectors live: "chroma" (files under data_dir/chroma) or "pgvector"
    # (the chunks table; needs a PostgreSQL database_url and 768-dimension embeddings).
    # With pgvector, keyword search is PostgreSQL full-text search instead of BM25.
    vector_store: Literal["chroma", "pgvector"] = "chroma"

    # Background jobs (M4.3). A job is tried up to job_max_attempts times, waiting
    # job_retry_seconds before the first retry and twice as long before each next one.
    job_max_attempts: int = Field(default=3, ge=1, le=10)
    job_retry_seconds: float = Field(default=30.0, gt=0)
    # A running job not finished within this long is taken over by another worker. Long
    # enough for a big PDF whose embeddings are paced by the per-minute limit.
    job_lease_seconds: float = Field(default=1800.0, ge=60)
    # How long an idle worker waits before looking for new jobs again.
    worker_poll_seconds: float = Field(default=2.0, gt=0, le=60)
    # The address "python -m ragops.api" listens on. Localhost only by default (plain HTTP and
    # no TLS); the Docker image sets 0.0.0.0, which only means "inside the container", and
    # the port must then be published on localhost (docs/adr/0020-docker-image.md).
    api_host: str = "127.0.0.1"
    # Where the web page (app/streamlit_app.py) finds the API ("python -m ragops.api").
    api_url: str = "http://127.0.0.1:8000"

    # Logins (M5.2). The API signs access tokens with jwt_secret (HS256); it refuses to start
    # without one. Anyone with the secret can sign in as anybody, so keep it out of git.
    jwt_secret: SecretStr | None = Field(default=None, min_length=32)
    access_token_minutes: int = Field(default=30, ge=1, le=24 * 60)

    # Rate limits (M5.4): requests a minute, with bursts up to the same number. Over the
    # limit the API answers 429 with Retry-After. Counted in each API process's memory.
    chat_requests_per_minute_per_user: int = Field(default=20, ge=1)
    # All users of one tenant together, so one tenant can't use up the shared Gemini quota.
    chat_requests_per_minute_per_tenant: int = Field(default=200, ge=1)
    uploads_per_minute_per_user: int = Field(default=30, ge=1)
    # Login attempts for one email in one tenant, which slows password guessing.
    login_attempts_per_minute_per_account: int = Field(default=10, ge=1)
    # Debugging only: traces also hold the question with emails, phone, card and Social
    # Security numbers and IP addresses masked (redaction.py). Names and other text stay, so
    # it is off by default and must stay off for private documents.
    trace_masked_questions: bool = False
    # Langfuse Cloud tracing (M8.2, ADR-0021). Set both keys to turn it on; with neither,
    # nothing is sent anywhere. What is sent: ids, timings, tokens, cost, scores (no text).
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    # Lowercase letters, digits, "-" and "_", not starting with "langfuse" (Langfuse's rule).
    langfuse_environment: str = Field(default="default", pattern=r"^[a-z0-9_-]+$")

    # One Langfuse key alone cannot sign in, so it is a typo; fail at startup.
    @model_validator(mode="after")
    def check_langfuse_keys_come_together(self):
        if (self.langfuse_public_key is None) != (self.langfuse_secret_key is None):
            raise ValueError("langfuse_public_key and langfuse_secret_key must be set together")
        if self.langfuse_environment.startswith("langfuse"):
            raise ValueError("langfuse_environment must not start with 'langfuse'")
        return self

    # Checks rules that involve two fields at once, which single-field limits cannot express.
    @model_validator(mode="after")
    def check_chunk_overlap_is_smaller_than_chunk_size(self):
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                f"chunk_overlap_tokens ({self.chunk_overlap_tokens}) must be smaller than "
                f"chunk_size_tokens ({self.chunk_size_tokens})"
            )
        return self

    # Fusion keeps the best retrieval_top_k of the candidates, so it needs at least that many.
    @model_validator(mode="after")
    def check_fusion_candidates_cover_retrieval_top_k(self):
        if self.fusion_candidates < self.retrieval_top_k:
            raise ValueError(
                f"fusion_candidates ({self.fusion_candidates}) must be at least "
                f"retrieval_top_k ({self.retrieval_top_k})"
            )
        return self

    # The reranker orders candidates and keeps the best retrieval_top_k, so it needs at least
    # that many, and Cohere needs a key.
    @model_validator(mode="after")
    def check_reranker_settings(self):
        if self.rerank_candidates < self.retrieval_top_k:
            raise ValueError(
                f"rerank_candidates ({self.rerank_candidates}) must be at least "
                f"retrieval_top_k ({self.retrieval_top_k})"
            )
        if self.reranker == "cohere" and self.cohere_api_key is None:
            raise ValueError("reranker 'cohere' needs RAGOPS_COHERE_API_KEY")
        return self

    # pgvector stores chunks in PostgreSQL, in a column sized for 768 dimensions.
    @model_validator(mode="after")
    def check_vector_store_settings(self):
        if self.vector_store != "pgvector":
            return self
        url = "" if self.database_url is None else self.database_url.get_secret_value()
        if not url.startswith("postgresql"):
            raise ValueError("vector_store 'pgvector' needs a PostgreSQL RAGOPS_DATABASE_URL")
        if self.embedding_dimensions != 768:
            raise ValueError(
                f"vector_store 'pgvector' stores 768-dimension vectors, not"
                f" {self.embedding_dimensions}"
            )
        return self

    # Every configured model needs a price; a missing one would be costed at $0 and
    # silently switch off the budget cap.
    @model_validator(mode="after")
    def check_every_configured_model_has_a_price(self):
        configured_models = [
            self.generation_model,
            self.judge_model,
            self.embedding_model,
            self.vision_model,
        ]
        if self.generation_fallback_model is not None:
            configured_models.append(self.generation_fallback_model)
        for model_name in configured_models:
            if model_name not in self.model_prices:
                raise ValueError(
                    f"No price for model '{model_name}'. Add it to RAGOPS_MODEL_PRICES "
                    f"(see .env.example)."
                )
        return self
