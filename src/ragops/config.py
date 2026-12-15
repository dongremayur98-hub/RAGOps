"""All RAGOps settings in one place, read from RAGOPS_* environment variables and the .env file.

Values are checked when Settings() is created, so a bad setting stops the app at startup
instead of failing later in the middle of a request.
"""

from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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

    # Limits on what users can send.
    max_upload_mb: int = Field(default=25, gt=0)
    max_pages: int = Field(default=500, gt=0)
    max_question_chars: int = Field(default=2000, gt=0)

    # Cost and usage caps. Starting values: calibrate in M0.2 against the AI Studio rate limits.
    max_llm_calls_per_day: int = Field(default=200, gt=0)
    max_embed_requests_per_minute: int = Field(default=30, gt=0)
    daily_budget_usd: float = Field(default=1.0, gt=0)

    # Uploaded originals, the document registry and the vector index live under this folder.
    data_dir: Path = Path("data")

    # Checks rules that involve two fields at once, which single-field limits cannot express.
    @model_validator(mode="after")
    def check_chunk_overlap_is_smaller_than_chunk_size(self):
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError(
                f"chunk_overlap_tokens ({self.chunk_overlap_tokens}) must be smaller than "
                f"chunk_size_tokens ({self.chunk_size_tokens})"
            )
        return self
