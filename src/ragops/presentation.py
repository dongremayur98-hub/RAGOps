"""Formatting for the UI: answers, sources, documents and errors as plain strings.

No Streamlit here, so it is tested on its own. The UI shows these strings with st.text,
which renders no Markdown and no HTML: model output like ![x](http://...) stays text.
"""

from ragops.config import Settings
from ragops.ingestion.pipeline import IngestionError
from ragops.ingestion.validation import InvalidFileError
from ragops.models import Answer, DocumentRecord, RetrievedChunk
from ragops.providers.gemini import UsageLimitError
from ragops.service import InvalidQuestionError
from ragops.storage.document_registry import DocumentNotFoundError

# What the user reads for each reason the system abstained.
ABSTAIN_MESSAGES = {
    "no_sources": "I don't know: no documents are indexed yet, or none match the filter.",
    "low_similarity": "I don't know: the documents don't seem to cover this question.",
    "model_found_no_answer": "I don't know: the retrieved passages don't answer this question.",
    "no_cited_sentences": (
        "I don't know: the draft answer could not be tied to the sources, so it was withheld."
    ),
}

# Errors whose message was written for users, so it can be shown as it is.
_USER_FACING_ERRORS = (InvalidFileError, InvalidQuestionError, IngestionError)


# The answer's sentences, each followed by the sources it cites, or the abstain message.
def answer_lines(answer: Answer) -> list[str]:
    if not answer.answer_found:
        return [ABSTAIN_MESSAGES.get(answer.abstain_reason, "I don't know.")]
    lines = []
    for sentence in answer.sentences:
        lines.append(f"{sentence.text} [{', '.join(sentence.source_ids)}]")
    return lines


# One line per cited source: its id, file and page.
def source_lines(answer: Answer) -> list[str]:
    lines = []
    for citation in answer.citations:
        lines.append(f"{citation.source_id}: {citation.filename}, page {citation.page_number}")
    return lines


# The heading of one retrieved chunk in the context inspector.
def context_heading(position: int, chunk: RetrievedChunk) -> str:
    return (
        f"S{position + 1} · {chunk.filename} · page {chunk.page_number}"
        f" · similarity {chunk.similarity:.3f}"
    )


# The most of a failure reason the document list shows; a raw API error can be ~1,000 chars.
MAX_ERROR_CHARS = 100


# A document in the list: name, status, pages, and chunks or the start of the failure reason.
def document_line(record: DocumentRecord) -> str:
    parts = [record.filename, record.status, f"{record.page_count} pages"]
    if record.status == "failed" and record.error_message:
        reason = record.error_message
        if len(reason) > MAX_ERROR_CHARS:
            reason = reason[:MAX_ERROR_CHARS].rstrip() + "…"
        parts.append(reason)
    elif record.chunk_count is not None:
        parts.append(f"{record.chunk_count} chunks")
    return " · ".join(parts)


# A message when an upload is too big, checked before the file is written anywhere.
def check_upload_size(size_bytes: int, max_upload_mb: int) -> str | None:
    if size_bytes > max_upload_mb * 1024 * 1024:
        return f"the file is larger than {max_upload_mb} MB"
    return None


# A sentence a user can act on. Unknown errors show only their type, never their message,
# which could hold paths or other internal details.
def friendly_error(error: Exception) -> str:
    if isinstance(error, _USER_FACING_ERRORS):
        return str(error)
    if isinstance(error, UsageLimitError):
        return f"Daily limit reached: {error}"
    if isinstance(error, DocumentNotFoundError):
        return "That document no longer exists."
    if type(error).__name__ in ("ClientError", "ServerError"):  # google-genai API errors
        return "Gemini refused or failed the request (often a rate limit). Try again in a minute."
    return f"Something went wrong ({type(error).__name__}). The details are in the logs."


# The retrieval setup and each stage's time, for the "How this was answered" panel (M3.5).
def retrieval_details(settings: Settings, stage_seconds: dict[str, float]) -> list[str]:
    lines = [
        f"strategy: {settings.retrieval_strategy}"
        + (
            f" (alpha {settings.fusion_alpha})"
            if settings.retrieval_strategy == "hybrid_relative"
            else ""
        ),
        f"reranker: {settings.reranker}",
        f"query transform: {settings.query_transform}",
        f"context expansion: {settings.context_expansion}",
        f"chunks: {settings.chunker}-{settings.chunk_size_tokens}-{settings.chunk_overlap_tokens},"
        f" top {settings.retrieval_top_k}",
    ]
    if "rerank_skipped" in stage_seconds:
        lines.append("reranking was skipped: the reranker failed, so the fused order was kept")
    for stage, seconds in stage_seconds.items():
        lines.append(f"{stage}: {seconds:.3f} s")
    lines.append(f"total: {sum(stage_seconds.values()):.3f} s")
    return lines
