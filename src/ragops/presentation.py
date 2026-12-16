"""Formatting for the UI: answers, sources, documents and errors as plain strings.

The helpers read attributes only, so they format the service's dataclasses (scripts) and the
API's response models (the web page) alike. No Streamlit here, so it is tested on its own.
The UI shows these strings with st.text, which renders no Markdown and no HTML: model output
like ![x](http://...) stays text.
"""

import httpx

from ragops.api_client import ApiError
from ragops.config import Settings
from ragops.db.documents import DocumentNotFoundError
from ragops.ingestion.pipeline import IngestionError
from ragops.ingestion.sections import location_noun
from ragops.ingestion.validation import InvalidFileError
from ragops.models import Answer, DocumentRecord, RetrievedChunk
from ragops.providers.gemini import UsageLimitError
from ragops.service import InvalidQuestionError

# What the user reads for each reason the system abstained.
ABSTAIN_MESSAGES = {
    "no_sources": "I don't know: no documents are indexed yet, or none match the filter.",
    "low_similarity": "I don't know: the documents don't seem to cover this question.",
    "model_found_no_answer": "I don't know: the retrieved passages don't answer this question.",
    "no_cited_sentences": (
        "I don't know: the draft answer could not be tied to the sources, so it was withheld."
    ),
}

# How a passage that isn't plain page text is labelled next to its citation (P6).
KIND_LABELS = {"ocr": "scanned page", "table": "table", "figure": "figure"}
# The most thumbnails one answer shows.
MAX_THUMBNAILS = 3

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


# One line per cited source: its id, file and page (section for DOCX and Markdown).
# A table, figure or scanned page adds its kind: "S2: p15.pdf, page 29, table".
def source_lines(answer: Answer) -> list[str]:
    lines = []
    for citation in answer.citations:
        location = f"{location_noun(citation.filename)} {citation.page_number}"
        line = f"{citation.source_id}: {citation.filename}, {location}"
        label = KIND_LABELS.get(_source_kind(answer, citation.source_id))
        if label is not None:
            line += f", {label}"
        lines.append(line)
    return lines


# The kind of the passage a source id ("S2") names, or None when the answer has no sources
# (a stored answer).
def _source_kind(answer, source_id: str) -> str | None:
    sources = getattr(answer, "sources", None) or []
    position = int(source_id.removeprefix("S")) - 1
    if 0 <= position < len(sources):
        return getattr(sources[position], "kind", "text")
    return None


# The assets of the answer's citations that have a picture to show, once each, in citation
# order, at most MAX_THUMBNAILS: (source id, asset id) pairs.
def cited_assets(answer: Answer) -> list[tuple[str, str]]:
    pairs = []
    seen = set()
    for citation in answer.citations:
        asset_id = getattr(citation, "asset_id", None)
        if asset_id is None or asset_id in seen:
            continue
        seen.add(asset_id)
        pairs.append((citation.source_id, asset_id))
    return pairs[:MAX_THUMBNAILS]


# The heading of one retrieved chunk in the context inspector.
def context_heading(position: int, chunk: RetrievedChunk) -> str:
    heading = (
        f"S{position + 1} · {chunk.filename} · {location_noun(chunk.filename)} {chunk.page_number}"
    )
    label = KIND_LABELS.get(getattr(chunk, "kind", "text"))
    if label is not None:
        heading += f" · {label}"
    return heading + f" · similarity {chunk.similarity:.3f}"


# The most of a failure reason the document list shows; a raw API error can be ~1,000 chars.
MAX_ERROR_CHARS = 100


# A document in the list: name, status, pages, and chunks or the start of the failure reason.
def document_line(record: DocumentRecord) -> str:
    parts = [
        record.filename,
        record.status,
        f"{record.page_count} {location_noun(record.filename)}s",
    ]
    if record.status == "failed" and record.error_message:
        reason = record.error_message
        if len(reason) > MAX_ERROR_CHARS:
            reason = reason[:MAX_ERROR_CHARS].rstrip() + "…"
        parts.append(reason)
    elif record.chunk_count is not None:
        parts.append(f"{record.chunk_count} chunks")
    return " · ".join(parts)


# A sentence a user can act on. Unknown errors show only their type, never their message,
# which could hold paths or other internal details.
def friendly_error(error: Exception) -> str:
    if isinstance(error, ApiError):  # the API's messages are written for users
        if error.status >= 500:
            return f"{error.message} (request {error.request_id})"
        return error.message
    if isinstance(error, httpx.TransportError):
        return "The RAGOps API is not reachable. Start it with: uv run python -m ragops.api"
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
