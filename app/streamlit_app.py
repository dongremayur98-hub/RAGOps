"""The RAGOps web page: upload, list and delete PDFs, and ask questions about them.

Run from the repo root:
    uv run streamlit run app/streamlit_app.py

Streamlit runs this whole file again, top to bottom, on every click. So the page only lays
things out and calls RagService; all logic lives in src/ragops. Model output and document
text are shown with st.text, which renders no Markdown and no HTML: a sentence such as
![x](http://evil.example/a.png) stays literal text and can't make the browser fetch a URL.
"""

import logging
import tempfile
from pathlib import Path

import streamlit as st

from ragops.config import Settings
from ragops.logging_setup import configure_logging
from ragops.models import Answer
from ragops.presentation import (
    answer_lines,
    check_upload_size,
    context_heading,
    document_line,
    friendly_error,
    retrieval_details,
    source_lines,
)
from ragops.service import RagService, build_service

logger = logging.getLogger("ragops.app")


# Builds the real service once per server process; every browser tab shares it.
@st.cache_resource
def build_real_service() -> RagService:
    configure_logging()
    return build_service(Settings())


# The service tests put into the session state, or the real one.
def get_service() -> RagService:
    if "service" in st.session_state:
        return st.session_state["service"]
    return build_real_service()


# Shows an error sentence; unexpected errors also go to the log, which never holds the key.
def show_error(container, error: Exception) -> None:
    logger.error("ui action failed: %s", type(error).__name__)
    container.error(friendly_error(error))


# Ingests the uploaded file from a temporary copy, after checking its size.
def ingest_upload(service: RagService, upload) -> None:
    too_big = check_upload_size(upload.size, service.settings.max_upload_mb)
    if too_big is not None:
        st.sidebar.error(too_big)
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"  # never the user's filename, which could hold "../"
        path.write_bytes(upload.getvalue())
        result = service.ingest(path, upload.name)
    if result.ingested:
        st.sidebar.success("Ingested.")
    else:
        st.sidebar.info("This file was ingested before; nothing to do.")


# The sidebar: the free-tier warning, upload, the document list and today's spend.
def show_sidebar(service: RagService) -> None:
    st.sidebar.warning("Free Gemini tier: upload public documents only.")

    upload = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])
    # Only this click ingests; the reruns that follow other clicks leave the upload alone.
    if st.sidebar.button("Ingest", key="ingest", disabled=upload is None):
        try:
            ingest_upload(service, upload)
        except Exception as error:
            show_error(st.sidebar, error)

    st.sidebar.subheader("Documents")
    documents = service.list_documents()
    if not documents:
        st.sidebar.text("No documents yet.")
    for record in documents:
        st.sidebar.text(document_line(record))
        if st.sidebar.button("Delete", key="delete-" + record.id):
            try:
                service.delete_document(record.id)
            except Exception as error:
                show_error(st.sidebar, error)
            else:
                st.rerun()  # draw the list again without the deleted document

    spent = service.usage_ledger.spent_today_usd()
    st.sidebar.text(f"Spent today: ${spent:.4f} (estimated)")


# One question and its answer: sentences, sources, the retrieved context, how it was
# answered and the trace id.
def show_turn(question: str, answer: Answer, details: list[str]) -> None:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        for line in answer_lines(answer):
            st.text(line)
        for line in source_lines(answer):
            st.text(line)
        with st.expander("Retrieved context"):
            for position, chunk in enumerate(answer.sources):
                st.text(context_heading(position, chunk))
                st.text(chunk.text)
        with st.expander("How this was answered"):
            for line in details:
                st.text(line)
        st.caption(f"trace {answer.trace_id}")


def main() -> None:
    st.set_page_config(page_title="RAGOps")
    st.title("RAGOps")
    try:
        service = get_service()
    except Exception as error:
        logger.error("could not build the service: %s", type(error).__name__)
        st.error("RAGOps could not start. Check .env against .env.example.")
        st.stop()

    show_sidebar(service)

    # Earlier questions go with each new one, so a follow-up ("and for part-time staff?") is
    # rewritten into a standalone question before retrieval (M3.4).
    history = st.session_state.setdefault("history", [])
    question = st.chat_input("Ask a question about your documents")
    error_message = None
    if question is not None:
        earlier_questions = [turn[0] for turn in history]
        try:
            answer, _retrieved, stage_seconds = service.ask_with_details(
                question, history=earlier_questions
            )
            history.append((question, answer, retrieval_details(service.settings, stage_seconds)))
        except Exception as error:
            logger.error("ask failed: %s", type(error).__name__)
            error_message = friendly_error(error)

    for past_question, answer, details in history:
        show_turn(past_question, answer, details)
    if error_message is not None:
        st.error(error_message)


main()
