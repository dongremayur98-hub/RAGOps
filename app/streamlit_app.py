"""The RAGOps web page: upload, list and delete documents, and ask questions about them.

Start the API first, then the page, both from the repo root:
    uv run python -m ragops.api
    uv run streamlit run app/streamlit_app.py

The page is a client of the HTTP API (M4.5). It holds no business logic, no database and no
Gemini key, only the API's address (RAGOPS_API_URL, default http://127.0.0.1:8000).
Streamlit runs this whole file again, top to bottom, on every click, so the page only lays
things out and calls the API. Model output and document text are shown with st.text, which
renders no Markdown and no HTML: a sentence such as ![x](http://evil.example/a.png) stays
literal text and can't make the browser fetch a URL.
"""

import logging

import streamlit as st

from ragops.api.schemas import ChatOut
from ragops.api_client import ClientSettings, RagOpsClient
from ragops.logging_setup import configure_logging
from ragops.presentation import (
    answer_lines,
    context_heading,
    document_line,
    friendly_error,
    source_lines,
)

logger = logging.getLogger("ragops.app")

UPLOAD_TYPES = ["pdf", "docx", "md"]
# How long an upload waits for its ingestion job. A longer job carries on in the background,
# and the document list shows how far it got.
JOB_WAIT_SECONDS = 60.0


# Builds the real client once per server process; every browser tab shares it.
@st.cache_resource
def build_real_client() -> RagOpsClient:
    configure_logging()
    return RagOpsClient(ClientSettings().api_url)


# The client tests put into the session state, or the real one.
def get_client() -> RagOpsClient:
    if "client" in st.session_state:
        return st.session_state["client"]
    return build_real_client()


# Shows an error sentence; unexpected errors also go to the log, which never holds the key.
def show_error(container, error: Exception) -> None:
    logger.error("ui action failed: %s", type(error).__name__)
    container.error(friendly_error(error))


# Uploads the file, then waits for its ingestion job and says how it ended.
def upload_file(client: RagOpsClient, upload) -> None:
    uploaded = client.upload(upload.name, upload.getvalue())
    if uploaded.job is None:
        st.sidebar.info("This file was ingested before; nothing to do.")
        return
    with st.sidebar, st.spinner("Ingesting..."):
        job = client.wait_for_job(uploaded.job.id, JOB_WAIT_SECONDS)
    if job.status == "succeeded":
        st.sidebar.success("Ingested.")
    elif job.status == "failed":
        st.sidebar.error("Ingestion failed; the document list shows why.")
    else:
        st.sidebar.info("Still ingesting in the background; the document list shows its progress.")


# The sidebar: the free-tier warning, upload, the document list and today's spend.
def show_sidebar(client: RagOpsClient) -> None:
    st.sidebar.warning("Free Gemini tier: upload public documents only.")

    upload = st.sidebar.file_uploader("Upload a PDF, Word or Markdown file", type=UPLOAD_TYPES)
    # Only this click uploads; the reruns that follow other clicks leave the upload alone.
    if st.sidebar.button("Ingest", key="ingest", disabled=upload is None):
        try:
            upload_file(client, upload)
        except Exception as error:
            show_error(st.sidebar, error)

    st.sidebar.subheader("Documents")
    documents = client.list_documents()
    if not documents:
        st.sidebar.text("No documents yet.")
    for record in documents:
        st.sidebar.text(document_line(record))
        if st.sidebar.button("Delete", key="delete-" + record.id):
            try:
                client.delete_document(record.id)
            except Exception as error:
                show_error(st.sidebar, error)
            else:
                st.rerun()  # draw the list again without the deleted document

    st.sidebar.text(f"Spent today: ${client.spent_today_usd():.4f} (estimated)")
    if st.sidebar.button("New conversation", key="new-conversation"):
        st.session_state["conversation_id"] = None
        st.session_state["history"] = []


# One question and its answer: sentences, sources, the retrieved context, how it was
# answered and the trace id.
def show_turn(question: str, answer: ChatOut) -> None:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        for line in answer_lines(answer):
            st.text(line)
        for line in source_lines(answer):
            st.text(line)
        with st.expander("Retrieved context"):
            for position, source in enumerate(answer.sources):
                st.text(context_heading(position, source))
                st.text(source.text)
        with st.expander("How this was answered"):
            for line in answer.details:
                st.text(line)
        st.caption(f"trace {answer.trace_id}")


def main() -> None:
    st.set_page_config(page_title="RAGOps")
    st.title("RAGOps")
    client = get_client()
    try:
        show_sidebar(client)
    except Exception as error:  # usually: the API is not running
        show_error(st, error)
        st.stop()

    # The API keeps the conversation; its earlier questions turn a follow-up ("and for
    # part-time staff?") into a standalone question before retrieval (M3.4).
    history = st.session_state.setdefault("history", [])
    question = st.chat_input("Ask a question about your documents")
    error_message = None
    if question is not None:
        try:
            answer = client.chat(question, st.session_state.get("conversation_id"))
            st.session_state["conversation_id"] = answer.conversation_id
            history.append((question, answer))
        except Exception as error:
            logger.error("ask failed: %s", type(error).__name__)
            error_message = friendly_error(error)

    for past_question, answer in history:
        show_turn(past_question, answer)
    if error_message is not None:
        st.error(error_message)


main()
