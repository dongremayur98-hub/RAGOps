"""The RAGOps web page: upload, list and delete documents, and ask questions about them.

Start the API first, then the page, both from the repo root:
    uv run python -m ragops.api
    uv run streamlit run app/streamlit_app.py

The page is a client of the HTTP API (M4.5). It holds no business logic, no database and no
Gemini key, only the API's address (RAGOPS_API_URL, default http://127.0.0.1:8000).
From M5.2 the page asks for a login first. Each browser session has its own client, which
holds that session's token; when the API refuses the token (expired, or the user was
deactivated) the page forgets it and asks for a login again.
Streamlit runs this whole file again, top to bottom, on every click, so the page only lays
things out and calls the API. Model output and document text are shown with st.text, which
renders no Markdown and no HTML: a sentence such as ![x](http://evil.example/a.png) stays
literal text and can't make the browser fetch a URL.
"""

import logging

import streamlit as st

from ragops.api.schemas import ChatOut, ClarificationOut
from ragops.api_client import ApiError, ClientSettings, RagOpsClient
from ragops.logging_setup import configure_logging
from ragops.presentation import (
    answer_lines,
    cited_assets,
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


# Sets up JSON logging once per server process.
@st.cache_resource
def setup_logging() -> None:
    configure_logging()


# This browser session's client (tests put their own into the session state). Never shared
# between sessions: it carries one user's token.
def get_client() -> RagOpsClient:
    setup_logging()
    if "client" not in st.session_state:
        st.session_state["client"] = RagOpsClient(ClientSettings().api_url)
    return st.session_state["client"]


# True when the API refused the login itself; the token is then forgotten and the
# conversation cleared, so the next run asks for a login with this message.
def session_ended(client: RagOpsClient, error: Exception) -> bool:
    if not (isinstance(error, ApiError) and error.status == 401):
        return False
    client.logout()
    st.session_state["conversation_id"] = None
    st.session_state["history"] = []
    st.session_state["login_message"] = friendly_error(error)
    return True


# The login form. A failed login shows the API's message, the same for every failure.
def show_login(client: RagOpsClient) -> None:
    message = st.session_state.pop("login_message", None)
    if message is not None:
        st.info(message)
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        tenant = st.text_input("Organization", value="default")
        submitted = st.form_submit_button("Log in")
    if not submitted:
        return
    try:
        client.login(email.strip(), password, tenant.strip() or "default")
    except Exception as error:
        show_error(st, error)
    else:
        st.rerun()  # draw the page for the logged-in user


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
    if st.sidebar.button("Log out", key="logout"):
        client.logout()
        st.session_state["conversation_id"] = None
        st.session_state["history"] = []
        st.rerun()


# The PNG of a cited table, figure or scanned page, fetched once per browser session; None
# when the API refuses it (the document was deleted or unshared since).
def thumbnail(client: RagOpsClient, asset_id: str) -> bytes | None:
    thumbnails = st.session_state.setdefault("thumbnails", {})
    if asset_id not in thumbnails:
        try:
            thumbnails[asset_id] = client.asset_image(asset_id)
        except ApiError:
            thumbnails[asset_id] = None
    return thumbnails[asset_id]


# Sends a thumbs up or down for one answer and remembers it for this browser session. A failure
# is shown, never raised: a feedback button must not break the chat.
def rate_answer(client: RagOpsClient, trace_id: str, rating: str) -> None:
    try:
        client.rate_answer(trace_id, rating)
        st.session_state.setdefault("ratings", {})[trace_id] = rating
        st.session_state.pop("feedback_error", None)
    except Exception as error:
        logger.error("feedback failed: %s", type(error).__name__)
        st.session_state["feedback_error"] = friendly_error(error)


# One question and its answer: sentences, sources with thumbnails of cited tables and
# figures, the retrieved context, how it was answered and the trace id.
def show_turn(client: RagOpsClient, question: str, answer: ChatOut) -> None:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        for line in answer_lines(answer):
            st.text(line)
        for line in source_lines(answer):
            st.text(line)
        # Our own PNG bytes, never a URL from the model; the label is plain text.
        for source_id, asset_id in cited_assets(answer):
            picture = thumbnail(client, asset_id)
            if picture is not None:
                st.text(f"{source_id} as printed:")
                st.image(picture, width=320)
        with st.expander("Retrieved context"):
            for position, source in enumerate(answer.sources):
                st.text(context_heading(position, source))
                st.text(source.text)
        with st.expander("How this was answered"):
            for line in answer.details:
                st.text(line)
        st.caption(f"trace {answer.trace_id}")
        given = st.session_state.get("ratings", {}).get(answer.trace_id)
        up_column, down_column, note_column = st.columns([1, 1, 6])
        for column, rating, label in ((up_column, "up", "👍"), (down_column, "down", "👎")):
            column.button(
                label,
                key=f"rate-{rating}-{answer.trace_id}",
                on_click=rate_answer,
                args=(client, answer.trace_id, rating),
                type="primary" if given == rating else "secondary",
            )
        if given is not None:
            note_column.caption("Thanks, your rating was saved. Click the other to change it.")


def main() -> None:
    st.set_page_config(page_title="RAGOps")
    st.title("RAGOps")
    client = get_client()
    if not client.is_logged_in:
        show_login(client)
        st.stop()
    try:
        show_sidebar(client)
    except Exception as error:  # usually: the API is not running, or the login expired
        if session_ended(client, error):
            st.rerun()
        show_error(st, error)
        st.stop()

    # The API keeps the conversation; its earlier questions turn a follow-up ("and for
    # part-time staff?") into a standalone question before retrieval (M3.4).
    history = st.session_state.setdefault("history", [])
    # The agent may ask one question before answering; the next input is the reply to it.
    waiting = st.session_state.get("clarification")
    prompt = (
        "Your reply to the question below" if waiting else "Ask a question about your documents"
    )
    # A fixed key keeps the box the same widget when its prompt changes; without it Streamlit
    # sees a new widget and drops the reply typed into the old one.
    question = st.chat_input(prompt, key="chat-box")
    error_message = None
    if question is not None:
        try:
            if waiting:
                answer = client.answer_clarification(waiting["id"], question)
                st.session_state.pop("clarification")
                question = waiting["question"]
            else:
                answer = client.chat(question, st.session_state.get("conversation_id"))
            if isinstance(answer, ClarificationOut):
                st.session_state["clarification"] = {
                    "id": answer.clarification_id,
                    "question": question,
                    "ask": answer.question,
                }
            else:
                st.session_state["conversation_id"] = answer.conversation_id
                history.append((question, answer))
        except Exception as error:
            logger.error("ask failed: %s", type(error).__name__)
            if waiting and getattr(error, "status", None) == 404:  # the pause expired
                st.session_state.pop("clarification", None)
            if session_ended(client, error):
                st.rerun()
            error_message = friendly_error(error)

    for past_question, answer in history:
        show_turn(client, past_question, answer)
    if "clarification" in st.session_state:
        with st.chat_message("assistant"):
            st.text(st.session_state["clarification"]["ask"])  # plain text, like every answer
    if error_message is not None:
        st.error(error_message)
    if "feedback_error" in st.session_state:
        st.error(st.session_state["feedback_error"])


main()
