"""Tests for the agent's one clarifying question (M7.3 part 2, ADR-0028): the pause, the resume
(also in a new process's worth of objects), and that a checkpoint never holds document text.
All offline: a ScriptedLLM and a SQLite saver in tmp_path."""

import sqlite3

import pytest
from test_agent import ScriptedLLM, Searches, chunk, settings

from ragops.agents.checkpoint import sqlite_checkpointer
from ragops.agents.graph import INTERRUPT_KEY, build_agent_graph
from ragops.agents.nodes import EvidenceGrade, SubQuestions
from ragops.generation.answer import answer_question

ASK = SubQuestions(questions=["Plan A?", "Plan B?"], clarifying_question="Which two plans?")
AFTER_REPLY = SubQuestions(questions=["Senate term?", "House term?"])
CANARY = "CANARY-DOCUMENT-TEXT-7731"


def make_graph(tmp_path, llm, searches, **overrides):
    config = settings(**overrides)
    saver = sqlite_checkpointer(tmp_path / "checkpoints.sqlite3")

    def answer(question, context, generate_json):
        return answer_question(question, context, config, generate_json)

    graph = build_agent_graph(config, searches, llm, answer, checkpointer=saver, clarification=True)
    return graph, saver


def thread(name="t1"):
    return {"configurable": {"thread_id": name}, "recursion_limit": 25}


def stored_bytes(tmp_path) -> bytes:
    # Every byte of every table in the checkpoint file.
    connection = sqlite3.connect(tmp_path / "checkpoints.sqlite3")
    rows = []
    for (name,) in connection.execute("select name from sqlite_master where type = 'table'"):
        for row in connection.execute(f'select * from "{name}"'):
            rows.append(repr(row))
    connection.close()
    return "\n".join(rows).encode()


def searches_with_canary():
    return Searches(
        {
            "Senate term?": [chunk("s1", text=CANARY)],
            "House term?": [chunk("h1", text=CANARY)],
        }
    )


def test_an_ambiguous_question_pauses_before_any_search(tmp_path):
    llm = ScriptedLLM(subs=[ASK, AFTER_REPLY])
    searches = searches_with_canary()
    graph, _ = make_graph(tmp_path, llm, searches)

    state = graph.invoke({"question": "Compare the two plans"}, thread())

    assert state[INTERRUPT_KEY][0].value == {"question": "Which two plans?"}
    assert searches.queries == []  # nothing was searched, so nothing was read
    assert llm.count(SubQuestions) == 1


def test_the_reply_resumes_and_the_second_decompose_cannot_ask_again(tmp_path):
    again = SubQuestions(questions=["Senate term?", "House term?"], clarifying_question="And?")
    llm = ScriptedLLM(subs=[ASK, again])
    searches = searches_with_canary()
    graph, _ = make_graph(tmp_path, llm, searches)
    graph.invoke({"question": "Compare the two plans"}, thread())

    state = graph.resume("the Senate and the House", thread())

    assert INTERRUPT_KEY not in state
    assert state["answer"].answer_found
    assert "the user clarified: the Senate and the House" in state["question"]
    assert llm.count(SubQuestions) == 2
    assert searches.queries == ["Senate term?", "House term?"]
    # The budget's counters add up across the pause: decompose twice, 2 grades, 1 answer.
    assert state["llm_calls"] == 5


def test_a_run_resumes_in_a_new_process(tmp_path):
    llm = ScriptedLLM(subs=[ASK, AFTER_REPLY])
    first, saver = make_graph(tmp_path, llm, searches_with_canary())
    first.invoke({"question": "Compare the two plans"}, thread())
    saver.conn.close()  # "the process ends"

    llm_after_restart = ScriptedLLM(subs=[AFTER_REPLY])
    second, _ = make_graph(tmp_path, llm_after_restart, searches_with_canary())
    state = second.resume("the Senate and the House", thread())

    assert state["answer"].answer_found


def test_a_checkpoint_never_holds_document_text(tmp_path):
    llm = ScriptedLLM(subs=[ASK, AFTER_REPLY])
    graph, _ = make_graph(tmp_path, llm, searches_with_canary())

    graph.invoke({"question": "Compare the two plans"}, thread())
    paused = stored_bytes(tmp_path)
    state = graph.resume("the Senate and the House", thread())

    assert state["answer"].answer_found  # the back graph really did read the canary...
    assert CANARY.encode() in str(state["found"]).encode()
    assert CANARY.encode() not in paused  # ...and the checkpoint never had it
    assert CANARY.encode() not in stored_bytes(tmp_path)
    assert b"Which two plans?" in paused  # (the checkpoint does hold the user's own text)


def test_no_clarification_without_the_setting(tmp_path):
    llm = ScriptedLLM(subs=[ASK], grades=[EvidenceGrade(answered=True, next_query="")])
    config = settings()

    def answer(question, context, generate_json):
        return answer_question(question, context, config, generate_json)

    graph = build_agent_graph(config, Searches({"Plan A?": [chunk("a")]}), llm, answer)
    state = graph.invoke({"question": "Compare the two plans"})

    assert INTERRUPT_KEY not in state
    assert state["sub_questions"] == ["Plan A?", "Plan B?"]


def test_pausing_needs_a_checkpointer():
    config = settings()
    with pytest.raises(ValueError, match="checkpointer"):
        build_agent_graph(config, Searches({}), ScriptedLLM(), lambda *a: None, clarification=True)


def test_the_serializer_refuses_types_beyond_langgraphs_own(tmp_path):
    from dataclasses import dataclass

    from ragops.agents.checkpoint import strict_serializer

    @dataclass
    class NotAllowed:
        text: str

    serializer = strict_serializer()
    kind, data = serializer.dumps_typed({"value": NotAllowed("secret")})
    loaded = serializer.loads_typed((kind, data))

    assert not isinstance(loaded["value"], NotAllowed)


# --- through the service and the API ---

from datetime import timedelta  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from test_agent import OPERATOR  # noqa: E402

from ragops.agents.graph import ClarificationRequested  # noqa: E402
from ragops.api.app import create_app  # noqa: E402
from ragops.auth.access import AccessContext  # noqa: E402
from ragops.db.clarifications import ClarificationNotFoundError, ClarificationRepository  # noqa: E402
from ragops.db.tables import DEFAULT_TENANT_ID  # noqa: E402
from ragops.generation.answer import ModelAnswer, ModelSentence  # noqa: E402

QUESTION_TEXT = "Senators serve six years. Representatives serve two years."
APPENDIX = f"Appendix. {CANARY}"  # page 2: retrieved, never part of a question
ANSWER = ModelAnswer(answer_found=True, sentences=[ModelSentence(text="Four.", source_ids=["S1"])])


# A service whose agent always runs, may pause, and whose model asks one question first.
@pytest.fixture
def paused_service(fake_service, sqlite_engine, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([QUESTION_TEXT, APPENDIX]), "terms.pdf")
    fake_service.generate_json = ScriptedLLM(
        subs=[
            SubQuestions(questions=[QUESTION_TEXT], clarifying_question="Which chamber?"),
            SubQuestions(questions=[QUESTION_TEXT]),
        ],
        answers=[ANSWER],
    )
    fake_service.settings = fake_service.settings.model_copy(
        update={
            "agent_mode": "always",
            "agent_clarification": True,
            "min_similarity_to_answer": 0.0,  # the fake embedder's scores are not meaningful
        }
    )
    fake_service.clarifications = ClarificationRepository(sqlite_engine)
    fake_service.checkpointer = sqlite_checkpointer(tmp_path / "checkpoints.sqlite3")
    return fake_service


def pending_rows(sqlite_engine):
    with sqlite_engine.connect() as connection:
        return connection.exec_driver_sql("select id, thread_id from pending_clarifications").all()


def test_chat_pauses_and_stores_nothing_until_the_answer(paused_service, sqlite_engine, tmp_path):
    with pytest.raises(ClarificationRequested) as pause:
        paused_service.chat(OPERATOR, "How long do they serve?")

    assert pause.value.question == "Which chamber?"
    assert [row[0] for row in pending_rows(sqlite_engine)] == [pause.value.clarification_id]
    assert paused_service.list_conversations(OPERATOR) == []
    assert not list(paused_service.traces.folder.glob("*.jsonl"))  # no answer, no trace
    assert CANARY.encode() not in stored_bytes(tmp_path)  # the checkpoint holds no document text


def test_the_reply_answers_stores_the_exchange_and_cleans_up(
    paused_service, sqlite_engine, tmp_path
):
    with pytest.raises(ClarificationRequested) as pause:
        paused_service.chat(OPERATOR, "How long do they serve?")

    conversation, answer, _ = paused_service.answer_clarification(
        OPERATOR, pause.value.clarification_id, "the Senate"
    )

    assert answer.answer_found
    assert any(CANARY in source.text for source in answer.sources)  # the back graph read it
    assert conversation.title == "How long do they serve?"  # what the user typed
    detail = paused_service.conversation_detail(OPERATOR, conversation.id)[1]
    assert [message.role for message in detail] == ["user", "assistant"]
    assert detail[0].content == "How long do they serve?"
    assert pending_rows(sqlite_engine) == []
    assert CANARY.encode() not in stored_bytes(tmp_path)
    with pytest.raises(ClarificationNotFoundError):  # a reply can be used once
        paused_service.answer_clarification(OPERATOR, pause.value.clarification_id, "again")


def test_somebody_elses_or_an_expired_pause_cannot_be_resumed(paused_service, monkeypatch):
    with pytest.raises(ClarificationRequested) as pause:
        paused_service.chat(OPERATOR, "How long do they serve?")
    stranger = AccessContext(DEFAULT_TENANT_ID, "another-user", "admin", frozenset())

    with pytest.raises(ClarificationNotFoundError):
        paused_service.answer_clarification(stranger, pause.value.clarification_id, "the Senate")

    import ragops.service as service_module

    later = service_module.utc_now() + timedelta(minutes=31)
    monkeypatch.setattr(service_module, "utc_now", lambda: later)
    with pytest.raises(ClarificationNotFoundError):
        paused_service.answer_clarification(OPERATOR, pause.value.clarification_id, "the Senate")


# A tenant that never chats again must not keep a paused question's text: the worker's sweep
# removes every tenant's expired pauses and their checkpoints.
def test_the_sweep_removes_expired_pauses_of_idle_tenants(
    paused_service, sqlite_engine, tmp_path, monkeypatch
):
    with pytest.raises(ClarificationRequested):
        paused_service.chat(OPERATOR, "How long do they serve?")
    assert paused_service.purge_all_expired_pauses() == 0  # not expired yet
    assert len(pending_rows(sqlite_engine)) == 1

    import ragops.service as service_module

    later = service_module.utc_now() + timedelta(minutes=31)
    monkeypatch.setattr(service_module, "utc_now", lambda: later)

    assert paused_service.purge_all_expired_pauses() == 1
    assert pending_rows(sqlite_engine) == []
    assert b"Which chamber?" not in stored_bytes(tmp_path)  # the question text is gone too


def test_an_idle_worker_sweeps(paused_service, sqlite_engine, monkeypatch):
    import threading

    from ragops.worker import run_worker

    swept = []
    monkeypatch.setattr(paused_service, "purge_all_expired_pauses", lambda: swept.append(1) or 0)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()

    run_worker(paused_service, "test-worker", stop, poll_seconds=0.05)

    assert len(swept) == 1  # once a minute, and the first idle poll counts


def test_the_agent_never_pauses_unless_the_setting_is_on(paused_service):
    paused_service.settings = paused_service.settings.model_copy(
        update={"agent_clarification": False}
    )

    _conversation, answer, _ = paused_service.chat(OPERATOR, "How long do they serve?")

    assert answer.answer_found, (answer.abstain_reason, answer.citation_problems)


def test_the_api_asks_then_answers(paused_service, auth_headers):
    headers = auth_headers("admin")
    with TestClient(create_app(paused_service), headers=headers) as client:
        first = client.post("/chat", json={"question": "How long do they serve?"})
        body = first.json()
        second = client.post(
            f"/chat/clarifications/{body['clarification_id']}", json={"reply": "the Senate"}
        )
        again = client.post(
            f"/chat/clarifications/{body['clarification_id']}", json={"reply": "the Senate"}
        )

    assert first.status_code == 200
    assert body["status"] == "needs_clarification" and body["question"] == "Which chamber?"
    assert second.status_code == 200
    assert second.json()["status"] == "answered" and second.json()["answer_found"]
    assert again.status_code == 404


# The same pause and resume with PostgreSQL's saver (CI runs it; the tables are made by
# setup(), which a deployment runs once as the owner).
@pytest.mark.postgres
def test_a_run_pauses_and_resumes_on_postgresql(make_postgres_engine):
    from ragops.agents.checkpoint import postgres_checkpointer

    engine = make_postgres_engine()
    url = engine.url.render_as_string(hide_password=False)
    saver = postgres_checkpointer(url)
    config = settings()

    def answer(question, context, generate_json):
        return answer_question(question, context, config, generate_json)

    llm = ScriptedLLM(subs=[ASK, AFTER_REPLY])
    graph = build_agent_graph(
        config, searches_with_canary(), llm, answer, checkpointer=saver, clarification=True
    )

    try:
        saver.setup()
        paused = graph.invoke({"question": "Compare the two plans"}, thread("pg-1"))
        state = graph.resume("the Senate and the House", thread("pg-1"))
        saver.delete_thread("pg-1")
        gone = saver.get_tuple(thread("pg-1")) is None
    finally:
        # The saver's tables are not Alembic's; leave the shared test database as found, or
        # the migration tests (which compare it with the models) see them.
        saver.conn.close()
        with engine.begin() as connection:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                connection.exec_driver_sql(f"DROP TABLE IF EXISTS {table}")
            connection.exec_driver_sql("DROP TABLE IF EXISTS checkpoint_migrations")
        engine.dispose()

    assert INTERRUPT_KEY in paused
    assert state["answer"].answer_found
    assert gone
