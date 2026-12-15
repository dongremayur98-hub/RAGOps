"""Stored chats (M4.4): conversations, their messages and the sources each answer cites.

A conversation belongs to one user; every read takes the user id and finds nothing for
anybody else, so one user can never open another's chat. Until Phase 5 adds accounts there
is one user, LOCAL_USER_ID. A question and its answer are written in one transaction, so a
chat never holds a question without its answer.
"""

import uuid
from datetime import datetime

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from ragops.db.tables import (
    DEFAULT_TENANT_ID,
    Conversation,
    Message,
    MessageCitation,
    iso_utc,
)
from ragops.models import Answer, Citation, ConversationRecord, MessageRecord

# The one user before Phase 5 adds accounts.
LOCAL_USER_ID = "00000000-0000-4000-8000-000000000002"
# A conversation's title is its first question, cut to this many characters.
MAX_TITLE_CHARS = 80


class ConversationNotFoundError(LookupError):
    """No conversation with this id belongs to this user."""


def _conversation_record(conversation: Conversation) -> ConversationRecord:
    return ConversationRecord(
        id=conversation.id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=iso_utc(conversation.created_at),
        updated_at=iso_utc(conversation.updated_at),
    )


# The answer as stored text: each sentence followed by the sources it cites, one per line.
# An abstention is stored empty, with its reason.
def answer_text(answer: Answer) -> str:
    lines = []
    for sentence in answer.sentences:
        lines.append(f"{sentence.text} [{', '.join(sentence.source_ids)}]")
    return "\n".join(lines)


# The number in a source label: "S12" -> 12.
def _source_number(citation: Citation) -> int:
    digits = citation.source_id.lstrip("S")
    return int(digits) if digits.isdigit() else 0


class ConversationRepository:
    """Creates and reads conversations and their messages."""

    def __init__(self, engine: Engine):
        self.engine = engine

    # Starts a conversation titled with its first question.
    def create(self, user_id: str, first_question: str, now: datetime) -> ConversationRecord:
        title = first_question[:MAX_TITLE_CHARS]
        conversation = Conversation(
            id=str(uuid.uuid4()),
            tenant_id=DEFAULT_TENANT_ID,
            user_id=user_id,
            title=title,
            created_at=now,
            updated_at=now,
        )
        with Session(self.engine) as session, session.begin():
            session.add(conversation)
            session.flush()
            return _conversation_record(conversation)

    # One of this user's conversations, or None (also for another user's conversation).
    def get(self, conversation_id: str, user_id: str) -> ConversationRecord | None:
        with Session(self.engine) as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == user_id,
                    Conversation.tenant_id == DEFAULT_TENANT_ID,
                )
            )
            return None if conversation is None else _conversation_record(conversation)

    # This user's conversations, the most recently active first.
    def list_for_user(self, user_id: str) -> list[ConversationRecord]:
        with Session(self.engine) as session:
            conversations = session.scalars(
                select(Conversation)
                .where(Conversation.user_id == user_id, Conversation.tenant_id == DEFAULT_TENANT_ID)
                .order_by(Conversation.updated_at.desc(), Conversation.id)
            ).all()
            return [_conversation_record(conversation) for conversation in conversations]

    # The questions asked so far in a conversation, oldest first: a follow-up's history.
    def earlier_questions(self, conversation_id: str) -> list[str]:
        with Session(self.engine) as session:
            return list(
                session.scalars(
                    select(Message.content)
                    .where(Message.conversation_id == conversation_id, Message.role == "user")
                    .order_by(Message.created_at)
                ).all()
            )

    # A conversation's messages, oldest first, each answer with its citations. The caller
    # checks first that the conversation belongs to the user (get).
    def messages(self, conversation_id: str) -> list[MessageRecord]:
        with Session(self.engine) as session:
            messages = session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at, Message.id)
            ).all()
            citations_by_message = {}
            for citation in session.scalars(
                select(MessageCitation)
                .join(Message, Message.id == MessageCitation.message_id)
                .where(Message.conversation_id == conversation_id)
            ).all():
                citations_by_message.setdefault(citation.message_id, []).append(
                    Citation(
                        source_id=citation.source_label,
                        chunk_id=citation.chunk_id,
                        document_id=citation.document_id,
                        filename=citation.filename,
                        title=citation.title or "",
                        page_number=citation.page_number,
                    )
                )
            for citations in citations_by_message.values():
                citations.sort(key=_source_number)  # S2 before S10
            records = []
            for message in messages:
                records.append(
                    MessageRecord(
                        id=message.id,
                        role=message.role,
                        content=message.content,
                        answer_found=message.answer_found,
                        abstain_reason=message.abstain_reason,
                        trace_id=message.trace_id,
                        citations=citations_by_message.get(message.id, []),
                        created_at=iso_utc(message.created_at),
                    )
                )
            return records

    # Stores a question and its answer (with citations) in one transaction and marks the
    # conversation active. asked_at and answered_at keep the two in order.
    def add_exchange(
        self,
        conversation_id: str,
        question: str,
        answer: Answer,
        asked_at: datetime,
        answered_at: datetime,
    ) -> None:
        answer_id = str(uuid.uuid4())
        latency_ms = int((answered_at - asked_at).total_seconds() * 1000)
        with Session(self.engine) as session, session.begin():
            session.add(
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=conversation_id,
                    tenant_id=DEFAULT_TENANT_ID,
                    role="user",
                    content=question,
                    created_at=asked_at,
                )
            )
            session.add(
                Message(
                    id=answer_id,
                    conversation_id=conversation_id,
                    tenant_id=DEFAULT_TENANT_ID,
                    role="assistant",
                    content=answer_text(answer),
                    answer_found=answer.answer_found,
                    abstain_reason=answer.abstain_reason,
                    trace_id=answer.trace_id or None,
                    input_tokens=answer.input_tokens,
                    output_tokens=answer.output_tokens,
                    cost_usd=answer.cost_usd,
                    latency_ms=latency_ms,
                    created_at=answered_at,
                )
            )
            session.flush()  # the answer row must exist before its citations point at it
            for citation in answer.citations:
                session.add(
                    MessageCitation(
                        id=str(uuid.uuid4()),
                        message_id=answer_id,
                        tenant_id=DEFAULT_TENANT_ID,
                        source_label=citation.source_id,
                        chunk_id=citation.chunk_id,
                        document_id=citation.document_id,
                        filename=citation.filename,
                        title=citation.title,
                        page_number=citation.page_number,
                    )
                )
            session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=answered_at)
            )
