"""Stored chats (M4.4): conversations, their messages and the sources each answer cites.

A conversation belongs to one user of one tenant; every read takes the caller's
AccessContext and finds nothing for anybody else, so one user can never open another's chat.
A question and its answer are written in one transaction, so a chat never holds a question
without its answer.
"""

import uuid
from datetime import datetime

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from ragops.auth.access import AccessContext
from ragops.db.tables import (
    AnswerFeedback,
    Conversation,
    Message,
    MessageCitation,
    iso_utc,
)
from ragops.models import Answer, Citation, ConversationRecord, MessageRecord

# A conversation's title is its first question, cut to this many characters.
MAX_TITLE_CHARS = 80
# What a stored answer becomes once a document it cites is purged (M5.4), and its
# citations' file name.
REMOVED_ANSWER = "This answer was removed with a deleted document it cited."
REMOVED_FILENAME = "[deleted]"


class ConversationNotFoundError(LookupError):
    """No conversation with this id belongs to this user."""


class AnswerNotFoundError(LookupError):
    """No answer with this trace id belongs to this user (also for somebody else's answer)."""


def _conversation_record(conversation: Conversation) -> ConversationRecord:
    return ConversationRecord(
        id=conversation.id,
        user_id=conversation.user_id,
        tenant_id=conversation.tenant_id,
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

    # Starts a conversation of this caller, titled with its first question.
    def create(
        self, access: AccessContext, first_question: str, now: datetime
    ) -> ConversationRecord:
        title = first_question[:MAX_TITLE_CHARS]
        conversation = Conversation(
            id=str(uuid.uuid4()),
            tenant_id=access.tenant_id,
            user_id=access.user_id,
            title=title,
            created_at=now,
            updated_at=now,
        )
        with Session(self.engine) as session, session.begin():
            session.add(conversation)
            session.flush()
            return _conversation_record(conversation)

    # One of this caller's conversations, or None (also for anybody else's conversation).
    def get(self, conversation_id: str, access: AccessContext) -> ConversationRecord | None:
        with Session(self.engine) as session:
            conversation = session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.user_id == access.user_id,
                    Conversation.tenant_id == access.tenant_id,
                )
            )
            return None if conversation is None else _conversation_record(conversation)

    # This caller's conversations, the most recently active first.
    def list_for_user(self, access: AccessContext) -> list[ConversationRecord]:
        with Session(self.engine) as session:
            conversations = session.scalars(
                select(Conversation)
                .where(
                    Conversation.user_id == access.user_id,
                    Conversation.tenant_id == access.tenant_id,
                )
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
                        asset_id=citation.asset_id,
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

    # Stores this caller's thumbs up (1) or down (-1) on the answer with this trace id, replacing
    # an earlier rating of the same answer. Only an answer in the caller's own conversation
    # counts; anything else raises AnswerNotFoundError, the same for "not yours" and "no such".
    def rate_answer(self, access: AccessContext, trace_id: str, rating: int, now: datetime) -> None:
        with Session(self.engine) as session, session.begin():
            message_id = session.scalar(
                select(Message.id)
                .join(Conversation, Conversation.id == Message.conversation_id)
                .where(
                    Message.trace_id == trace_id,
                    Message.role == "assistant",
                    Conversation.user_id == access.user_id,
                    Conversation.tenant_id == access.tenant_id,
                )
            )
            if message_id is None:
                raise AnswerNotFoundError("No answer with that trace id.")
            feedback = session.scalar(
                select(AnswerFeedback).where(AnswerFeedback.message_id == message_id)
            )
            if feedback is None:
                session.add(
                    AnswerFeedback(
                        id=str(uuid.uuid4()),
                        tenant_id=access.tenant_id,
                        message_id=message_id,
                        user_id=access.user_id,
                        rating=rating,
                        created_at=now,
                        updated_at=now,
                    )
                )
            else:
                feedback.rating = rating
                feedback.updated_at = now

    # Stores a question and its answer (with citations) in one transaction and marks the
    # conversation active. asked_at and answered_at keep the two in order.
    def add_exchange(
        self,
        conversation: ConversationRecord,
        question: str,
        answer: Answer,
        asked_at: datetime,
        answered_at: datetime,
    ) -> None:
        conversation_id = conversation.id
        tenant_id = conversation.tenant_id
        answer_id = str(uuid.uuid4())
        latency_ms = int((answered_at - asked_at).total_seconds() * 1000)
        with Session(self.engine) as session, session.begin():
            session.add(
                Message(
                    id=str(uuid.uuid4()),
                    conversation_id=conversation_id,
                    tenant_id=tenant_id,
                    role="user",
                    content=question,
                    created_at=asked_at,
                )
            )
            session.add(
                Message(
                    id=answer_id,
                    conversation_id=conversation_id,
                    tenant_id=tenant_id,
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
                        tenant_id=tenant_id,
                        source_label=citation.source_id,
                        chunk_id=citation.chunk_id,
                        document_id=citation.document_id,
                        filename=citation.filename,
                        title=citation.title,
                        page_number=citation.page_number,
                        asset_id=citation.asset_id,
                    )
                )
            session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=answered_at)
            )

    # Removes what a purged document left in stored answers (M5.4, secure deletion): every
    # answer citing it becomes REMOVED_ANSWER, and its citations lose their file name and
    # title. Questions stay: they are the user's own words. Safe to repeat. Returns how many
    # answers cite the document.
    def redact_citing(self, document_id: str) -> int:
        with Session(self.engine) as session, session.begin():
            message_ids = session.scalars(
                select(MessageCitation.message_id)
                .where(MessageCitation.document_id == document_id)
                .distinct()
            ).all()
            if not message_ids:
                return 0
            session.execute(
                update(Message).where(Message.id.in_(message_ids)).values(content=REMOVED_ANSWER)
            )
            session.execute(
                update(MessageCitation)
                .where(MessageCitation.message_id.in_(message_ids))
                .values(filename=REMOVED_FILENAME, title=None)
            )
            return len(message_ids)
