import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from src.database import connection
from src.database.models import Base
from src.database.repository import (
    add_message,
    create_conversation,
    get_conversation,
    get_recent_conversation_messages,
    update_conversation_memory,
    update_conversation_memory_if_current,
)
from src.memory import conversation_memory as memory


@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def conversation(session):
    return create_conversation(session, "Memory test", "openai", "gpt-4o")


def test_recent_messages_returns_eight_chronologically(session, conversation):
    for index in range(10):
        add_message(
            session,
            {
                "conversation_id": conversation.id,
                "role": "user",
                "content": str(index),
            },
        )

    messages = get_recent_conversation_messages(session, conversation.id)

    assert [message.content for message in messages] == [str(index) for index in range(2, 10)]


def test_summary_state_is_persisted(session, conversation):
    update_conversation_memory(session, conversation.id, "Earlier topic", 12)

    saved = get_conversation(session, conversation.id)

    assert (saved.memory_summary, saved.memory_summary_through_message_id) == (
        "Earlier topic",
        12,
    )


def test_init_db_migrates_memory_fields_for_existing_conversations(monkeypatch):
    old_schema_engine = create_engine("sqlite:///:memory:")
    with old_schema_engine.begin() as db_connection:
        db_connection.execute(
            text(
                """
                CREATE TABLE conversations (
                    id VARCHAR(36) PRIMARY KEY,
                    title VARCHAR(300),
                    created_date DATETIME,
                    llm_provider VARCHAR(20) NOT NULL,
                    llm_model VARCHAR(50) NOT NULL
                )
                """
            )
        )
        db_connection.execute(
            text(
                """
                INSERT INTO conversations (id, title, created_date, llm_provider, llm_model)
                VALUES (:id, :title, :created_date, :provider, :model)
                """
            ),
            {
                "id": "legacy-conversation",
                "title": "Existing conversation",
                "created_date": "2026-07-24 00:00:00",
                "provider": "ollama",
                "model": "qwen3",
            },
        )

    monkeypatch.setattr(connection, "engine", old_schema_engine)
    connection.init_db()
    connection.init_db()

    session = sessionmaker(bind=old_schema_engine)()
    try:
        legacy_conversation = get_conversation(session, "legacy-conversation")
        assert (
            legacy_conversation.id,
            legacy_conversation.title,
            legacy_conversation.llm_provider,
            legacy_conversation.llm_model,
            legacy_conversation.memory_summary,
            legacy_conversation.memory_summary_through_message_id,
        ) == (
            "legacy-conversation",
            "Existing conversation",
            "ollama",
            "qwen3",
            None,
            None,
        )

        conversation = create_conversation(session, "Migrated", "openai", "gpt-4o")
        update_conversation_memory(session, conversation.id, "Earlier topic", 12)
        saved = get_conversation(session, conversation.id)
        assert (saved.memory_summary, saved.memory_summary_through_message_id) == (
            "Earlier topic",
            12,
        )
    finally:
        session.close()


def add_complete_turns(session, conversation_id, count):
    messages = []
    for index in range(count):
        messages.extend(
            [
                add_message(
                    session,
                    {
                        "conversation_id": conversation_id,
                        "role": "user",
                        "content": f"Question {index + 1}",
                    },
                ),
                add_message(
                    session,
                    {
                        "conversation_id": conversation_id,
                        "role": "assistant",
                        "content": f"Answer {index + 1}",
                    },
                ),
            ]
        )
    return messages


def test_context_includes_summary_and_role_labeled_messages(session, conversation):
    messages = add_complete_turns(session, conversation.id, 1)

    context = memory.build_conversation_context("Discussed retrieval", messages)

    assert "Earlier conversation summary:\nDiscussed retrieval" in context
    assert "User: Question 1" in context
    assert "Assistant: Answer 1" in context


def test_prepare_context_reads_saved_summary_and_recent_messages(session, conversation):
    update_conversation_memory(session, conversation.id, "Earlier discussion", 2)
    add_complete_turns(session, conversation.id, 5)

    context = memory.prepare_conversation_context(session, conversation.id)

    assert "Earlier conversation summary:\nEarlier discussion" in context
    assert "User: Question 1" not in context
    assert "User: Question 2" in context
    assert "Assistant: Answer 5" in context


def test_summary_requires_two_complete_turns_outside_window(session, conversation):
    five_turns = add_complete_turns(session, conversation.id, 5)

    assert memory.eligible_messages_for_summary(five_turns, None) == []

    sixth_turn = add_complete_turns(session, conversation.id, 1)
    assert memory.eligible_messages_for_summary(five_turns + sixth_turn, None) == (
        five_turns[:4]
    )


def test_summary_eligibility_excludes_cursor_covered_messages(session, conversation):
    messages = add_complete_turns(session, conversation.id, 8)

    eligible = memory.eligible_messages_for_summary(messages, messages[3].id)

    assert eligible == messages[4:8]


def test_summary_resyncs_after_orphan_to_later_complete_turns(session, conversation):
    orphan = add_message(
        session,
        {
            "conversation_id": conversation.id,
            "role": "user",
            "content": "Orphaned question",
        },
    )
    valid_turns = add_complete_turns(session, conversation.id, 2)
    add_complete_turns(session, conversation.id, 4)
    all_messages = (
        session.query(memory.Message)
        .filter_by(conversation_id=conversation.id)
        .order_by(memory.Message.id)
        .all()
    )

    eligible = memory.eligible_messages_for_summary(all_messages, None)

    assert eligible == valid_turns
    assert orphan not in eligible


def test_compare_and_set_memory_update_does_not_overwrite_newer_state(
    session, conversation
):
    assert update_conversation_memory_if_current(
        session,
        conversation.id,
        "Newer summary",
        4,
        expected_through_message_id=None,
    )

    assert not update_conversation_memory_if_current(
        session,
        conversation.id,
        "Stale summary",
        2,
        expected_through_message_id=None,
    )

    saved = get_conversation(session, conversation.id)
    assert (saved.memory_summary, saved.memory_summary_through_message_id) == (
        "Newer summary",
        4,
    )


def test_compare_and_set_memory_update_rejects_regressing_cursor(
    session, conversation
):
    update_conversation_memory(session, conversation.id, "Current summary", 4)

    assert not update_conversation_memory_if_current(
        session,
        conversation.id,
        "Regressing summary",
        2,
        expected_through_message_id=4,
    )

    saved = get_conversation(session, conversation.id)
    assert (saved.memory_summary, saved.memory_summary_through_message_id) == (
        "Current summary",
        4,
    )


class FailingLLM:
    def invoke(self, prompt):
        raise RuntimeError("summary service unavailable")


def test_summary_failure_keeps_cursor(monkeypatch, session, conversation):
    add_complete_turns(session, conversation.id, 6)
    monkeypatch.setattr(memory, "create_llm", lambda **_: FailingLLM())

    assert memory.update_memory_if_eligible(session, conversation.id, "openai", "gpt-4o") is False

    saved = get_conversation(session, conversation.id)
    assert saved.memory_summary is None
    assert saved.memory_summary_through_message_id is None
