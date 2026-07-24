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
)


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
