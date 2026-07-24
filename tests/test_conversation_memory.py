import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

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
