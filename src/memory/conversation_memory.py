"""Build and maintain durable rolling conversation summaries."""

from sqlalchemy.orm import Session

from src.database.models import Message
from src.database.repository import (
    get_conversation,
    get_recent_conversation_messages,
    update_conversation_memory_if_current,
)
from src.generation.llm_factory import create_llm


RECENT_MESSAGE_LIMIT = 8
SUMMARY_TURN_BATCH = 2
SUMMARY_MESSAGE_BATCH = SUMMARY_TURN_BATCH * 2


def build_conversation_context(summary: str | None, messages: list[Message]) -> str:
    """Format the durable summary and recent messages for an answer prompt."""
    parts = []
    if summary:
        parts.append(f"Earlier conversation summary:\n{summary}")
    if messages:
        formatted_messages = "\n".join(
            f"{message.role.title()}: {message.content}" for message in messages
        )
        parts.append(f"Recent conversation:\n{formatted_messages}")
    return "\n\n".join(parts)


def prepare_conversation_context(session: Session, conv_id: str) -> str:
    """Load the persisted summary and recent messages for one conversation."""
    conversation = get_conversation(session, conv_id)
    if conversation is None:
        return ""
    return build_conversation_context(
        conversation.memory_summary,
        get_recent_conversation_messages(session, conv_id),
    )


def eligible_messages_for_summary(
    messages: list[Message], summary_through_message_id: int | None
) -> list[Message]:
    """Return unsummarized complete turns that have left the recent window."""
    ordered_messages = sorted(messages, key=lambda message: message.id)
    messages_outside_window = ordered_messages[:-RECENT_MESSAGE_LIMIT]
    eligible_messages = [
        message
        for message in messages_outside_window
        if summary_through_message_id is None
        or message.id > summary_through_message_id
    ]

    complete_messages = []
    index = 0
    while index < len(eligible_messages) - 1:
        user_message, assistant_message = eligible_messages[index : index + 2]
        if user_message.role == "user" and assistant_message.role == "assistant":
            complete_messages.extend((user_message, assistant_message))
            index += 2
        else:
            index += 1

    if len(complete_messages) < SUMMARY_MESSAGE_BATCH:
        return []
    return complete_messages


def _summary_prompt(previous_summary: str | None, messages: list[Message]) -> str:
    prior_context = previous_summary or "(No earlier summary.)"
    expired_turns = "\n".join(
        f"{message.role.title()}: {message.content}" for message in messages
    )
    return f"""Update a concise conversation summary for an ongoing research assistant chat.

Preserve decisions, topics, unresolved questions, constraints, and user preferences that matter for future discussion. Do not invent facts. Omit citations, greetings, and routine acknowledgements.

Previous summary:
{prior_context}

Newly expired conversation turns:
{expired_turns}

Return only the updated summary."""


def update_memory_if_eligible(
    session: Session,
    conv_id: str,
    provider: str,
    model: str,
    api_key: str | None = None,
) -> bool:
    """Summarize expired turns, preserving existing state on any failure."""
    conversation = get_conversation(session, conv_id)
    if conversation is None:
        return False

    messages = (
        session.query(Message)
        .filter_by(conversation_id=conv_id)
        .order_by(Message.id)
        .all()
    )
    eligible_messages = eligible_messages_for_summary(
        messages, conversation.memory_summary_through_message_id
    )
    if not eligible_messages:
        return False

    try:
        llm = create_llm(
            provider=provider,
            model=model,
            temperature=0.0,
            api_key=api_key,
        )
        response = llm.invoke(_summary_prompt(conversation.memory_summary, eligible_messages))
        summary = getattr(response, "content", response)
        if not isinstance(summary, str) or not summary.strip():
            return False
        if not update_conversation_memory_if_current(
            session,
            conv_id,
            summary.strip(),
            eligible_messages[-1].id,
            conversation.memory_summary_through_message_id,
        ):
            return False
    except Exception:
        session.rollback()
        return False

    return True
