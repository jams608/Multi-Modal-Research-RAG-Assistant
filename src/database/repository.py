from sqlalchemy.orm import Session
from sqlalchemy import desc, update

from src.database.models import Paper, Chunk, ImageRecord, Conversation, Message


def add_paper(session: Session, paper_data: dict) -> Paper:
    existing = session.query(Paper).filter_by(arxiv_id=paper_data["arxiv_id"]).first()
    if existing:
        return existing
    paper = Paper(**paper_data)
    session.add(paper)
    session.commit()
    session.refresh(paper)
    return paper


def get_paper_by_arxiv_id(session: Session, arxiv_id: str) -> Paper | None:
    return session.query(Paper).filter_by(arxiv_id=arxiv_id).first()


def get_paper_by_id(session: Session, paper_id: str) -> Paper | None:
    return session.query(Paper).filter_by(id=paper_id).first()


def list_papers(
    session: Session,
    offset: int = 0,
    limit: int = 50,
    tag_filter: str | None = None,
    search: str | None = None,
) -> list[Paper]:
    q = session.query(Paper)
    if search:
        q = q.filter(
            (Paper.title.ilike(f"%{search}%"))
            | (Paper.abstract.ilike(f"%{search}%"))
        )
    q = q.order_by(desc(Paper.added_date))
    return q.offset(offset).limit(limit).all()


def delete_paper(session: Session, paper_id: str) -> None:
    paper = session.query(Paper).filter_by(id=paper_id).first()
    if paper:
        session.delete(paper)
        session.commit()


def add_chunk(session: Session, chunk_data: dict) -> Chunk:
    chunk = Chunk(**chunk_data)
    session.add(chunk)
    session.commit()
    session.refresh(chunk)
    return chunk


def add_chunks_bulk(session: Session, chunks_data: list[dict]) -> list[Chunk]:
    chunks = [Chunk(**d) for d in chunks_data]
    session.add_all(chunks)
    session.commit()
    return chunks


def get_chunks_by_paper(session: Session, paper_id: str) -> list[Chunk]:
    return (
        session.query(Chunk)
        .filter_by(paper_id=paper_id)
        .order_by(Chunk.chunk_index)
        .all()
    )


def add_image(session: Session, image_data: dict) -> ImageRecord:
    img = ImageRecord(**image_data)
    session.add(img)
    session.commit()
    session.refresh(img)
    return img


def add_images_bulk(session: Session, images_data: list[dict]) -> list[ImageRecord]:
    images = [ImageRecord(**d) for d in images_data]
    session.add_all(images)
    session.commit()
    return images


def get_images_by_paper(session: Session, paper_id: str) -> list[ImageRecord]:
    return session.query(ImageRecord).filter_by(paper_id=paper_id).all()


def create_conversation(
    session: Session, title: str, llm_provider: str, llm_model: str
) -> Conversation:
    conv = Conversation(title=title, llm_provider=llm_provider, llm_model=llm_model)
    session.add(conv)
    session.commit()
    session.refresh(conv)
    return conv


def get_conversation(session: Session, conv_id: str) -> Conversation | None:
    return session.query(Conversation).filter_by(id=conv_id).first()


def list_conversations(session: Session) -> list[Conversation]:
    return (
        session.query(Conversation)
        .order_by(desc(Conversation.created_date))
        .all()
    )


def delete_conversation(session: Session, conv_id: str) -> None:
    conv = session.query(Conversation).filter_by(id=conv_id).first()
    if conv:
        session.delete(conv)
        session.commit()


def add_message(session: Session, msg_data: dict) -> Message:
    msg = Message(**msg_data)
    session.add(msg)
    session.commit()
    session.refresh(msg)
    return msg


def get_conversation_messages(session: Session, conv_id: str) -> list[Message]:
    return (
        session.query(Message)
        .filter_by(conversation_id=conv_id)
        .order_by(Message.timestamp)
        .all()
    )


def get_recent_conversation_messages(
    session: Session, conv_id: str, limit: int = 8
) -> list[Message]:
    rows = (
        session.query(Message)
        .filter_by(conversation_id=conv_id)
        .order_by(desc(Message.id))
        .limit(limit)
        .all()
    )
    return list(reversed(rows))


def update_conversation_memory(
    session: Session, conv_id: str, summary: str, through_message_id: int
) -> None:
    conversation = get_conversation(session, conv_id)
    if conversation is not None:
        conversation.memory_summary = summary
        conversation.memory_summary_through_message_id = through_message_id
        session.commit()


def update_conversation_memory_if_current(
    session: Session,
    conv_id: str,
    summary: str,
    through_message_id: int,
    expected_through_message_id: int | None,
) -> bool:
    """Persist memory only when its cursor has not changed since it was read."""
    expected_cursor = (
        Conversation.memory_summary_through_message_id.is_(None)
        if expected_through_message_id is None
        else Conversation.memory_summary_through_message_id == expected_through_message_id
    )
    cursor_can_advance = (
        Conversation.memory_summary_through_message_id.is_(None)
        | (Conversation.memory_summary_through_message_id < through_message_id)
    )
    result = session.execute(
        update(Conversation)
        .where(Conversation.id == conv_id, expected_cursor, cursor_can_advance)
        .values(
            memory_summary=summary,
            memory_summary_through_message_id=through_message_id,
        )
    )
    if result.rowcount != 1:
        session.rollback()
        return False
    session.commit()
    return True


def get_chunk_by_embedding_id(session: Session, embedding_id: str) -> Chunk | None:
    return session.query(Chunk).filter_by(embedding_id=embedding_id).first()


def get_image_by_embedding_id(session: Session, embedding_id: str) -> ImageRecord | None:
    return session.query(ImageRecord).filter_by(embedding_id=embedding_id).first()
