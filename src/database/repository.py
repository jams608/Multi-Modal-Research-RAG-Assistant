from sqlalchemy.orm import Session
from sqlalchemy import desc

from src.database.models import (
    DEFAULT_LIBRARY_ID,
    Chunk,
    Conversation,
    ImageRecord,
    Library,
    Message,
    Paper,
)


def create_library(session: Session, name: str) -> Library:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Library name cannot be empty.")
    existing = session.query(Library).filter(Library.name.ilike(clean_name)).first()
    if existing:
        return existing
    library = Library(name=clean_name)
    session.add(library)
    session.commit()
    session.refresh(library)
    return library


def list_libraries(session: Session) -> list[Library]:
    return session.query(Library).order_by(Library.created_date, Library.name).all()


def get_library(session: Session, library_id: str) -> Library | None:
    return session.query(Library).filter_by(id=library_id).first()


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
    library_id: str | None = None,
) -> list[Paper]:
    q = session.query(Paper)
    if library_id:
        q = q.filter(Paper.library_id == library_id)
    if search:
        q = q.filter(
            (Paper.title.ilike(f"%{search}%"))
            | (Paper.abstract.ilike(f"%{search}%"))
        )
    q = q.order_by(desc(Paper.added_date))
    return q.offset(offset).limit(limit).all()


def get_paper_ids_by_library(session: Session, library_id: str) -> list[str]:
    return [
        paper_id
        for (paper_id,) in session.query(Paper.id)
        .filter(Paper.library_id == library_id)
        .all()
    ]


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
    session: Session,
    title: str,
    llm_provider: str,
    llm_model: str,
    library_id: str = DEFAULT_LIBRARY_ID,
) -> Conversation:
    conv = Conversation(
        title=title,
        llm_provider=llm_provider,
        llm_model=llm_model,
        library_id=library_id,
    )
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


def update_conversation_library(
    session: Session, conv_id: str, library_id: str
) -> Conversation | None:
    conv = get_conversation(session, conv_id)
    if conv:
        conv.library_id = library_id
        session.commit()
        session.refresh(conv)
    return conv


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


def get_chunk_by_embedding_id(session: Session, embedding_id: str) -> Chunk | None:
    return session.query(Chunk).filter_by(embedding_id=embedding_id).first()


def get_image_by_embedding_id(session: Session, embedding_id: str) -> ImageRecord | None:
    return session.query(ImageRecord).filter_by(embedding_id=embedding_id).first()
