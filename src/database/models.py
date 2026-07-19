import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, String, Integer, Float, DateTime, Text, ForeignKey, JSON
from sqlalchemy.orm import DeclarativeBase, relationship


DEFAULT_LIBRARY_ID = "default-library"
DEFAULT_LIBRARY_NAME = "Default Library"


class Base(DeclarativeBase):
    pass


class Library(Base):
    __tablename__ = "libraries"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(200), unique=True, nullable=False)
    created_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    papers = relationship("Paper", back_populates="library")
    conversations = relationship("Conversation", back_populates="library")


class Paper(Base):
    __tablename__ = "papers"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    library_id = Column(
        String(36),
        ForeignKey("libraries.id"),
        nullable=True,
        default=DEFAULT_LIBRARY_ID,
        index=True,
    )
    arxiv_id = Column(String(30), unique=True, nullable=False, index=True)
    title = Column(Text, nullable=False)
    authors = Column(JSON, nullable=False)
    abstract = Column(Text, nullable=True)
    published_date = Column(String(20), nullable=True)
    source_url = Column(String(500), nullable=True)
    pdf_url = Column(String(500), nullable=True)
    pdf_path = Column(String(500), nullable=True)
    semantic_scholar_id = Column(String(50), nullable=True)
    citation_count = Column(Integer, default=0)
    influential_citation_count = Column(Integer, default=0)
    tags = Column(JSON, default=list)
    added_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    last_accessed = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    library = relationship("Library", back_populates="papers")
    chunks = relationship("Chunk", back_populates="paper", cascade="all, delete-orphan")
    images = relationship("ImageRecord", back_populates="paper", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    paper_id = Column(String(36), ForeignKey("papers.id"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    chunk_type = Column(String(30), default="general")
    embedding_id = Column(String(100), nullable=True)
    token_count = Column(Integer, default=0)
    page_start = Column(Integer, nullable=True)
    page_end = Column(Integer, nullable=True)
    section_title = Column(String(300), nullable=True)
    created_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    paper = relationship("Paper", back_populates="chunks")
    images = relationship("ImageRecord", back_populates="chunk")


class ImageRecord(Base):
    __tablename__ = "images"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    paper_id = Column(String(36), ForeignKey("papers.id"), nullable=False, index=True)
    chunk_id = Column(String(36), ForeignKey("chunks.id"), nullable=True)
    image_path = Column(String(500), nullable=False)
    caption = Column(Text, nullable=True)
    figure_number = Column(Integer, nullable=True)
    image_type = Column(String(20), default="figure")
    embedding_id = Column(String(100), nullable=True)
    page_number = Column(Integer, nullable=True)
    bbox_x0 = Column(Float, nullable=True)
    bbox_y0 = Column(Float, nullable=True)
    bbox_x1 = Column(Float, nullable=True)
    bbox_y1 = Column(Float, nullable=True)
    created_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    paper = relationship("Paper", back_populates="images")
    chunk = relationship("Chunk", back_populates="images")


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    library_id = Column(
        String(36),
        ForeignKey("libraries.id"),
        nullable=True,
        default=DEFAULT_LIBRARY_ID,
        index=True,
    )
    title = Column(String(300), default="New Conversation")
    created_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    llm_provider = Column(String(20), nullable=False)
    llm_model = Column(String(50), nullable=False)

    library = relationship("Library", back_populates="conversations")
    messages = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.timestamp",
    )


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String(36), ForeignKey("conversations.id"), nullable=False, index=True)
    role = Column(String(15), nullable=False)
    content = Column(Text, nullable=False)
    cited_paper_ids = Column(JSON, default=list)
    cited_image_ids = Column(JSON, default=list)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    conversation = relationship("Conversation", back_populates="messages")
