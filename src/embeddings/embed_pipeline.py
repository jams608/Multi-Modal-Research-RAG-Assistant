import json
from dataclasses import dataclass
from pathlib import Path

from src.config.settings import settings
from src.database.connection import get_session
from src.database.repository import (
    add_chunks_bulk,
    add_images_bulk,
    get_chunks_by_paper,
    get_images_by_paper,
    get_paper_by_id,
)
from src.embeddings.text_embedder import embed_texts
from src.retrieval.bm25_store import BM25Store
from src.retrieval.vector_store import (
    sync_figure_captions_for_paper,
    sync_images_for_paper,
    sync_texts_for_paper,
)


@dataclass(frozen=True)
class ReindexResult:
    text_chunks: int
    indexed_images: int


@dataclass(frozen=True)
class _TextPayload:
    ids: list[str]
    texts: list[str]
    metadatas: list[dict]
    embeddings: list[list[float]]
    bm25_entries: list[dict]


@dataclass(frozen=True)
class _ImagePayload:
    records: list
    ids: list[str]
    captions: list[str]
    metadatas: list[dict]
    caption_embeddings: list[list[float]]
    image_embeddings: list[list[float]]


def process_paper_text(
    paper_id: str,
    text_chunks: list[dict],
    store_vectors: bool = True,
) -> None:
    session = get_session()
    try:
        chunks = add_chunks_bulk(session, text_chunks)
        if store_vectors and chunks:
            payload = _prepare_text_payload(chunks)
            _write_text_payload(session, paper_id, chunks, payload)
    finally:
        session.close()


def process_paper_images(
    paper_id: str,
    images: list[dict],
    store_vectors: bool = True,
) -> None:
    if not images:
        return
    session = get_session()
    try:
        records = add_images_bulk(session, images)

        if store_vectors:
            payload = _prepare_image_payload(records)
            _write_image_payload(session, paper_id, records, payload)
    finally:
        session.close()


def reindex_paper_vectors(paper_id: str) -> ReindexResult:
    """Synchronize all retrieval indexes from the paper records in SQLite."""
    session = get_session()
    try:
        paper = get_paper_by_id(session, paper_id)
        if paper is None:
            raise ValueError("Paper not found.")
        chunks = get_chunks_by_paper(session, paper_id)
        if not chunks:
            raise ValueError("This paper has no extracted text chunks to index.")
        images = get_images_by_paper(session, paper_id)

        # Finish expensive model inference before replacing any persisted index.
        text_payload = _prepare_text_payload(chunks)
        image_payload = _prepare_image_payload(images)

        _write_text_payload(session, paper_id, chunks, text_payload)
        _write_image_payload(session, paper_id, images, image_payload)
        return ReindexResult(
            text_chunks=len(text_payload.ids),
            indexed_images=len(image_payload.ids),
        )
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _prepare_text_payload(chunks: list) -> _TextPayload:
    texts = [chunk.content for chunk in chunks]
    return _TextPayload(
        ids=[chunk.id for chunk in chunks],
        texts=texts,
        metadatas=[
            {
                "paper_id": chunk.paper_id,
                "chunk_index": chunk.chunk_index,
                "section_title": chunk.section_title or "",
                "chunk_type": chunk.chunk_type,
            }
            for chunk in chunks
        ],
        embeddings=embed_texts(texts),
        bm25_entries=[
            {
                "chunk_id": chunk.id,
                "paper_id": chunk.paper_id,
                "content": chunk.content,
            }
            for chunk in chunks
        ],
    )


def _prepare_image_payload(records: list) -> _ImagePayload:
    captioned = [
        record
        for record in records
        if record.caption and record.image_type in ("figure", "table")
    ]
    if not captioned:
        return _ImagePayload([], [], [], [], [], [])

    captions = [record.caption for record in captioned]
    metadatas = [
        {
            "paper_id": record.paper_id,
            "figure_number": record.figure_number or 0,
            "caption": record.caption or "",
            "page_number": record.page_number or 0,
            "image_type": record.image_type or "other",
            "image_path": record.image_path,
        }
        for record in captioned
    ]
    from src.embeddings.image_embedder import embed_images

    return _ImagePayload(
        records=captioned,
        ids=[record.id for record in captioned],
        captions=captions,
        metadatas=metadatas,
        caption_embeddings=embed_texts(captions),
        image_embeddings=embed_images(
            [record.image_path for record in captioned]
        ),
    )


def _write_text_payload(
    session,
    paper_id: str,
    chunks: list,
    payload: _TextPayload,
) -> None:
    sync_texts_for_paper(
        paper_id,
        payload.ids,
        payload.embeddings,
        payload.metadatas,
        payload.texts,
    )
    BM25Store(settings.bm25_index_path).replace_paper(
        paper_id,
        payload.bm25_entries,
    )
    for chunk in chunks:
        chunk.embedding_id = chunk.id
    session.commit()


def _write_image_payload(
    session,
    paper_id: str,
    all_records: list,
    payload: _ImagePayload,
) -> None:
    sync_figure_captions_for_paper(
        paper_id,
        payload.ids,
        payload.caption_embeddings,
        payload.metadatas,
        payload.captions,
    )
    sync_images_for_paper(
        paper_id,
        payload.ids,
        payload.image_embeddings,
        payload.metadatas,
    )
    indexed_ids = set(payload.ids)
    for record in all_records:
        record.embedding_id = record.id if record.id in indexed_ids else None
    session.commit()
    _export_caption_index(paper_id, payload.records)


def _export_caption_index(paper_id: str, records: list) -> None:
    index_dir = Path(settings.pdf_storage_dir) / "caption_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / f"{paper_id}.json"
    entries = [
        {
            "caption": r.caption,
            "image_path": r.image_path,
            "figure_number": r.figure_number,
            "image_type": r.image_type,
            "page_number": r.page_number,
        }
        for r in records
    ]
    index_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
