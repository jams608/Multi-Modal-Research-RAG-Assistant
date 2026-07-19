import json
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
from src.retrieval.vector_store import (
    add_figure_captions,
    add_images,
    add_texts,
    delete_by_paper_id,
)


def process_paper_text(
    paper_id: str,
    text_chunks: list[dict],
    store_vectors: bool = True,
) -> None:
    session = get_session()
    try:
        chunks = add_chunks_bulk(session, text_chunks)
        if store_vectors and chunks:
            _index_text_records(session, paper_id, chunks)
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
        if store_vectors and records:
            _index_image_records(session, paper_id, records)
    finally:
        session.close()


def reindex_paper_vectors(paper_id: str) -> tuple[int, int]:
    """Rebuild vector metadata for a paper already stored in SQLite."""
    session = get_session()
    try:
        paper = get_paper_by_id(session, paper_id)
        if paper is None:
            raise ValueError("Paper not found.")
        chunks = get_chunks_by_paper(session, paper_id)
        images = get_images_by_paper(session, paper_id)
        if not chunks:
            raise ValueError("This paper has no extracted text chunks to index.")

        delete_by_paper_id(paper_id)
        text_count = _index_text_records(session, paper_id, chunks)
        image_count = _index_image_records(session, paper_id, images)
        return text_count, image_count
    finally:
        session.close()


def _index_text_records(session, paper_id: str, chunks: list) -> int:
    paper = get_paper_by_id(session, paper_id)
    library_id = paper.library_id if paper and paper.library_id else "default-library"
    texts = [chunk.content for chunk in chunks]
    ids = [chunk.id for chunk in chunks]
    metadatas = [
        {
            "paper_id": chunk.paper_id,
            "library_id": library_id,
            "chunk_index": chunk.chunk_index,
            "section_title": chunk.section_title or "",
            "chunk_type": chunk.chunk_type,
        }
        for chunk in chunks
    ]
    embeddings = embed_texts(texts)
    add_texts(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=texts)
    for chunk in chunks:
        chunk.embedding_id = chunk.id
    session.commit()
    return len(chunks)


def _index_image_records(session, paper_id: str, records: list) -> int:
    captioned = [
        record
        for record in records
        if record.caption and record.image_type in ("figure", "table")
    ]
    if not captioned:
        return 0

    paper = get_paper_by_id(session, paper_id)
    library_id = paper.library_id if paper and paper.library_id else "default-library"
    captions = [record.caption for record in captioned]
    ids = [record.id for record in captioned]
    metadatas = [
        {
            "paper_id": record.paper_id,
            "library_id": library_id,
            "figure_number": record.figure_number or 0,
            "caption": record.caption or "",
            "page_number": record.page_number or 0,
            "image_type": record.image_type or "other",
            "image_path": record.image_path,
        }
        for record in captioned
    ]
    caption_embeddings = embed_texts(captions)
    add_figure_captions(
        ids=ids,
        embeddings=caption_embeddings,
        metadatas=metadatas,
        documents=captions,
    )

    from src.embeddings.image_embedder import embed_images

    image_paths = [record.image_path for record in captioned]
    image_embeddings = embed_images(image_paths)
    add_images(ids=ids, embeddings=image_embeddings, metadatas=metadatas)

    for record in captioned:
        record.embedding_id = record.id
    session.commit()
    _export_caption_index(paper_id, captioned)
    return len(captioned)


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
