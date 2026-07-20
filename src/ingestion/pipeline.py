from __future__ import annotations

import logging
from dataclasses import dataclass

from src.database.connection import get_session, init_db
from src.database.repository import (
    add_paper,
    delete_paper,
    get_paper_by_arxiv_id,
)
from src.embeddings.embed_pipeline import process_paper_images, process_paper_text
from src.ingestion.chunker import chunk_text
from src.ingestion.parser_audit import write_parser_audit
from src.ingestion.pdf_parser import extract_figures, extract_text
from src.retrieval.vector_store import delete_by_paper_id


class DuplicatePaperError(ValueError):
    pass


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    paper_id: str
    title: str
    chunk_count: int
    image_count: int
    audit_path: str | None = None


def ingest_pdf_document(
    paper_data: dict,
    pdf_path: str,
    include_images: bool = True,
) -> IngestionResult:
    """Run the common SQLite + vector ingestion pipeline for any PDF source."""
    init_db()
    session = get_session()
    created_paper_id: str | None = None
    try:
        existing = get_paper_by_arxiv_id(session, paper_data["arxiv_id"])
        if existing:
            raise DuplicatePaperError(
                f"'{existing.title}' is already present in a paper library."
            )

        payload = dict(paper_data)
        payload["pdf_path"] = pdf_path
        paper = add_paper(session, payload)
        created_paper_id = paper.id

        pages = extract_text(pdf_path)
        if not pages:
            raise ValueError("No searchable text could be extracted from this PDF.")
        chunks = chunk_text(pages, paper_id=paper.id)
        process_paper_text(paper.id, chunks, store_vectors=True)

        images: list[dict] = []
        if include_images:
            images = extract_figures(pdf_path)
            for image in images:
                image["paper_id"] = paper.id
            process_paper_images(paper.id, images, store_vectors=True)

        audit_path: str | None = None
        try:
            audit_path = str(write_parser_audit(paper.id, pdf_path, pages, chunks))
        except Exception:
            logger.exception("Could not write parser audit files for paper %s", paper.id)

        return IngestionResult(
            paper_id=paper.id,
            title=paper.title,
            chunk_count=len(chunks),
            image_count=len(images),
            audit_path=audit_path,
        )
    except Exception:
        if created_paper_id:
            try:
                delete_by_paper_id(created_paper_id)
            finally:
                delete_paper(session, created_paper_id)
        raise
    finally:
        session.close()
