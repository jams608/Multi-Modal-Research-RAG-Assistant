import json
from pathlib import Path

from src.config.settings import settings
from src.database.connection import get_session
from src.database.repository import add_chunks_bulk, add_images_bulk
from src.embeddings.text_embedder import embed_texts
from src.retrieval.bm25_store import BM25Store
from src.retrieval.vector_store import add_texts, add_figure_captions, add_images


def process_paper_text(
    paper_id: str,
    text_chunks: list[dict],
    store_vectors: bool = True,
) -> None:
    session = get_session()
    try:
        chunks = add_chunks_bulk(session, text_chunks)
        if store_vectors and chunks:
            texts = [c.content for c in chunks]
            ids = [c.id for c in chunks]
            metadatas = [
                {"paper_id": c.paper_id, "chunk_index": c.chunk_index,
                 "section_title": c.section_title or "", "chunk_type": c.chunk_type}
                for c in chunks
            ]
            embeddings = embed_texts(texts)
            add_texts(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=texts)
            for c in chunks:
                c.embedding_id = c.id
            session.commit()
            BM25Store(settings.bm25_index_path).upsert(
                [
                    {
                        "chunk_id": chunk.id,
                        "paper_id": chunk.paper_id,
                        "content": chunk.content,
                    }
                    for chunk in chunks
                ]
            )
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

        # Filter to images with captions (real figures/tables, not portraits/logos)
        captioned = [
            r for r in records
            if r.caption and r.image_type in ("figure", "table")
        ]

        if store_vectors and captioned:
            captions = [r.caption for r in captioned]
            ids = [r.id for r in captioned]
            metadatas = [
                {"paper_id": r.paper_id, "figure_number": r.figure_number or 0,
                 "caption": r.caption or "", "page_number": r.page_number or 0,
                 "image_type": r.image_type or "other", "image_path": r.image_path}
                for r in captioned
            ]
            caption_embeddings = embed_texts(captions)
            add_figure_captions(
                ids=ids, embeddings=caption_embeddings,
                metadatas=metadatas, documents=captions,
            )

            # Also embed images with CLIP for visual similarity
            from src.embeddings.image_embedder import embed_images
            image_paths = [r.image_path for r in captioned]
            img_embeddings = embed_images(image_paths)
            add_images(ids=ids, embeddings=img_embeddings, metadatas=metadatas)

            for r in captioned:
                r.embedding_id = r.id
            session.commit()

            _export_caption_index(paper_id, captioned)
    finally:
        session.close()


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
