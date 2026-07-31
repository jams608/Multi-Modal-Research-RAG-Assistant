from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config.settings import settings
from src.retrieval.bm25_store import BM25Store

_client = None


def _get_client() -> chromadb.Client:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_text_collection() -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name="text_chunks",
        metadata={"hnsw:space": "cosine"},
    )


def get_image_collection() -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name="image_chunks",
        metadata={"hnsw:space": "cosine"},
    )


def get_figure_caption_collection() -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name="figure_captions",
        metadata={"hnsw:space": "cosine"},
    )


def add_texts(
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    documents: list[str],
) -> None:
    collection = get_text_collection()
    collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)


def query_texts(
    query_embedding: list[float],
    k: int = 5,
    where: dict | None = None,
) -> dict:
    collection = get_text_collection()
    return collection.query(query_embeddings=[query_embedding], n_results=k, where=where)


def add_images(
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
) -> None:
    collection = get_image_collection()
    collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)


def query_images(
    query_embedding: list[float],
    k: int = 3,
    where: dict | None = None,
) -> dict:
    collection = get_image_collection()
    return collection.query(query_embeddings=[query_embedding], n_results=k, where=where)


def add_figure_captions(
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    documents: list[str],
) -> None:
    collection = get_figure_caption_collection()
    collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)


def query_figure_captions(
    query_embedding: list[float],
    k: int = 3,
    where: dict | None = None,
) -> dict:
    collection = get_figure_caption_collection()
    return collection.query(query_embeddings=[query_embedding], n_results=k, where=where)


def delete_by_paper_id(paper_id: str) -> None:
    tc = get_text_collection()
    ic = get_image_collection()
    fc = get_figure_caption_collection()
    tc.delete(where={"paper_id": paper_id})
    ic.delete(where={"paper_id": paper_id})
    fc.delete(where={"paper_id": paper_id})
    BM25Store(settings.bm25_index_path).delete_paper(paper_id)


def sync_texts_for_paper(
    paper_id: str,
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    documents: list[str],
) -> None:
    collection = get_text_collection()
    if ids:
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
    _delete_stale_paper_ids(collection, paper_id, set(ids))


def sync_images_for_paper(
    paper_id: str,
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
) -> None:
    collection = get_image_collection()
    if ids:
        collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas)
    _delete_stale_paper_ids(collection, paper_id, set(ids))


def sync_figure_captions_for_paper(
    paper_id: str,
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    documents: list[str],
) -> None:
    collection = get_figure_caption_collection()
    if ids:
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
    _delete_stale_paper_ids(collection, paper_id, set(ids))


def _delete_stale_paper_ids(
    collection: chromadb.Collection,
    paper_id: str,
    current_ids: set[str],
) -> None:
    existing = collection.get(where={"paper_id": paper_id})
    stale_ids = sorted(set(existing.get("ids", [])) - current_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)
