import logging

from src.database.connection import get_session
from src.database.repository import (
    get_chunk_by_embedding_id,
    get_paper_by_id,
    get_paper_ids_by_library,
)
from src.embeddings.text_embedder import embed_query
from src.retrieval.reranker import rerank
from src.retrieval.vector_store import query_texts, query_figure_captions, query_images

logger = logging.getLogger(__name__)

# Weight for caption text similarity vs. CLIP visual similarity
_HYBRID_ALPHA = 0.5


def search(
    query: str,
    k_text: int = 5,
    k_images: int = 3,
    mode: str = "text_only",
    library_id: str | None = None,
    use_reranker: bool = True,
    reranker_candidate_k: int = 30,
) -> dict:
    where = _library_filter(library_id)
    if library_id and where is None:
        return {
            "text_results": [],
            "image_results": [],
            "reranker_applied": False,
            "reranker_error": "",
            "retrieved_candidates": 0,
        }

    text_results = []
    reranker_applied = False
    reranker_error = ""
    retrieved_candidates = 0

    if mode in ("text_only", "multimodal"):
        candidate_k = max(k_text, reranker_candidate_k) if use_reranker else k_text
        candidates = _search_text(query, k=candidate_k, where=where)
        retrieved_candidates = len(candidates)
        if use_reranker and len(candidates) > 1:
            try:
                text_results = rerank(query, candidates, top_k=k_text)
                reranker_applied = True
            except Exception:
                logger.exception("Reranker failed; falling back to vector ranking.")
                text_results = candidates[:k_text]
                reranker_error = (
                    "Reranker could not be loaded or executed. "
                    "Vector similarity ranking was used instead."
                )
        else:
            text_results = candidates[:k_text]

    image_results = []
    if mode in ("multimodal", "image"):
        image_results = _search_images(query, k=k_images, where=where)
    return {
        "text_results": text_results,
        "image_results": image_results,
        "reranker_applied": reranker_applied,
        "reranker_error": reranker_error,
        "retrieved_candidates": retrieved_candidates,
    }


def _library_filter(library_id: str | None) -> dict | None:
    if not library_id:
        return None
    session = get_session()
    try:
        paper_ids = get_paper_ids_by_library(session, library_id)
    finally:
        session.close()
    if not paper_ids:
        return None
    return {"library_id": library_id}


def _search_text(
    query: str,
    k: int = 5,
    where: dict | None = None,
) -> list[dict]:
    vec = embed_query(query)
    raw = query_texts(vec, k=k, where=where)

    results = []
    session = get_session()
    try:
        ids = raw.get("ids", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]
        documents = raw.get("documents", [[]])[0]

        for i, embedding_id in enumerate(ids):
            chunk = get_chunk_by_embedding_id(session, embedding_id)
            paper = get_paper_by_id(session, chunk.paper_id) if chunk else None
            results.append({
                "embedding_id": embedding_id,
                "content": documents[i] if i < len(documents) else "",
                "score": 1.0 - distances[i] if i < len(distances) else 0.0,
                "paper_id": metadatas[i].get("paper_id", "") if i < len(metadatas) else "",
                "paper_title": paper.title if paper else "",
                "section_title": metadatas[i].get("section_title", "") if i < len(metadatas) else "",
                "chunk_index": metadatas[i].get("chunk_index", 0) if i < len(metadatas) else 0,
                "page_number": chunk.page_start if chunk else None,
            })
    finally:
        session.close()
    return results


def _search_images(
    query: str,
    k: int = 3,
    where: dict | None = None,
) -> list[dict]:
    """Hybrid retrieval: BGE-M3 caption + CLIP visual, fused by weighted score."""
    # BGE-M3 caption search
    text_vec = embed_query(query)
    caption_raw = query_figure_captions(text_vec, k=10, where=where)

    # CLIP visual search
    from src.embeddings.image_embedder import embed_query as clip_embed_query
    clip_vec = clip_embed_query(query)
    image_raw = query_images(clip_vec, k=10, where=where)

    # Build score maps keyed by image_path
    caption_scores: dict[str, float] = {}
    caption_data: dict[str, dict] = {}
    _collect_scores(caption_raw, caption_scores, caption_data)

    image_scores: dict[str, float] = {}
    _collect_scores(image_raw, image_scores, {})

    # Fuse scores: only images present in caption index (real figures)
    fused: list[dict] = []
    for img_path, c_score in caption_scores.items():
        i_score = image_scores.get(img_path, 0.0)
        combined = _HYBRID_ALPHA * c_score + (1 - _HYBRID_ALPHA) * i_score
        data = caption_data[img_path]
        data["score"] = combined
        fused.append(data)

    fused.sort(key=lambda x: x["score"], reverse=True)

    # Resolve paper titles
    session = get_session()
    try:
        for item in fused:
            item["paper_title"] = _get_paper_title(session, item.get("paper_id", ""))
    finally:
        session.close()

    return fused[:k]


def _collect_scores(raw: dict, scores: dict[str, float], data: dict[str, dict]) -> None:
    ids = raw.get("ids", [[]])[0]
    distances = raw.get("distances", [[]])[0]
    metadatas = raw.get("metadatas", [[]])[0]
    documents = raw.get("documents", [[]])[0]

    for i, embedding_id in enumerate(ids):
        meta = metadatas[i] if i < len(metadatas) else {}
        img_path = meta.get("image_path", "")
        if not img_path:
            continue
        score = 1.0 - distances[i] if i < len(distances) else 0.0
        if img_path not in scores or score > scores[img_path]:
            scores[img_path] = score
        if img_path not in data:
            data[img_path] = {
                "embedding_id": embedding_id,
                "image_path": img_path,
                "caption": documents[i] if i < len(documents) else "",
                "paper_id": meta.get("paper_id", ""),
                "figure_number": meta.get("figure_number", 0),
                "page_number": meta.get("page_number", 0),
            }


def _get_paper_title(session, paper_id: str) -> str:
    if not paper_id:
        return ""
    paper = get_paper_by_id(session, paper_id)
    return paper.title if paper else ""
