from src.database.connection import get_session
from src.database.repository import get_chunk_by_embedding_id, get_paper_by_id
from src.embeddings.text_embedder import embed_query
from src.config.settings import settings
from src.retrieval.bm25_store import BM25Store
from src.retrieval.vector_store import query_texts, query_figure_captions, query_images

# Weight for caption text similarity vs. CLIP visual similarity
_HYBRID_ALPHA = 0.5


def search(
    query: str, k_text: int = 10, k_images: int = 3, mode: str = "text_only"
) -> dict:
    text_results = _search_text(query, k=k_text)
    image_results = []
    if mode in ("multimodal", "image"):
        image_results = _search_images(query, k=k_images)
    return {"text_results": text_results, "image_results": image_results}


def _search_text(query: str, k: int = 10) -> list[dict]:
    vec = embed_query(query)
    raw = query_texts(vec, k=k)
    ids = raw.get("ids", [[]])[0]
    distances = raw.get("distances", [[]])[0]
    vector_scores = {
        embedding_id: 1.0 - distances[index]
        for index, embedding_id in enumerate(ids)
        if index < len(distances)
    }
    bm25_scores = {
        item["chunk_id"]: item["score"]
        for item in BM25Store(settings.bm25_index_path).search(query, k=k)
    }
    candidates = _fuse_text_candidates(vector_scores, bm25_scores, k=k)

    results = []
    session = get_session()
    try:
        for candidate in candidates:
            embedding_id = candidate["chunk_id"]
            chunk = get_chunk_by_embedding_id(session, embedding_id)
            paper = get_paper_by_id(session, chunk.paper_id) if chunk else None
            if not chunk:
                continue
            results.append(
                {
                    "embedding_id": embedding_id,
                    "content": chunk.content,
                    "score": candidate["score"],
                    "paper_id": chunk.paper_id,
                    "paper_title": paper.title if paper else "",
                    "section_title": chunk.section_title or "",
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_start,
                }
            )
    finally:
        session.close()
    return results


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low = min(scores.values())
    high = max(scores.values())
    if low == high:
        return {chunk_id: 1.0 for chunk_id in scores}
    return {
        chunk_id: (score - low) / (high - low)
        for chunk_id, score in scores.items()
    }


def _fuse_text_candidates(
    vector_scores: dict[str, float], bm25_scores: dict[str, float], k: int
) -> list[dict]:
    normalized_vector = _normalize_scores(vector_scores)
    normalized_bm25 = _normalize_scores(bm25_scores)
    candidates = []
    for chunk_id in normalized_vector.keys() | normalized_bm25.keys():
        score = 0.8 * normalized_vector.get(chunk_id, 0.0)
        score += 0.2 * normalized_bm25.get(chunk_id, 0.0)
        candidates.append({"chunk_id": chunk_id, "score": score})
    return sorted(candidates, key=lambda item: (-item["score"], item["chunk_id"]))[:k]


def _search_images(query: str, k: int = 3) -> list[dict]:
    """Hybrid retrieval: BGE-M3 caption + CLIP visual, fused by weighted score."""
    # BGE-M3 caption search
    text_vec = embed_query(query)
    caption_raw = query_figure_captions(text_vec, k=10)

    # CLIP visual search
    from src.embeddings.image_embedder import embed_query as clip_embed_query

    clip_vec = clip_embed_query(query)
    image_raw = query_images(clip_vec, k=10)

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
