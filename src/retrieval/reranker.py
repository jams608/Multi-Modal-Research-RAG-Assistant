from sentence_transformers import CrossEncoder

from src.config.settings import settings

_reranker: CrossEncoder | None = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.reranker_model)
    return _reranker


def rerank(
    query: str,
    results: list[dict],
    top_k: int = 5,
    batch_size: int = 16,
) -> list[dict]:
    if len(results) <= 1:
        return [dict(result) for result in results[:top_k]]

    model = _get_reranker()
    pairs = [(query, r.get("content", r.get("caption", ""))) for r in results]
    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
    )

    ranked_results = []
    for result, score in zip(results, scores):
        ranked = dict(result)
        ranked["rerank_score"] = float(score)
        ranked_results.append(ranked)

    ranked_results.sort(
        key=lambda result: result.get("rerank_score", float("-inf")),
        reverse=True,
    )
    for rank, result in enumerate(ranked_results, 1):
        result["rerank_rank"] = rank
    return ranked_results[:top_k]
