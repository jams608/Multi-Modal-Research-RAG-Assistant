from pathlib import Path

from sentence_transformers import CrossEncoder

_reranker: CrossEncoder | None = None
_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "bge-reranker-v2-m3"


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(str(_MODEL_PATH))
    return _reranker


def rerank(query: str, results: list[dict], top_k: int = 5) -> list[dict]:
    if len(results) <= 1:
        return results

    model = _get_reranker()
    pairs = [(query, r.get("content", r.get("caption", ""))) for r in results]
    scores = model.predict(pairs)

    for r, score in zip(results, scores):
        r["rerank_score"] = float(score)

    results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
    return results[:top_k]
