from __future__ import annotations

from sentence_transformers import SentenceTransformer

from src.config.settings import settings

_embedder: SentenceTransformer | None = None

# BGE-M3 query instruction for dense retrieval
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(
            settings.bge_model_local_path,
            device="cuda" if _cuda_available() else "cpu",
        )
    return _embedder


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = _get_embedder()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    model = _get_embedder()
    embedding = model.encode(
        _QUERY_INSTRUCTION + query,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embedding.tolist()
