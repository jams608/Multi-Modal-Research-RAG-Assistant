from __future__ import annotations

import logging
from pathlib import Path

from sentence_transformers import SentenceTransformer

from src.config.settings import settings

_embedder: SentenceTransformer | None = None
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

# BGE-M3 query instruction for dense retrieval
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        model_source = _resolve_model_source()
        logger.info("Loading text embedding model from %s", model_source)
        _embedder = SentenceTransformer(
            model_source,
            device="cuda" if _cuda_available() else "cpu",
        )
    return _embedder


def _resolve_model_source() -> str:
    """Prefer an existing local model; otherwise use the model ID."""
    configured_path = settings.bge_model_local_path.strip()
    if configured_path:
        local_path = Path(configured_path).expanduser()
        candidates = (
            [local_path]
            if local_path.is_absolute()
            else [_PROJECT_ROOT / local_path, Path.cwd() / local_path]
        )
        for candidate in candidates:
            if candidate.is_dir():
                return str(candidate.resolve())

    # Model files are intentionally excluded from Git. SentenceTransformer
    # will reuse the user-level Hugging Face cache or download on first use.
    return settings.embedding_model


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
