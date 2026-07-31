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
    """Return a complete local model directory or the configured model ID."""
    configured_path = settings.bge_model_local_path.strip()
    if configured_path:
        for candidate in _local_model_candidates(configured_path):
            if _is_usable_model_directory(candidate):
                return str(candidate.resolve())
        logger.warning(
            "BGE_MODEL_LOCAL_PATH does not contain a complete model; "
            "falling back to EMBEDDING_MODEL."
        )
    return settings.embedding_model


def _local_model_candidates(configured_path: str) -> list[Path]:
    path = Path(configured_path).expanduser()
    if path.is_absolute():
        return [path]

    candidates = [_PROJECT_ROOT / path, Path.cwd() / path]
    unique_candidates: list[Path] = []
    for candidate in candidates:
        if candidate not in unique_candidates:
            unique_candidates.append(candidate)
    return unique_candidates


def _is_usable_model_directory(path: Path) -> bool:
    """Reject missing or partial model folders before SentenceTransformer loads."""
    if not path.is_dir():
        return False

    roots = [path, path / "0_Transformer"]
    for root in roots:
        if not (root / "config.json").is_file():
            continue
        if any(
            (root / filename).is_file()
            for filename in (
                "model.safetensors",
                "model.safetensors.index.json",
                "pytorch_model.bin",
                "pytorch_model.bin.index.json",
            )
        ):
            return True
        if any(root.glob("model-*.safetensors")):
            return True
        if any(root.glob("pytorch_model-*.bin")):
            return True
    return False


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
