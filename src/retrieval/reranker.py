from __future__ import annotations

import logging
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.config.settings import settings

_reranker: CrossEncoder | None = None
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        model_source = _resolve_model_source()
        logger.info("Loading reranker model from %s", model_source)
        _reranker = CrossEncoder(
            model_source,
            max_length=settings.reranker_max_length,
            device="cuda" if _cuda_available() else "cpu",
        )
    return _reranker


def _resolve_model_source() -> str:
    """Return a complete local reranker directory or the configured model ID."""
    configured_path = settings.reranker_local_path.strip()
    if configured_path:
        for candidate in _local_model_candidates(configured_path):
            if _is_usable_model_directory(candidate):
                return str(candidate.resolve())
        logger.warning(
            "RERANKER_LOCAL_PATH does not contain a complete model; "
            "falling back to RERANKER_MODEL."
        )
    return settings.reranker_model


def _local_model_candidates(configured_path: str) -> list[Path]:
    path = Path(configured_path).expanduser()
    if path.is_absolute():
        return [path]

    candidates = [_PROJECT_ROOT / path, Path.cwd() / path]
    return list(dict.fromkeys(candidates))


def _is_usable_model_directory(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    if any(
        (path / filename).is_file()
        for filename in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    ):
        return True
    return bool(
        list(path.glob("model-*.safetensors"))
        or list(path.glob("pytorch_model-*.bin"))
    )


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def rerank(
    query: str,
    results: list[dict],
    top_k: int = 5,
    batch_size: int | None = None,
) -> list[dict]:
    if top_k <= 0 or not results:
        return []
    if len(results) == 1:
        only_result = dict(results[0])
        only_result["rerank_rank"] = 1
        return [only_result]

    model = _get_reranker()
    pairs = [
        (query, result.get("content") or result.get("caption") or "")
        for result in results
    ]
    effective_batch_size = batch_size or settings.reranker_batch_size
    if effective_batch_size <= 0:
        raise ValueError("Reranker batch size must be positive.")
    scores = model.predict(
        pairs,
        batch_size=effective_batch_size,
        show_progress_bar=False,
    )
    if len(scores) != len(results):
        raise RuntimeError("Reranker returned a different number of scores.")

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
