from __future__ import annotations

from pathlib import Path

import pytest

from src.graph import nodes
from src.retrieval import reranker


def _candidates(count: int) -> list[dict]:
    return [
        {
            "embedding_id": f"chunk-{index}",
            "content": f"passage {index}",
            "score": 1 - index / 100,
        }
        for index in range(count)
    ]


def _make_complete_model(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"test")
    return path


def test_local_reranker_path_is_preferred(tmp_path, monkeypatch):
    model_dir = _make_complete_model(tmp_path / "reranker")
    monkeypatch.setattr(reranker.settings, "reranker_local_path", str(model_dir))
    monkeypatch.setattr(reranker.settings, "reranker_model", "remote/model")

    assert reranker._resolve_model_source() == str(model_dir.resolve())


def test_incomplete_reranker_path_falls_back_to_model_id(tmp_path, monkeypatch):
    incomplete = tmp_path / "partial"
    incomplete.mkdir()
    (incomplete / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(reranker.settings, "reranker_local_path", str(incomplete))
    monkeypatch.setattr(
        reranker.settings,
        "reranker_model",
        "BAAI/bge-reranker-v2-m3",
    )

    assert reranker._resolve_model_source() == "BAAI/bge-reranker-v2-m3"


def test_loader_uses_configured_length_and_cpu(monkeypatch):
    calls = []
    sentinel = object()

    def fake_cross_encoder(source, max_length, device):
        calls.append((source, max_length, device))
        return sentinel

    monkeypatch.setattr(reranker, "_reranker", None)
    monkeypatch.setattr(reranker, "_resolve_model_source", lambda: "local/model")
    monkeypatch.setattr(reranker, "_cuda_available", lambda: False)
    monkeypatch.setattr(reranker.settings, "reranker_max_length", 768)
    monkeypatch.setattr(reranker, "CrossEncoder", fake_cross_encoder)

    assert reranker._get_reranker() is sentinel
    assert reranker._get_reranker() is sentinel
    assert calls == [("local/model", 768, "cpu")]


def test_scores_define_order_without_mutating_candidates(monkeypatch):
    class FakeModel:
        def predict(self, pairs, batch_size, show_progress_bar):
            assert batch_size == 8
            assert show_progress_bar is False
            assert pairs == [
                ("question", "passage 0"),
                ("question", "passage 1"),
                ("question", "passage 2"),
            ]
            return [0.2, 3.5, -1.0]

    candidates = _candidates(3)
    original = [dict(candidate) for candidate in candidates]
    monkeypatch.setattr(reranker, "_get_reranker", lambda: FakeModel())

    results = reranker.rerank("question", candidates, top_k=2, batch_size=8)

    assert [result["embedding_id"] for result in results] == [
        "chunk-1",
        "chunk-0",
    ]
    assert [result["rerank_rank"] for result in results] == [1, 2]
    assert candidates == original


def test_score_count_mismatch_is_rejected(monkeypatch):
    class BrokenModel:
        def predict(self, pairs, batch_size, show_progress_bar):
            return [0.5]

    monkeypatch.setattr(reranker, "_get_reranker", lambda: BrokenModel())

    with pytest.raises(RuntimeError, match="different number of scores"):
        reranker.rerank("question", _candidates(2))


def test_graph_falls_back_to_hybrid_order_when_reranker_fails(monkeypatch):
    candidates = _candidates(10)

    def fail_reranker(query, results, top_k):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(nodes, "rerank", fail_reranker)

    result = nodes.rerank_text(
        {"query": "question", "text_results": candidates}
    )

    assert result["text_results"] == candidates[:5]
    assert result["reranker_applied"] is False
    assert "Dense+BM25" in result["reranker_error"]


def test_graph_can_disable_reranker(monkeypatch):
    candidates = _candidates(10)
    monkeypatch.setattr(
        nodes,
        "rerank",
        lambda *args, **kwargs: pytest.fail("reranker should not run"),
    )

    result = nodes.rerank_text(
        {
            "query": "question",
            "text_results": candidates,
            "use_reranker": False,
        }
    )

    assert result["text_results"] == candidates[:5]
    assert result["reranker_applied"] is False


def test_retrieve_text_bounds_candidate_pool(monkeypatch):
    calls = []

    def fake_search(query, k_text, mode):
        calls.append((query, k_text, mode))
        return {"text_results": _candidates(k_text), "image_results": []}

    monkeypatch.setattr(nodes, "search", fake_search)

    result = nodes.retrieve_text(
        {"query": "question", "reranker_candidate_k": 1000}
    )

    assert calls == [("question", 100, "text_only")]
    assert result["retrieved_candidates"] == 100


def test_context_exposes_retrieval_and_reranker_scores():
    result = nodes.build_context(
        {
            "retrieval_mode": "text_only",
            "text_results": [
                {
                    "paper_title": "Paper",
                    "section_title": "Results",
                    "page_number": 4,
                    "content": "Relevant passage",
                    "score": 0.81,
                    "rerank_score": 4.2,
                }
            ],
            "image_results": [],
        }
    )

    citation = result["citations"][0]
    assert citation["retrieval_score"] == 0.81
    assert citation["rerank_score"] == 4.2
