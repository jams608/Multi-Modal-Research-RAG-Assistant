from src.graph import nodes
from src.graph.builder import build_graph


def test_retrieve_text_recalls_ten_then_reranks_results(monkeypatch):
    recalled = [{"content": f"document {index}"} for index in range(10)]
    search_calls = []

    def fake_search(query, k_text, mode):
        search_calls.append((query, k_text, mode))
        return {"text_results": recalled}

    def fake_rerank(query, results, top_k):
        assert query == "test query"
        assert results == recalled
        assert top_k == 5
        return list(reversed(results))[:top_k]

    monkeypatch.setattr(nodes, "search", fake_search)
    monkeypatch.setattr(nodes, "rerank", fake_rerank)

    retrieved = nodes.retrieve_text({"query": "test query"})
    reranked = nodes.rerank_text({"query": "test query", **retrieved})

    assert search_calls == [("test query", 10, "text_only")]
    assert reranked["text_results"] == list(reversed(recalled))[:5]


def test_graph_routes_after_reranking():
    graph = build_graph().get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert ("retrieve_text", "rerank_text") in edges
    assert ("rerank_text", "retrieve_images") in edges
    assert ("rerank_text", "build_context") in edges
