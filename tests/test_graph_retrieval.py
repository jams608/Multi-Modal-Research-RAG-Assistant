from src.graph import nodes
from src.graph.builder import build_graph


class _RecordingLlm:
    def __init__(self):
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return type("Response", (), {"content": "answer"})()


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


def test_generate_answer_includes_conversation_context_in_text_prompt(monkeypatch):
    llm = _RecordingLlm()
    monkeypatch.setattr(nodes, "create_llm", lambda **kwargs: llm)

    nodes.generate_answer({
        "query": "What are its limitations?",
        "context": "[1] Paper context",
        "conversation_context": "User previously asked about Method X.",
    })

    prompt = llm.calls[0]
    assert "Conversation context:\nUser previously asked about Method X." in prompt
    assert prompt.index("Conversation context:") < prompt.index("Context from papers:")


def test_generate_answer_passes_explicit_temperature_to_llm(monkeypatch):
    llm = _RecordingLlm()
    calls = []

    def fake_create_llm(**kwargs):
        calls.append(kwargs)
        return llm

    monkeypatch.setattr(nodes, "create_llm", fake_create_llm)

    nodes.generate_answer({
        "query": "Summarize the method.",
        "context": "[1] Paper context",
        "temperature": 0.8,
    })

    assert calls == [{"provider": "openai", "model": "gpt-4o", "temperature": 0.8}]


def test_generate_answer_defaults_temperature_when_absent(monkeypatch):
    llm = _RecordingLlm()
    calls = []

    def fake_create_llm(**kwargs):
        calls.append(kwargs)
        return llm

    monkeypatch.setattr(nodes, "create_llm", fake_create_llm)

    nodes.generate_answer({"query": "Summarize the method.", "context": "[1] Paper context"})

    assert calls == [{"provider": "openai", "model": "gpt-4o", "temperature": 0.3}]


def test_generate_answer_includes_conversation_context_in_multimodal_payload(monkeypatch):
    llm = _RecordingLlm()
    monkeypatch.setattr(nodes, "create_llm", lambda **kwargs: llm)
    monkeypatch.setattr(nodes, "supports_vision", lambda provider, model: True)

    nodes.generate_answer({
        "query": "What does the figure show?",
        "context": "[figure_1] Diagram context",
        "conversation_context": "We are discussing Figure 2.",
        "retrieval_mode": "multimodal",
        "image_results": [],
    })

    payload = llm.calls[0]
    prompt = payload[0].content[0]["text"]
    assert "Conversation context:\nWe are discussing Figure 2." in prompt
    assert prompt.index("Conversation context:") < prompt.index("Context from papers:")
