from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import RAGState
from src.graph.nodes import (
    classify_query,
    retrieve_text,
    rerank_text,
    retrieve_images,
    build_context,
    generate_answer,
    format_output,
)


def build_graph() -> StateGraph:
    builder = StateGraph(RAGState)

    builder.add_node("classify_query", classify_query)
    builder.add_node("retrieve_text", retrieve_text)
    builder.add_node("rerank_text", rerank_text)
    builder.add_node("retrieve_images", retrieve_images)
    builder.add_node("build_context", build_context)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("format_output", format_output)

    builder.add_edge(START, "classify_query")
    builder.add_edge("classify_query", "retrieve_text")
    builder.add_edge("retrieve_text", "rerank_text")

    def route_after_classify(state: RAGState) -> str:
        if state.get("retrieval_mode") == "multimodal":
            return "retrieve_images"
        return "build_context"

    builder.add_conditional_edges(
        "rerank_text",
        route_after_classify,
        {"retrieve_images": "retrieve_images", "build_context": "build_context"},
    )
    builder.add_edge("retrieve_images", "build_context")
    builder.add_edge("build_context", "generate_answer")
    builder.add_edge("generate_answer", "format_output")
    builder.add_edge("format_output", END)

    return builder.compile(checkpointer=MemorySaver())


_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
