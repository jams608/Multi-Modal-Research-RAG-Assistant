import base64
from io import BytesIO
from pathlib import Path

from PIL import Image
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from src.graph.state import RAGState
from src.retrieval.searcher import search
from src.generation.llm_factory import create_llm, supports_vision
from src.generation.prompts import TEXT_RAG_PROMPT, MULTIMODAL_RAG_PROMPT
from src.generation.runtime_credentials import get_runtime_credentials

_MULTIMODAL_KEYWORDS = [
    "figure", "image", "diagram", "plot", "chart", "table",
    "architecture", "architecture diagram", "how does it look",
    "show me", "visualization", "graph", "illustration",
    "see the", "display", "depict", "schematic", "picture",
    "photo", "drawing",
]


def classify_query(state: RAGState) -> dict:
    user_mode = state.get("retrieval_mode", "text_only")
    if user_mode == "multimodal":
        return {"retrieval_mode": "multimodal"}

    query_lower = state["query"].lower()
    is_multimodal = any(kw in query_lower for kw in _MULTIMODAL_KEYWORDS)
    if is_multimodal:
        return {"retrieval_mode": "multimodal"}
    return {"retrieval_mode": "text_only"}


def retrieve_text(state: RAGState) -> dict:
    results = search(
        state["query"],
        k_text=5,
        mode="text_only",
        library_id=state.get("library_id"),
        use_reranker=state.get("use_reranker", True),
        reranker_candidate_k=state.get("reranker_candidate_k", 30),
    )
    return {
        "text_results": results["text_results"],
        "reranker_applied": results["reranker_applied"],
        "reranker_error": results["reranker_error"],
        "retrieved_candidates": results["retrieved_candidates"],
    }


def retrieve_images(state: RAGState) -> dict:
    results = search(
        state["query"],
        k_images=3,
        mode="image",
        library_id=state.get("library_id"),
    )
    return {"image_results": results["image_results"]}


def build_context(state: RAGState) -> dict:
    text_results = state.get("text_results", [])
    image_results = state.get("image_results", [])
    mode = state.get("retrieval_mode", "text_only")

    parts = []
    citations = []

    for i, tr in enumerate(text_results, 1):
        src = f"[{i}]"
        parts.append(
            f"{src} {tr['paper_title']} "
            f"(Section: {tr['section_title']}, Page: {tr.get('page_number', 'N/A')})\n"
            f"{tr['content']}"
        )
        citations.append({
            "ref": src,
            "paper_title": tr["paper_title"],
            "content_snippet": tr["content"][:200],
            "page_number": tr.get("page_number"),
            "vector_score": tr.get("score"),
            "rerank_score": tr.get("rerank_score"),
        })

    if mode == "multimodal" and image_results:
        parts.append("\n--- Referenced Figures ---")
        for j, ir in enumerate(image_results, 1):
            img_ref = f"[figure_{j}]"
            parts.append(
                f"{img_ref} {ir['caption']} "
                f"(Figure {ir.get('figure_number', j)}, "
                f"Page {ir.get('page_number', 'N/A')})"
            )
            citations.append({
                "ref": img_ref,
                "paper_title": ir["paper_title"],
                "content_snippet": ir["caption"],
                "image_path": ir["image_path"],
                "page_number": ir.get("page_number"),
            })

    return {"context": "\n\n".join(parts), "citations": citations}


def generate_answer(state: RAGState, config: RunnableConfig | None = None) -> dict:
    provider = state.get("provider", "openai")
    model = state.get("model", "gpt-4o")
    mode = state.get("retrieval_mode", "text_only")
    runtime_config = (config or {}).get("configurable", {})
    thread_id = str(runtime_config.get("thread_id", ""))
    credentials = get_runtime_credentials(thread_id)
    api_key = credentials.api_key if credentials else None
    temperature = credentials.temperature if credentials else 0.3

    llm = create_llm(
        provider=provider,
        model=model,
        temperature=temperature,
        api_key=api_key,
    )

    prompt_template = MULTIMODAL_RAG_PROMPT if mode == "multimodal" else TEXT_RAG_PROMPT
    text_context = prompt_template.format(
        context=state["context"],
        question=state["query"],
    )

    if mode == "multimodal" and supports_vision(provider, model):
        image_results = state.get("image_results", [])
        content = _build_multimodal_content(text_context, image_results)
        response = llm.invoke([HumanMessage(content=content)])
    else:
        response = llm.invoke(text_context)

    return {"answer": response.content}


def _build_multimodal_content(text: str, image_results: list[dict]) -> list[dict]:
    parts: list[dict] = [{"type": "text", "text": text}]
    for ir in image_results:
        img_path = ir.get("image_path", "")
        if img_path and Path(img_path).exists():
            image_b64 = _encode_image(img_path)
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_b64}"},
            })
    return parts


def _encode_image(image_path: str) -> str:
    img = Image.open(image_path).convert("RGB")
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def format_output(state: RAGState) -> dict:
    answer = state.get("answer", "")
    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)],
    }
