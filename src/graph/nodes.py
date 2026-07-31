import base64
import logging
from io import BytesIO
from pathlib import Path

from PIL import Image
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from src.graph.state import RAGState
from src.retrieval.reranker import rerank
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
_FINAL_TEXT_K = 5
_DEFAULT_RERANKER_CANDIDATE_K = 10
_MAX_RERANKER_CANDIDATE_K = 100
logger = logging.getLogger(__name__)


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
    use_reranker = state.get("use_reranker", True)
    candidate_k = _FINAL_TEXT_K
    if use_reranker:
        requested_k = state.get(
            "reranker_candidate_k",
            _DEFAULT_RERANKER_CANDIDATE_K,
        )
        candidate_k = min(
            max(_FINAL_TEXT_K, int(requested_k)),
            _MAX_RERANKER_CANDIDATE_K,
        )
    results = search(state["query"], k_text=candidate_k, mode="text_only")
    return {
        "text_results": results["text_results"],
        "retrieved_candidates": len(results["text_results"]),
    }


def rerank_text(state: RAGState) -> dict:
    candidates = state.get("text_results", [])
    if not state.get("use_reranker", True) or len(candidates) <= 1:
        return {
            "text_results": candidates[:_FINAL_TEXT_K],
            "reranker_applied": False,
            "reranker_error": "",
        }
    try:
        ranked = rerank(state["query"], candidates, top_k=_FINAL_TEXT_K)
    except Exception:
        logger.exception("Reranker failed; preserving the hybrid retrieval order.")
        return {
            "text_results": candidates[:_FINAL_TEXT_K],
            "reranker_applied": False,
            "reranker_error": (
                "Reranker could not be loaded or executed; "
                "Dense+BM25 ranking was used instead."
            ),
        }
    return {
        "text_results": ranked,
        "reranker_applied": True,
        "reranker_error": "",
    }


def retrieve_images(state: RAGState) -> dict:
    results = search(state["query"], k_images=3, mode="image")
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
            "retrieval_score": tr.get("score"),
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


def generate_answer(
    state: RAGState,
    config: RunnableConfig | None = None,
) -> dict:
    configurable = (config or {}).get("configurable", {})
    credentials = get_runtime_credentials(
        str(configurable.get("runtime_credential_id", ""))
    )
    provider = credentials.provider if credentials else state.get("provider", "openai")
    model = credentials.model if credentials else state.get("model", "gpt-4o")
    temperature = (
        credentials.temperature
        if credentials
        else state.get("temperature", 0.3)
    )
    mode = state.get("retrieval_mode", "text_only")

    llm_kwargs = {
        "provider": provider,
        "model": model,
        "temperature": temperature,
    }
    if credentials:
        llm_kwargs["api_key"] = credentials.api_key
    llm = create_llm(**llm_kwargs)

    prompt_template = MULTIMODAL_RAG_PROMPT if mode == "multimodal" else TEXT_RAG_PROMPT
    text_context = prompt_template.format(
        conversation_context=state.get("conversation_context", ""),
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
