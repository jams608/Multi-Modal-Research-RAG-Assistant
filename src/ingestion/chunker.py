from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(
    page_chunks: list[dict],
    paper_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n#### ", "\n", " ", ""],
    )

    results = []
    chunk_idx = 0

    for page_data in page_chunks:
        text = page_data["text"]
        page_num = page_data["page"]
        section_title = _detect_section(text)
        chunks = splitter.split_text(text)

        for sub_text in chunks:
            results.append({
                "paper_id": paper_id,
                "chunk_index": chunk_idx,
                "content": sub_text,
                "chunk_type": _classify_section(section_title),
                "page_start": page_num,
                "page_end": page_num,
                "section_title": section_title,
                "token_count": _estimate_tokens(sub_text),
            })
            chunk_idx += 1

    return results


def _detect_section(text: str) -> str:
    first_line = text.strip().split("\n")[0]
    if first_line.startswith("#"):
        return first_line.lstrip("#").strip()
    return "general"


def _classify_section(section_title: str) -> str:
    lower = section_title.lower()
    if any(w in lower for w in ["abstract"]):
        return "abstract"
    if any(w in lower for w in ["introduction", "related work"]):
        return "introduction"
    if any(w in lower for w in ["method", "approach", "proposed"]):
        return "methods"
    if any(w in lower for w in ["experiment", "result", "evaluation"]):
        return "results"
    if any(w in lower for w in ["discussion", "analysis"]):
        return "discussion"
    if any(w in lower for w in ["conclusion", "summary"]):
        return "conclusion"
    return "general"


def _estimate_tokens(text: str) -> int:
    return len(text) // 4
