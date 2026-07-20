from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import settings


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_tokenizer = None
_tokenizer_checked = False


@dataclass(frozen=True)
class _Element:
    text: str
    page: int
    section_title: str
    chunk_type: str


def chunk_text(
    page_chunks: list[dict],
    paper_id: str,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[dict]:
    """Create structure-aware chunks measured in embedding-model tokens."""
    elements = _extract_elements(page_chunks)
    if not elements:
        return []

    results: list[dict] = []
    current: list[_Element] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        results.append(_build_chunk(paper_id, len(results), current))

    for element in elements:
        fragments = _split_oversized_element(element, chunk_size)
        for fragment in fragments:
            if current and fragment.section_title != current[-1].section_title:
                flush()
                current = []

            proposed = [*current, fragment]
            if current and _count_tokens(_render_content(proposed)) > chunk_size:
                previous = current
                flush()
                current = _natural_overlap(previous, chunk_overlap)
                if current and current[-1].section_title != fragment.section_title:
                    current = []
                if current and _count_tokens(_render_content([*current, fragment])) > chunk_size:
                    current = []
            current.append(fragment)

    flush()
    return results


def _extract_elements(page_chunks: list[dict]) -> list[_Element]:
    elements: list[_Element] = []
    section_levels: dict[int, str] = {}
    current_section = "general"
    document_title = ""

    for page_data in page_chunks:
        page_num = int(page_data["page"])
        for block in _markdown_blocks(page_data.get("text", "")):
            heading = _HEADING_RE.match(block)
            if heading:
                level = len(heading.group(1))
                title = _strip_markdown(heading.group(2))
                section_levels = {
                    existing_level: existing_title
                    for existing_level, existing_title in section_levels.items()
                    if existing_level < level
                }
                section_levels[level] = title
                if level == 1 and not document_title:
                    document_title = title
                current_section = " > ".join(
                    section_levels[key] for key in sorted(section_levels)
                )
                continue

            text = _normalize_block(block)
            if not text:
                continue
            if _is_publication_boilerplate(text, page_num):
                continue
            abstract_match = re.match(r"^\**Abstract:\**\s*(.*)$", text, re.IGNORECASE)
            if abstract_match:
                root = section_levels.get(1)
                section_levels = {1: root} if root else {}
                section_levels[2 if root else 1] = "Abstract"
                current_section = " > ".join(
                    section_levels[key] for key in sorted(section_levels)
                )
                text = abstract_match.group(1).strip()
                if not text:
                    continue
            elements.append(_Element(
                text=text,
                page=page_num,
                section_title=current_section,
                chunk_type=(
                    "general"
                    if current_section == document_title
                    else _classify_section(current_section)
                ),
            ))
    return elements


def _markdown_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            blocks.append("\n".join(buffer).strip())
            buffer.clear()

    for line in text.splitlines():
        if _HEADING_RE.match(line.strip()):
            flush_buffer()
            blocks.append(line.strip())
        elif line.strip():
            buffer.append(line.rstrip())
        else:
            flush_buffer()
    flush_buffer()
    return blocks


def _normalize_block(block: str) -> str:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if not lines:
        return ""
    is_structured = all(
        line.startswith(("|", "- ", "* ", "+ "))
        or bool(re.match(r"^\d+[.)]\s", line))
        for line in lines
    )
    return "\n".join(lines) if is_structured else " ".join(lines)


def _split_oversized_element(element: _Element, max_tokens: int) -> list[_Element]:
    prefix = f"## {element.section_title}\n\n" if element.section_title != "general" else ""
    available_tokens = max(1, max_tokens - _count_tokens(prefix))
    if _count_tokens(element.text) <= available_tokens:
        return [element]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=available_tokens,
        chunk_overlap=0,
        length_function=_count_tokens,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator="end",
    )
    return [
        _Element(
            text=part.strip(),
            page=element.page,
            section_title=element.section_title,
            chunk_type=element.chunk_type,
        )
        for part in splitter.split_text(element.text)
        if part.strip()
    ]


def _natural_overlap(elements: list[_Element], overlap_tokens: int) -> list[_Element]:
    if overlap_tokens <= 0 or not elements:
        return []
    selected: list[_Element] = []
    total = 0
    section = elements[-1].section_title
    for element in reversed(elements):
        if element.section_title != section:
            break
        tokens = _count_tokens(element.text)
        if total + tokens > overlap_tokens:
            if not selected:
                sentence_tail: list[str] = []
                for sentence in reversed(_sentence_parts(element.text)):
                    sentence_tokens = _count_tokens(sentence)
                    if sentence_tail and total + sentence_tokens > overlap_tokens:
                        break
                    if sentence_tokens > overlap_tokens:
                        continue
                    sentence_tail.append(sentence)
                    total += sentence_tokens
                if sentence_tail:
                    selected.append(_Element(
                        text=" ".join(reversed(sentence_tail)),
                        page=element.page,
                        section_title=element.section_title,
                        chunk_type=element.chunk_type,
                    ))
            break
        selected.append(element)
        total += tokens
    return list(reversed(selected))


def _sentence_parts(text: str) -> list[str]:
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?。！？])\s+", text)
        if part.strip()
    ]


def _build_chunk(paper_id: str, chunk_index: int, elements: list[_Element]) -> dict:
    content = _render_content(elements)
    return {
        "paper_id": paper_id,
        "chunk_index": chunk_index,
        "content": content,
        "chunk_type": elements[0].chunk_type,
        "page_start": min(element.page for element in elements),
        "page_end": max(element.page for element in elements),
        "section_title": elements[0].section_title,
        "token_count": _count_tokens(content),
    }


def _render_content(elements: list[_Element]) -> str:
    if not elements:
        return ""
    body = "\n\n".join(element.text for element in elements)
    section = elements[0].section_title
    if section and section != "general":
        return f"## {section}\n\n{body}"
    return body


def _get_tokenizer():
    global _tokenizer, _tokenizer_checked
    if _tokenizer_checked:
        return _tokenizer
    _tokenizer_checked = True
    try:
        from transformers import AutoTokenizer

        configured = Path(settings.bge_model_local_path).expanduser()
        source = str(configured) if configured.is_dir() else settings.embedding_model
        _tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    except Exception:
        _tokenizer = None
    return _tokenizer


def _count_tokens(text: str) -> int:
    tokenizer = _get_tokenizer()
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))

    # Deterministic offline fallback: count CJK characters individually and
    # group Latin words/numbers, with punctuation as separate tokens.
    token_pattern = re.compile(r"[\u3400-\u9fff]|[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+(?:\.\d+)?|[^\w\s]")
    return len(token_pattern.findall(text))


def _detect_section(text: str) -> str:
    for line in text.strip().splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            return _strip_markdown(match.group(2))
    return "general"


def _strip_markdown(text: str) -> str:
    return re.sub(r"[*_`]+", "", text).strip()


def _is_publication_boilerplate(text: str, page_number: int) -> bool:
    if page_number != 1:
        return False
    plain = _strip_markdown(text).lstrip("*").strip().lower()
    prefixes = (
        "citation:",
        "academic editor:",
        "received:",
        "copyright:",
        "correspondence:",
    )
    return plain.startswith(prefixes)


def _classify_section(section_title: str) -> str:
    lower = section_title.split(">")[-1].strip().lower()
    if "abstract" in lower:
        return "abstract"
    if any(word in lower for word in ["introduction", "related work", "background"]):
        return "introduction"
    if any(word in lower for word in ["method", "approach", "proposed", "model"]):
        return "methods"
    if any(word in lower for word in ["experiment", "result", "evaluation", "simulation"]):
        return "results"
    if any(word in lower for word in ["discussion", "analysis"]):
        return "discussion"
    if any(word in lower for word in ["conclusion", "summary"]):
        return "conclusion"
    return "general"
