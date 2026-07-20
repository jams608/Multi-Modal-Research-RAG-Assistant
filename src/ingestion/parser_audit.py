from __future__ import annotations

import json
from pathlib import Path

from src.config.settings import settings


def write_parser_audit(
    paper_id: str,
    pdf_path: str,
    pages: list[dict],
    chunks: list[dict],
) -> Path:
    """Write human- and machine-readable local parsing diagnostics."""
    audit_dir = Path(settings.parser_audit_dir) / paper_id
    audit_dir.mkdir(parents=True, exist_ok=True)

    raw_pages = _render_pages(pages, text_key="raw_text")
    cleaned_pages = _render_pages(pages, text_key="text")
    chunk_markdown = _render_chunks(chunks)
    quality_report = _build_quality_report(pdf_path, pages, chunks)

    _write_text_atomic(audit_dir / "raw_pages.md", raw_pages)
    _write_text_atomic(audit_dir / "cleaned_pages.md", cleaned_pages)
    _write_text_atomic(audit_dir / "chunks.md", chunk_markdown)
    _write_text_atomic(
        audit_dir / "chunks.json",
        json.dumps(chunks, ensure_ascii=False, indent=2),
    )
    _write_text_atomic(
        audit_dir / "quality_report.json",
        json.dumps(quality_report, ensure_ascii=False, indent=2),
    )
    return audit_dir.resolve()


def _render_pages(pages: list[dict], text_key: str) -> str:
    sections = []
    for page in pages:
        sections.append(
            f"# Page {page['page']}\n\n"
            f"Parser: `{page.get('parser', 'unknown')}`\n\n"
            f"{page.get(text_key, '')}"
        )
    return "\n\n---\n\n".join(sections).strip() + "\n"


def _render_chunks(chunks: list[dict]) -> str:
    sections = []
    for chunk in chunks:
        sections.append(
            f"# Chunk {chunk['chunk_index']}\n\n"
            f"- Pages: {chunk.get('page_start')}–{chunk.get('page_end')}\n"
            f"- Section: {chunk.get('section_title', 'general')}\n"
            f"- Type: {chunk.get('chunk_type', 'general')}\n"
            f"- Tokens: {chunk.get('token_count', 0)}\n\n"
            f"{chunk.get('content', '')}"
        )
    return "\n\n---\n\n".join(sections).strip() + "\n"


def _build_quality_report(
    pdf_path: str,
    pages: list[dict],
    chunks: list[dict],
) -> dict:
    warnings = []
    totals = {
        "raw_characters": 0,
        "cleaned_characters": 0,
        "ligatures_replaced": 0,
        "soft_hyphens_removed": 0,
        "control_characters_removed": 0,
        "replacement_characters": 0,
        "joined_words_repaired": 0,
        "compound_hyphens_repaired": 0,
    }
    for page in pages:
        quality = page.get("quality", {})
        for key in totals:
            totals[key] += int(quality.get(key, 0))
        for warning in quality.get("warnings", []):
            warnings.append({"page": page["page"], "message": warning})

    return {
        "parser_pipeline": "layout-aware-v1",
        "pdf_path": str(Path(pdf_path).resolve()),
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "parsers_used": sorted({page.get("parser", "unknown") for page in pages}),
        "totals": totals,
        "warnings": warnings,
    }


def _write_text_atomic(path: Path, content: str) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(content, encoding="utf-8")
    temporary_path.replace(path)
