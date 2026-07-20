from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.ingestion import chunker, pdf_parser
from src.ingestion.parser_audit import write_parser_audit
from src.ingestion.text_cleaner import clean_extracted_text


class TextCleanerTests(unittest.TestCase):
    def test_normalizes_ligatures_soft_hyphens_and_control_characters(self) -> None:
        cleaned, quality = clean_extracted_text(
            "coef\ufb01cient soft\u00adhyphen\ufffd equipmentsand highfrequency\x00"
        )

        self.assertEqual(
            cleaned,
            "coefficient softhyphen equipments and high-frequency",
        )
        self.assertEqual(quality["ligatures_replaced"], 1)
        self.assertEqual(quality["soft_hyphens_removed"], 1)
        self.assertEqual(quality["control_characters_removed"], 1)
        self.assertEqual(quality["replacement_characters"], 1)
        self.assertEqual(quality["joined_words_repaired"], 1)
        self.assertEqual(quality["compound_hyphens_repaired"], 1)


class LayoutAwareParserTests(unittest.TestCase):
    def test_layout_parser_disables_headers_and_footers(self) -> None:
        parsed = [{
            "text": "metal-con\ufb01ned text",
            "metadata": {"page_number": 2},
            "toc_items": [],
        }]
        to_markdown = Mock(return_value=parsed)
        fake_parser = SimpleNamespace(to_markdown=to_markdown)
        with patch.dict(sys.modules, {"pymupdf4llm": fake_parser}):
            pages = pdf_parser._extract_layout_aware("paper.pdf")

        kwargs = to_markdown.call_args.kwargs
        self.assertFalse(kwargs["header"])
        self.assertFalse(kwargs["footer"])
        self.assertTrue(kwargs["page_chunks"])
        self.assertEqual(pages[0]["page"], 2)
        self.assertEqual(pages[0]["text"], "metal-confined text")
        self.assertEqual(pages[0]["parser"], "pymupdf4llm")

    def test_extract_text_falls_back_when_layout_parser_fails(self) -> None:
        fallback_pages = [{"page": 1, "text": "fallback"}]
        with (
            patch.object(pdf_parser, "_extract_layout_aware", side_effect=RuntimeError("bad layout")),
            patch.object(pdf_parser, "_extract_with_pymupdf", return_value=fallback_pages) as fallback,
        ):
            pages = pdf_parser.extract_text("paper.pdf")

        self.assertEqual(pages, fallback_pages)
        self.assertEqual(fallback.call_args.kwargs["fallback_reason"], "bad layout")


class StructureAwareChunkerTests(unittest.TestCase):
    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())

    def test_detects_abstract_and_sections_and_removes_first_page_boilerplate(self) -> None:
        pages = [{
            "page": 1,
            "text": (
                "# A Research Paper\n\n"
                "**Abstract:** This abstract contains a complete finding.\n\n"
                "## 1. Introduction\n\n"
                "**Citation:** Author. Journal 2026.\n\n"
                "The introduction begins with a complete sentence."
            ),
        }]
        with patch.object(chunker, "_count_tokens", side_effect=self._word_count):
            chunks = chunker.chunk_text(pages, "paper-id", chunk_size=50, chunk_overlap=8)

        self.assertEqual([item["chunk_type"] for item in chunks], ["abstract", "introduction"])
        self.assertIn("A Research Paper > Abstract", chunks[0]["section_title"])
        self.assertIn("1. Introduction", chunks[1]["section_title"])
        self.assertNotIn("Citation:", "\n".join(item["content"] for item in chunks))

    def test_chunks_respect_token_limit_and_use_complete_sentence_overlap(self) -> None:
        pages = [{
            "page": 3,
            "text": (
                "## Results\n\n"
                "First complete sentence has several useful words. "
                "Second complete sentence also has several useful words. "
                "Third complete sentence finishes the reported result."
            ),
        }]
        with patch.object(chunker, "_count_tokens", side_effect=self._word_count):
            chunks = chunker.chunk_text(pages, "paper-id", chunk_size=14, chunk_overlap=8)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(item["token_count"] <= 14 for item in chunks))
        for item in chunks:
            body = item["content"].split("\n\n", 1)[-1]
            self.assertTrue(body.endswith("."))


class ParserAuditTests(unittest.TestCase):
    def test_writes_human_and_machine_readable_audit_files(self) -> None:
        pages = [{
            "page": 1,
            "text": "Clean text.",
            "raw_text": "Raw text.",
            "parser": "pymupdf4llm",
            "quality": {
                "raw_characters": 9,
                "cleaned_characters": 11,
                "warnings": [],
            },
        }]
        chunks = [{
            "paper_id": "paper-id",
            "chunk_index": 0,
            "content": "Clean text.",
            "chunk_type": "general",
            "page_start": 1,
            "page_end": 1,
            "section_title": "general",
            "token_count": 3,
        }]
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("src.ingestion.parser_audit.settings.parser_audit_dir", temp_dir):
                audit_dir = write_parser_audit("paper-id", "paper.pdf", pages, chunks)

            expected_files = {
                "raw_pages.md",
                "cleaned_pages.md",
                "chunks.md",
                "chunks.json",
                "quality_report.json",
            }
            self.assertEqual({path.name for path in audit_dir.iterdir()}, expected_files)
            report = json.loads((audit_dir / "quality_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["parser_pipeline"], "layout-aware-v1")
            self.assertEqual(report["chunk_count"], 1)


if __name__ == "__main__":
    unittest.main()
