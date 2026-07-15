from src.ingestion.chunker import chunk_text, _detect_section, _classify_section


def test_detect_abstract():
    assert _detect_section("# Abstract\nThis paper presents...") == "Abstract"


def test_classify_section():
    assert _classify_section("Introduction") == "introduction"
    assert _classify_section("Methods") == "methods"
    assert _classify_section("Experiments and Results") == "results"
    assert _classify_section("Discussion") == "discussion"
    assert _classify_section("Conclusion") == "conclusion"
    assert _classify_section("Some Random Section") == "general"


def test_chunk_text_creates_chunks():
    page_chunks = [{"page": 1, "text": "The quick brown fox jumps over the lazy dog. " * 50}]
    chunks = chunk_text(page_chunks, paper_id="test-paper-id")
    assert len(chunks) > 0
    for c in chunks:
        assert c["paper_id"] == "test-paper-id"
        assert "content" in c
        assert "chunk_index" in c
        assert c["chunk_type"] in (
            "abstract", "introduction", "methods", "results", "discussion", "conclusion", "general"
        )
