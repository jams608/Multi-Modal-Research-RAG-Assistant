from pathlib import Path


def test_paper_card_delegates_ingestion_to_the_shared_pipeline():
    source = Path("src/ui/components/paper_card.py").read_text(encoding="utf-8")

    assert "from src.ingestion.pipeline import ingest_pdf_document" in source
    assert "result = ingest_pdf_document(paper_data, pdf_path, include_images=True)" in source
    assert "from src.ingestion.pdf_parser import extract_text, extract_figures" not in source
    assert "from src.ingestion.chunker import chunk_text" not in source
