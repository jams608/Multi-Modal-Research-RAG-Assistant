from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

from src.ingestion.pipeline import DuplicatePaperError, IngestionResult


def test_discover_local_pdfs_returns_only_sorted_pdf_files(tmp_path: Path) -> None:
    (tmp_path / "zeta.pdf").write_bytes(b"zeta")
    (tmp_path / "alpha.PDF").write_bytes(b"alpha")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    from src.ingestion.local_import import discover_local_pdfs

    assert [path.name for path in discover_local_pdfs(tmp_path)] == ["alpha.PDF", "zeta.pdf"]


def test_discover_local_pdfs_creates_missing_storage_directory(tmp_path: Path) -> None:
    storage_dir = tmp_path / "papers"

    from src.ingestion.local_import import discover_local_pdfs

    assert discover_local_pdfs(storage_dir) == []
    assert storage_dir.is_dir()


def test_build_local_paper_data_uses_content_hash_and_file_title(tmp_path: Path) -> None:
    pdf_path = tmp_path / "Attention Is All You Need.pdf"
    pdf_path.write_bytes(b"same pdf bytes")

    from src.ingestion.local_import import build_local_paper_data

    paper_data = build_local_paper_data(pdf_path)

    assert paper_data["arxiv_id"].startswith("local-")
    assert len(paper_data["arxiv_id"]) == 30
    assert paper_data["title"] == "Attention Is All You Need"
    assert paper_data["id"]


def test_ingest_local_pdfs_reports_success_duplicate_and_failure(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archive"
    success = tmp_path / "success.pdf"
    duplicate = tmp_path / "duplicate.pdf"
    failed = tmp_path / "failed.pdf"
    for path in (success, duplicate, failed):
        path.write_bytes(path.name.encode())

    from src.ingestion.local_import import ingest_local_pdfs

    ingest = Mock(
        side_effect=[
            DuplicatePaperError("already present"),
            ValueError("not searchable"),
            IngestionResult("paper-1", "success", 3, 1),
        ]
    )
    with patch("src.ingestion.local_import.ingest_pdf_document", ingest):
        outcomes = ingest_local_pdfs(tmp_path, archive_dir=archive_dir)

    assert [(item.path.name, item.status) for item in outcomes] == [
        ("duplicate.pdf", "skipped"),
        ("failed.pdf", "failed"),
        ("success.pdf", "ingested"),
    ]
    assert outcomes[0].message == "already present"
    assert outcomes[1].message == "not searchable"
    assert outcomes[2].result is not None
    assert not success.exists()
    assert (archive_dir / "success.pdf").exists()
    assert duplicate.exists()
    assert failed.exists()


def test_ingest_local_pdf_avoids_overwriting_an_archived_name(tmp_path: Path) -> None:
    inbox_dir = tmp_path / "inbox"
    archive_dir = tmp_path / "archive"
    inbox_dir.mkdir()
    archive_dir.mkdir()
    source = inbox_dir / "paper.pdf"
    source.write_bytes(b"new paper")
    existing = archive_dir / "paper.pdf"
    existing.write_bytes(b"existing paper")

    from src.ingestion.local_import import ingest_local_pdfs

    with patch(
        "src.ingestion.local_import.ingest_pdf_document",
        return_value=IngestionResult("paper-1", "paper", 3, 1),
    ):
        outcomes = ingest_local_pdfs(inbox_dir, archive_dir=archive_dir)

    archived = archive_dir / "paper-e6290dee.pdf"
    assert existing.read_bytes() == b"existing paper"
    assert archived.read_bytes() == b"new paper"
    assert outcomes[0].archived_path == archived


def test_archive_failure_keeps_pdf_in_inbox(tmp_path: Path) -> None:
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"paper")

    from src.ingestion.local_import import ingest_local_pdfs

    with (
        patch(
            "src.ingestion.local_import.ingest_pdf_document",
            return_value=IngestionResult("paper-1", "paper", 3, 1),
        ),
        patch("src.ingestion.local_import.shutil.move", side_effect=OSError("disk full")),
    ):
        outcomes = ingest_local_pdfs(tmp_path, archive_dir=tmp_path / "archive")

    assert source.exists()
    assert outcomes[0].status == "failed"
    assert outcomes[0].message == "Ingested but could not archive: disk full"
