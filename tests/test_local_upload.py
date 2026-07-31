from __future__ import annotations

import hashlib
from pathlib import Path

import fitz
import pytest

from src.ingestion import local_upload
from src.ingestion.pipeline import IngestionResult


def _pdf_bytes(title: str = "Uploaded Paper", author: str = "A. One; B. Two") -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "A searchable sentence for ingestion tests.")
    document.set_metadata({"title": title, "author": author})
    try:
        return document.tobytes()
    finally:
        document.close()


def test_empty_and_non_pdf_uploads_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        local_upload.save_uploaded_pdf("paper.pdf", b"", tmp_path)
    with pytest.raises(ValueError, match="not a readable PDF"):
        local_upload.save_uploaded_pdf("paper.pdf", b"not pdf", tmp_path)
    with pytest.raises(ValueError, match="Only PDF"):
        local_upload.save_uploaded_pdf("notes.txt", b"text", tmp_path)


def test_upload_uses_hash_safe_name_and_pdf_metadata(tmp_path):
    data = _pdf_bytes()

    saved = local_upload.save_uploaded_pdf(
        "../unsafe name 论文.pdf",
        data,
        tmp_path,
    )

    digest = hashlib.sha256(data).hexdigest()
    assert saved.created is True
    assert saved.path.parent == (tmp_path / "uploads").resolve()
    assert saved.path.name.startswith(digest[:12])
    assert ".." not in saved.path.name
    assert saved.paper_data["arxiv_id"] == f"local-{digest[:24]}"
    assert saved.paper_data["title"] == "Uploaded Paper"
    assert saved.paper_data["authors"] == ["A. One", "B. Two"]


def test_same_content_reuses_file_and_stable_source_id(tmp_path):
    data = _pdf_bytes()

    first = local_upload.save_uploaded_pdf("first.pdf", data, tmp_path)
    second = local_upload.save_uploaded_pdf("first.pdf", data, tmp_path)

    assert first.created is True
    assert second.created is False
    assert first.path == second.path
    assert first.paper_data["id"] == second.paper_data["id"]


def test_ingest_upload_delegates_to_shared_pipeline(tmp_path, monkeypatch):
    calls = []
    expected = IngestionResult("paper-1", "Uploaded", 4, 2)

    def fake_ingest(paper_data, pdf_path, include_images):
        calls.append((paper_data, pdf_path, include_images))
        return expected

    monkeypatch.setattr(local_upload, "ingest_pdf_document", fake_ingest)

    result = local_upload.ingest_uploaded_pdf(
        "paper.pdf",
        _pdf_bytes(),
        include_images=False,
        destination_dir=tmp_path,
    )

    assert result is expected
    assert calls[0][2] is False
    assert Path(calls[0][1]).is_file()


def test_failed_ingestion_removes_newly_saved_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        local_upload,
        "ingest_pdf_document",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
    )

    with pytest.raises(RuntimeError, match="failed"):
        local_upload.ingest_uploaded_pdf(
            "paper.pdf",
            _pdf_bytes(),
            destination_dir=tmp_path,
        )

    assert list((tmp_path / "uploads").glob("*.pdf")) == []
