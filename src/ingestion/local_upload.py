from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import fitz

from src.config.settings import settings
from src.ingestion.pipeline import IngestionResult, ingest_pdf_document
from src.utils.hashing import generate_id


@dataclass(frozen=True)
class SavedUpload:
    path: Path
    paper_data: dict
    created: bool


def save_uploaded_pdf(
    filename: str,
    data: bytes,
    destination_dir: str | Path | None = None,
) -> SavedUpload:
    """Validate PDF bytes and save them under a deterministic safe filename."""
    original_name = Path(filename).name
    if Path(original_name).suffix.lower() != ".pdf":
        raise ValueError("Only PDF files can be uploaded.")
    if not data:
        raise ValueError("The uploaded PDF is empty.")

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"'{original_name}' is not a readable PDF.") from exc

    try:
        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if document.page_count < 1:
            raise ValueError("The uploaded PDF does not contain any pages.")
        metadata = document.metadata or {}
    finally:
        document.close()

    content_hash = hashlib.sha256(data).hexdigest()
    source_id = f"local-{content_hash[:24]}"
    safe_stem = _safe_filename_stem(Path(original_name).stem)
    output_dir = Path(destination_dir or settings.pdf_storage_dir) / "uploads"
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{content_hash[:12]}_{safe_stem}.pdf"

    created = False
    try:
        with destination.open("xb") as handle:
            handle.write(data)
        created = True
    except FileExistsError:
        pass

    title = str(metadata.get("title") or "").strip() or Path(original_name).stem
    author_text = str(metadata.get("author") or "").strip()
    authors = [
        author.strip()
        for author in re.split(r"[;,]", author_text)
        if author.strip()
    ]
    return SavedUpload(
        path=destination.resolve(),
        paper_data={
            "id": generate_id(source_id),
            "arxiv_id": source_id,
            "title": title,
            "authors": authors,
            "abstract": None,
            "published_date": None,
            "source_url": None,
            "pdf_url": None,
            "tags": ["local-upload"],
        },
        created=created,
    )


def ingest_uploaded_pdf(
    filename: str,
    data: bytes,
    include_images: bool = True,
    destination_dir: str | Path | None = None,
) -> IngestionResult:
    """Save one browser upload and run the shared ingestion pipeline."""
    saved = save_uploaded_pdf(filename, data, destination_dir)
    try:
        return ingest_pdf_document(
            saved.paper_data,
            str(saved.path),
            include_images=include_images,
        )
    except Exception:
        if saved.created:
            saved.path.unlink(missing_ok=True)
        raise


def _safe_filename_stem(stem: str) -> str:
    safe = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")
    return (safe[:80] or "paper").rstrip(". ")
