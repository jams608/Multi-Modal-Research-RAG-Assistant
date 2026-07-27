from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.config.settings import settings
from src.ingestion.pipeline import DuplicatePaperError, IngestionResult, ingest_pdf_document
from src.utils.hashing import generate_id


@dataclass(frozen=True)
class LocalIngestionOutcome:
    path: Path
    status: str
    message: str
    result: IngestionResult | None = None
    archived_path: Path | None = None


def discover_local_pdfs(storage_dir: str | Path | None = None) -> list[Path]:
    """Return PDF files placed directly in the local paper storage directory."""
    directory = Path(storage_dir or settings.local_pdf_inbox_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.lower(),
    )


def build_local_paper_data(pdf_path: str | Path) -> dict:
    """Create stable local-source metadata from a PDF without external lookups."""
    path = Path(pdf_path).resolve()
    content_hash = _file_sha256(path)
    source_id = f"local-{content_hash[:24]}"
    return {
        "id": generate_id(source_id),
        "arxiv_id": source_id,
        "title": path.stem,
        "authors": [],
        "abstract": None,
        "published_date": None,
        "source_url": None,
        "pdf_url": None,
    }


def ingest_local_pdfs(
    storage_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
) -> list[LocalIngestionOutcome]:
    """Ingest each PDF in the local storage directory through the shared pipeline."""
    outcomes: list[LocalIngestionOutcome] = []
    destination_dir = Path(archive_dir or settings.pdf_storage_dir)
    for pdf_path in discover_local_pdfs(storage_dir):
        try:
            result = ingest_pdf_document(
                build_local_paper_data(pdf_path),
                str(pdf_path.resolve()),
                include_images=True,
            )
        except DuplicatePaperError as exc:
            outcomes.append(LocalIngestionOutcome(pdf_path, "skipped", str(exc)))
        except Exception as exc:
            outcomes.append(LocalIngestionOutcome(pdf_path, "failed", str(exc)))
        else:
            try:
                archived_path = _archive_pdf(pdf_path, destination_dir)
            except OSError as exc:
                outcomes.append(
                    LocalIngestionOutcome(
                        pdf_path,
                        "failed",
                        f"Ingested but could not archive: {exc}",
                        result,
                    )
                )
                continue
            outcomes.append(
                LocalIngestionOutcome(
                    pdf_path,
                    "ingested",
                    result.title,
                    result,
                    archived_path,
                )
            )
    return outcomes


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _archive_pdf(source_path: Path, archive_dir: Path) -> Path:
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / source_path.name
    if destination.exists():
        destination = archive_dir / (
            f"{source_path.stem}-{_file_sha256(source_path)[:8]}{source_path.suffix.lower()}"
        )
    shutil.move(str(source_path), str(destination))
    return destination
