from __future__ import annotations

import hashlib
import re
from pathlib import Path

import fitz

from src.config.settings import settings
from src.utils.hashing import generate_id


def save_local_pdf(filename: str, data: bytes, library_id: str) -> tuple[dict, str]:
    """Validate an uploaded PDF, save it locally, and return paper metadata."""
    if not data:
        raise ValueError("The uploaded PDF is empty.")

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"{filename} is not a readable PDF.") from exc

    try:
        if document.page_count == 0:
            raise ValueError(f"{filename} does not contain any pages.")
        metadata = document.metadata or {}
    finally:
        document.close()

    content_hash = hashlib.sha256(data).hexdigest()
    scoped_hash = hashlib.sha256(
        library_id.encode("utf-8") + b"\0" + content_hash.encode("ascii")
    ).hexdigest()
    local_id = f"local:{scoped_hash[:24]}"

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._")
    safe_stem = safe_stem[:80] or "paper"
    destination_dir = Path(settings.pdf_storage_dir) / library_id
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{content_hash[:12]}_{safe_stem}.pdf"
    if not destination.exists():
        destination.write_bytes(data)

    title = (metadata.get("title") or "").strip() or Path(filename).stem
    author_text = (metadata.get("author") or "").strip()
    authors = [part.strip() for part in re.split(r"[;,]", author_text) if part.strip()]
    if not authors:
        authors = ["Unknown author"]

    paper_data = {
        "id": generate_id(local_id),
        "library_id": library_id,
        "arxiv_id": local_id,
        "title": title,
        "authors": authors,
        "abstract": "",
        "published_date": "",
        "source_url": "",
        "pdf_url": "",
        "pdf_path": str(destination.resolve()),
        "tags": ["local-upload"],
    }
    return paper_data, str(destination.resolve())
