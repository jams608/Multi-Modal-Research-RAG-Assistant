import re
from pathlib import Path

import fitz

from src.config.settings import settings


def extract_text(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    page_chunks = []
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            page_chunks.append({
                "page": page_num + 1,
                "text": text.strip(),
                "metadata": {"page": page_num + 1},
            })
    doc.close()
    return page_chunks


def extract_figures(pdf_path: str, dpi: int = 200) -> list[dict]:
    image_dir = Path(settings.image_storage_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    arxiv_id = Path(pdf_path).stem
    doc = fitz.open(pdf_path)
    results = []

    for page_num, page in enumerate(doc):
        page_text = page.get_text("text")
        image_list = page.get_images(full=True)
        drawings = page.get_drawings()

        # Extract embedded images
        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                ext = base_image["ext"]
            except Exception:
                continue

            # Find image placement on page
            rects = page.get_image_rects(xref)
            bbox = rects[0] if rects else None

            figure_index = len(results) + 1
            filename = f"{arxiv_id}_fig{figure_index:03d}.{ext}"
            output_path = image_dir / filename

            with open(output_path, "wb") as f:
                f.write(image_bytes)

            caption = _find_caption(page_text, bbox, page) if bbox else ""

            results.append({
                "image_path": str(output_path.resolve()),
                "caption": caption,
                "figure_number": figure_index,
                "image_type": _classify_image_type(caption),
                "page_number": page_num + 1,
                "bbox_x0": bbox.x0 if bbox else None,
                "bbox_y0": bbox.y0 if bbox else None,
                "bbox_x1": bbox.x1 if bbox else None,
                "bbox_y1": bbox.y1 if bbox else None,
            })

        # Rasterize large vector drawings (potential figures)
        for draw in drawings:
            if draw["rect"].width > 100 and draw["rect"].height > 100:
                figure_index = len(results) + 1
                filename = f"{arxiv_id}_fig{figure_index:03d}.png"
                output_path = image_dir / filename
                clip = fitz.Rect(draw["rect"])
                pix = page.get_pixmap(dpi=dpi, clip=clip)
                pix.save(output_path)

                caption = _find_caption(page_text, draw["rect"], page)

                results.append({
                    "image_path": str(output_path.resolve()),
                    "caption": caption,
                    "figure_number": figure_index,
                    "image_type": "figure",
                    "page_number": page_num + 1,
                    "bbox_x0": draw["rect"].x0,
                    "bbox_y0": draw["rect"].y0,
                    "bbox_x1": draw["rect"].x1,
                    "bbox_y1": draw["rect"].y1,
                })

    doc.close()
    return results


def _find_caption(page_text: str, bbox, page) -> str:
    caption_line = ""
    lines = page_text.split("\n")
    for line in lines:
        stripped = line.strip()
        if _is_caption_line(stripped):
            caption_line = stripped
            break
    return caption_line


def _is_caption_line(text: str) -> bool:
    return bool(re.match(r"^(Figure|Fig\.|Table)\s*\d+", text, re.IGNORECASE))


def _classify_image_type(caption: str) -> str:
    if caption.lower().startswith("table"):
        return "table"
    if caption.lower().startswith("figure") or caption.lower().startswith("fig."):
        return "figure"
    return "other"
