import logging
import time
from pathlib import Path

import arxiv
import requests

from src.config.settings import settings

logger = logging.getLogger(__name__)


def _paper_to_dict(result: arxiv.Result) -> dict:
    return {
        "arxiv_id": result.get_short_id(),
        "title": result.title,
        "authors": [a.name for a in result.authors],
        "abstract": result.summary,
        "published_date": result.published.isoformat() if result.published else "",
        "source_url": result.entry_id,
        "pdf_url": result.pdf_url,
    }


def _make_client() -> arxiv.Client:
    return arxiv.Client(page_size=50, delay_seconds=5.0, num_retries=5)


def search_arxiv(query: str, max_results: int = 20) -> list[dict]:
    client = _make_client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    results = []
    try:
        for result in client.results(search):
            results.append(_paper_to_dict(result))
    except arxiv.HTTPError as e:
        if getattr(e, "status", None) == 429:
            wait = 30
            logger.warning("Arxiv rate-limited (HTTP 429). Waiting %ds before retry...", wait)
            time.sleep(wait)
            client = arxiv.Client(page_size=30, delay_seconds=10.0, num_retries=3)
            for result in client.results(search):
                results.append(_paper_to_dict(result))
        else:
            raise
    return results


def search_by_id(arxiv_id: str) -> dict:
    client = _make_client()
    search = arxiv.Search(id_list=[arxiv_id])
    result = next(client.results(search))
    return _paper_to_dict(result)


def download_pdf(arxiv_id: str, pdf_url: str) -> str:
    dest_dir = Path(settings.pdf_storage_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{arxiv_id}.pdf"
    dest_path = dest_dir / filename

    if dest_path.exists():
        return str(dest_path.resolve())

    resp = requests.get(pdf_url, timeout=60)
    resp.raise_for_status()
    dest_path.write_bytes(resp.content)

    return str(dest_path.resolve())
