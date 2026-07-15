import httpx

SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper"


def enrich_paper(arxiv_id: str) -> dict:
    url = f"{SEMANTIC_SCHOLAR_API}/ArXiv:{arxiv_id}"
    fields = "citationCount,influentialCitationCount,externalIds,referenceCount,title,abstract"
    try:
        response = httpx.get(url, params={"fields": fields}, timeout=15.0)
        response.raise_for_status()
        data = response.json()
        return {
            "citation_count": data.get("citationCount", 0),
            "influential_citation_count": data.get("influentialCitationCount", 0),
            "semantic_scholar_id": data.get("paperId", ""),
        }
    except Exception:
        return {
            "citation_count": 0,
            "influential_citation_count": 0,
            "semantic_scholar_id": "",
        }
