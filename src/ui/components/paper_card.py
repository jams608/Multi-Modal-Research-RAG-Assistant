import streamlit as st


def render_paper_card(
    paper: dict,
    show_ingest: bool = True,
    library_id: str | None = None,
) -> None:
    with st.container(border=True):
        st.markdown(f"**{paper['title']}**")
        authors = ", ".join(paper["authors"][:5])
        if len(paper["authors"]) > 5:
            authors += " et al."
        st.caption(f"{authors} | {paper.get('published_date', 'N/A')[:10]}")

        abstract = paper.get("abstract", "")
        if abstract:
            st.markdown(abstract[:300] + "..." if len(abstract) > 300 else abstract)

        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            st.link_button(":link: Arxiv", paper.get("source_url", "#"))
        if show_ingest:
            with col2:
                st.button(
                    ":inbox_tray: Ingest",
                    key=f"ingest_{paper['arxiv_id']}",
                    on_click=_ingest_paper,
                    args=(paper, library_id),
                )


def _ingest_paper(paper: dict, library_id: str | None = None) -> None:
    from src.database.models import DEFAULT_LIBRARY_ID
    from src.ingestion.arxiv_client import download_pdf
    from src.ingestion.semantic_scholar import enrich_paper
    from src.ingestion.pipeline import ingest_pdf_document
    from src.utils.hashing import generate_id

    try:
        paper_data = dict(paper)
        target_library_id = library_id or DEFAULT_LIBRARY_ID
        with st.spinner(f"Downloading {paper_data['arxiv_id']}..."):
            pdf_path = download_pdf(paper_data["arxiv_id"], paper_data["pdf_url"])

        with st.spinner("Enriching metadata..."):
            paper_data.update(enrich_paper(paper_data["arxiv_id"]))
        paper_data["id"] = generate_id(paper_data["arxiv_id"])
        paper_data["library_id"] = target_library_id

        with st.spinner("Extracting and indexing the PDF..."):
            result = ingest_pdf_document(paper_data, pdf_path, include_images=True)

        st.success(
            f"Ingested: {result.title} "
            f"({result.chunk_count} chunks, {result.image_count} figures)"
        )
        if result.audit_path:
            st.caption(f"Parser audit: {result.audit_path}")
        st.rerun()
    except Exception as e:
        st.error(f"Ingestion failed: {e}")
