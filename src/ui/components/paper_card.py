import streamlit as st


def render_paper_card(paper: dict, show_ingest: bool = True) -> None:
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
                    args=(paper,),
                )


def _ingest_paper(paper: dict) -> None:
    from src.database.connection import get_session, init_db
    from src.ingestion.arxiv_client import download_pdf
    from src.ingestion.pdf_parser import extract_text, extract_figures
    from src.ingestion.chunker import chunk_text
    from src.ingestion.semantic_scholar import enrich_paper
    from src.database.repository import add_paper
    from src.embeddings.embed_pipeline import process_paper_text, process_paper_images
    from src.utils.hashing import generate_id

    init_db()
    session = get_session()
    try:
        with st.spinner(f"Downloading {paper['arxiv_id']}..."):
            pdf_path = download_pdf(paper["arxiv_id"], paper["pdf_url"])
        paper["pdf_path"] = pdf_path

        with st.spinner("Enriching metadata..."):
            enrich = enrich_paper(paper["arxiv_id"])
            paper.update(enrich)

        paper["id"] = generate_id(paper["arxiv_id"])
        db_paper = add_paper(session, paper)

        with st.spinner("Extracting text..."):
            page_chunks = extract_text(pdf_path)
        chunks = chunk_text(page_chunks, paper_id=db_paper.id)
        with st.spinner(f"Embedding {len(chunks)} text chunks..."):
            process_paper_text(db_paper.id, chunks, store_vectors=True)

        with st.spinner("Extracting figures..."):
            images = extract_figures(pdf_path)
            for img in images:
                img["paper_id"] = db_paper.id
        if images:
            with st.spinner(f"Embedding {len(images)} figures..."):
                process_paper_images(db_paper.id, images, store_vectors=True)

        st.success(f"Ingested: {paper['title']} ({len(chunks)} chunks, {len(images)} figures)")
        st.rerun()
    except Exception as e:
        st.error(f"Ingestion failed: {e}")
    finally:
        session.close()
