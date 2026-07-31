import streamlit as st

from src.ingestion.arxiv_client import search_arxiv
from src.ingestion.local_upload import ingest_uploaded_pdf
from src.ingestion.pipeline import DuplicatePaperError
from src.ui.components.paper_card import render_paper_card

st.title("Search & Ingest Papers")

arxiv_tab, upload_tab = st.tabs(["Search arXiv", "Upload local PDFs"])

with arxiv_tab:
    query = st.text_input(
        "Search arXiv",
        placeholder="e.g., attention mechanism, RAG, multimodal learning...",
    )
    col1, col2 = st.columns([1, 5])
    with col1:
        max_results = st.number_input(
            "Max results",
            min_value=1,
            max_value=50,
            value=10,
        )
    with col2:
        search_btn = st.button(
            ":mag: Search",
            type="primary",
            use_container_width=False,
        )

    if search_btn and query:
        with st.spinner(f"Searching arXiv for '{query}'..."):
            results = search_arxiv(query, max_results=max_results)
        if results:
            st.success(f"Found {len(results)} papers")
            for paper in results:
                render_paper_card(paper, show_ingest=True)
        else:
            st.info("No results found.")

    if not query and not search_btn:
        st.markdown("Enter a search query above to find papers on arXiv.")

with upload_tab:
    st.caption(
        "Upload one or more PDFs. Files remain in local storage and are "
        "processed by the same parser and indexes as arXiv papers."
    )
    uploaded_files = st.file_uploader(
        "PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="local_pdf_uploads",
    )
    include_images = st.checkbox(
        "Extract and index figures",
        value=True,
        help="Disable this for faster text-only ingestion.",
    )
    if st.button(
        "Ingest uploaded PDFs",
        type="primary",
        disabled=not uploaded_files,
    ):
        for uploaded_file in uploaded_files or []:
            try:
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    result = ingest_uploaded_pdf(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        include_images=include_images,
                    )
            except DuplicatePaperError as exc:
                st.info(f"{uploaded_file.name}: {exc}")
            except Exception as exc:
                st.error(f"{uploaded_file.name}: {exc}")
            else:
                st.success(
                    f"{result.title}: {result.chunk_count} text chunks, "
                    f"{result.image_count} extracted images"
                )
