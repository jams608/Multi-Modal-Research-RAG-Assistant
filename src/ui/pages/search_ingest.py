import streamlit as st

from src.database.connection import get_session, init_db
from src.database.repository import create_library, list_libraries
from src.ingestion.arxiv_client import search_arxiv
from src.ingestion.local_pdf import save_local_pdf
from src.ingestion.pipeline import ingest_pdf_document
from src.ui.components.paper_card import render_paper_card


init_db()
st.title("Search & Ingest Papers")


def _load_libraries():
    session = get_session()
    try:
        return list_libraries(session)
    finally:
        session.close()


libraries = _load_libraries()
library_names = {library.id: library.name for library in libraries}
pending_library_id = st.session_state.pop("_next_ingest_library_id", None)
if pending_library_id in library_names:
    st.session_state["ingest_library_id"] = pending_library_id

st.subheader("Destination paper library")
selected_library_id = st.selectbox(
    "Choose where new papers will be stored",
    options=list(library_names),
    format_func=lambda library_id: library_names[library_id],
    key="ingest_library_id",
)

with st.expander("Create a new paper library"):
    new_library_name = st.text_input(
        "Library name",
        placeholder="e.g., Wireless Communications, Medical Imaging",
    )
    if st.button("Create library", type="primary"):
        session = get_session()
        try:
            library = create_library(session, new_library_name)
            st.session_state["_next_ingest_library_id"] = library.id
        finally:
            session.close()
        st.rerun()

arxiv_tab, local_tab = st.tabs(["Search arXiv", "Upload local PDFs"])

with arxiv_tab:
    query = st.text_input(
        "Search arXiv",
        placeholder="e.g., attention mechanism, RAG, multimodal learning...",
    )
    col1, col2 = st.columns([1, 5])
    with col1:
        max_results = st.number_input("Max results", min_value=1, max_value=50, value=10)
    with col2:
        search_btn = st.button(":mag: Search", type="primary")

    if search_btn and query:
        with st.spinner(f"Searching arXiv for '{query}'..."):
            results = search_arxiv(query, max_results=max_results)
        if results:
            st.success(f"Found {len(results)} papers")
            for paper in results:
                render_paper_card(
                    paper,
                    show_ingest=True,
                    library_id=selected_library_id,
                )
        else:
            st.info("No results found.")

    if not query and not search_btn:
        st.markdown("Enter a search query above to find papers on arXiv.")

with local_tab:
    st.markdown(
        "Upload one or more PDF files. Titles and authors are read from PDF metadata; "
        "the filename is used when a title is unavailable."
    )
    uploaded_files = st.file_uploader(
        "Local PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    include_images = st.checkbox(
        "Extract and index figures (slower and may download CLIP on first use)",
        value=True,
    )
    if st.button(
        "Ingest uploaded PDFs",
        type="primary",
        disabled=not uploaded_files,
    ):
        for uploaded_file in uploaded_files or []:
            try:
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    paper_data, pdf_path = save_local_pdf(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        selected_library_id,
                    )
                    result = ingest_pdf_document(
                        paper_data,
                        pdf_path,
                        include_images=include_images,
                    )
                st.success(
                    f"{result.title}: {result.chunk_count} text chunks, "
                    f"{result.image_count} figures"
                )
                if result.audit_path:
                    st.caption(f"Parser audit: {result.audit_path}")
            except Exception as exc:
                st.error(f"{uploaded_file.name}: {exc}")
