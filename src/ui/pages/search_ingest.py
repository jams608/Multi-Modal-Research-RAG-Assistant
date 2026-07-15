import streamlit as st

from src.ingestion.arxiv_client import search_arxiv
from src.ui.components.paper_card import render_paper_card

st.title("Search & Ingest Papers")

query = st.text_input("Search Arxiv", placeholder="e.g., attention mechanism, RAG, multimodal learning...")
col1, col2 = st.columns([1, 5])
with col1:
    max_results = st.number_input("Max results", min_value=1, max_value=50, value=10)
with col2:
    search_btn = st.button(":mag: Search", type="primary", use_container_width=False)

if search_btn and query:
    with st.spinner(f"Searching Arxiv for '{query}'..."):
        results = search_arxiv(query, max_results=max_results)
    if results:
        st.success(f"Found {len(results)} papers")
        for paper in results:
            render_paper_card(paper, show_ingest=True)
    else:
        st.info("No results found.")

if not query and not search_btn:
    st.markdown("Enter a search query above to find papers on Arxiv.")
