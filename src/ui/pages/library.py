import streamlit as st

from src.database.connection import get_session, init_db
from src.database.repository import (
    delete_paper,
    get_chunks_by_paper,
    get_images_by_paper,
    list_libraries,
    list_papers,
)
from src.embeddings.embed_pipeline import reindex_paper_vectors
from src.retrieval.vector_store import delete_by_paper_id

init_db()

st.title("Paper Library")


def refresh():
    pass


session = get_session()
try:
    libraries = list_libraries(session)
    library_names = {library.id: library.name for library in libraries}
    selected_library_id = st.selectbox(
        "Paper library",
        options=list(library_names),
        format_func=lambda library_id: library_names[library_id],
        key="library_page_filter",
    )
    search = st.text_input("Filter papers", placeholder="Search by title or abstract...")

    papers = list_papers(
        session,
        search=search if search else None,
        library_id=selected_library_id,
        limit=100,
    )

    if not papers:
        st.info("No papers ingested yet. Go to 'Search & Ingest' to add papers.")
    else:
        st.caption(f"{len(papers)} papers in {library_names[selected_library_id]}")

        for paper in papers:
            with st.expander(f"{paper.title}", expanded=False):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(f"**Authors:** {', '.join(paper.authors)}")
                    st.markdown(f"**Arxiv ID:** {paper.arxiv_id}")
                    st.markdown(f"**Published:** {paper.published_date}")
                    st.markdown(f"**Citations:** {paper.citation_count}")
                    st.markdown(f"**Added:** {paper.added_date.strftime('%Y-%m-%d %H:%M') if paper.added_date else 'N/A'}")
                    if paper.abstract:
                        st.text_area("Abstract", paper.abstract, height=100, disabled=True)

                    images = get_images_by_paper(session, paper.id)
                    chunks = get_chunks_by_paper(session, paper.id)
                    indexed_chunks = sum(1 for chunk in chunks if chunk.embedding_id)
                    st.caption(
                        f"{len(chunks)} text chunks ({indexed_chunks} indexed), "
                        f"{len(images)} figures"
                    )

                    if images:
                        st.subheader("Figures")
                        img_cols = st.columns(min(len(images), 4))
                        for idx, img in enumerate(images):
                            with img_cols[idx % 4]:
                                try:
                                    st.image(img.image_path, caption=img.caption or f"Figure {img.figure_number}", width=200)
                                except Exception:
                                    st.caption(f"Figure {img.figure_number}")

                with c2:
                    if st.button(":arrows_counterclockwise: Rebuild index", key=f"reindex_{paper.id}"):
                        try:
                            with st.spinner("Rebuilding vector index..."):
                                text_count, image_count = reindex_paper_vectors(paper.id)
                            st.success(
                                f"Indexed {text_count} text chunks and {image_count} figures."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Reindex failed: {exc}")
                    if st.button(":wastebasket: Delete", key=f"del_{paper.id}"):
                        delete_by_paper_id(paper.id)
                        delete_paper(session, paper.id)
                        st.success("Paper deleted.")
                        st.rerun()
finally:
    session.close()
