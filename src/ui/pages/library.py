import streamlit as st

from src.database.connection import get_session, init_db
from src.database.repository import list_papers, delete_paper, get_images_by_paper, get_chunks_by_paper
from src.embeddings.embed_pipeline import reindex_paper_vectors
from src.retrieval.vector_store import delete_by_paper_id

init_db()

st.title("Paper Library")


def refresh():
    pass


session = get_session()
try:
    search = st.text_input("Filter papers", placeholder="Search by title or abstract...")

    papers = list_papers(session, search=search if search else None, limit=100)

    if not papers:
        st.info("No papers ingested yet. Go to 'Search & Ingest' to add papers.")
    else:
        st.caption(f"{len(papers)} papers in library")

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
                    indexed_images = sum(1 for image in images if image.embedding_id)
                    st.caption(
                        f"{len(chunks)} text chunks ({indexed_chunks} indexed), "
                        f"{len(images)} images ({indexed_images} indexed)"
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
                    if st.button(
                        ":arrows_counterclockwise: Reindex",
                        key=f"reindex_{paper.id}",
                    ):
                        try:
                            with st.spinner("Rebuilding retrieval indexes..."):
                                result = reindex_paper_vectors(paper.id)
                        except Exception as exc:
                            st.error(f"Reindex failed: {exc}")
                        else:
                            st.success(
                                f"Indexed {result.text_chunks} text chunks and "
                                f"{result.indexed_images} captioned images."
                            )
                            st.rerun()
                    if st.button(":wastebasket: Delete", key=f"del_{paper.id}"):
                        delete_by_paper_id(paper.id)
                        delete_paper(session, paper.id)
                        st.success("Paper deleted.")
                        st.rerun()
finally:
    session.close()
