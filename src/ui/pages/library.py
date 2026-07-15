import streamlit as st

from src.database.connection import get_session, init_db
from src.database.repository import list_papers, delete_paper, get_images_by_paper, get_chunks_by_paper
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
                    st.caption(f"{len(chunks)} text chunks, {len(images)} figures")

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
                    if st.button(":wastebasket: Delete", key=f"del_{paper.id}"):
                        delete_by_paper_id(paper.id)
                        delete_paper(session, paper.id)
                        st.success("Paper deleted.")
                        st.rerun()
finally:
    session.close()
