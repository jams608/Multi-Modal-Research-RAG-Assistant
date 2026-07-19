import streamlit as st


def render_message(role: str, content: str, citations: list[dict] | None = None) -> None:
    with st.chat_message(role):
        st.markdown(content)
        if citations and role == "assistant":
            with st.expander("Sources", expanded=False):
                for i, c in enumerate(citations):
                    if not isinstance(c, dict):
                        st.markdown(f"**[{i+1}]** {c}")
                        continue
                    st.markdown(
                        f"**{c.get('ref', f'[{i+1}]')}** {c.get('paper_title', '')}  \n"
                        f"Page {c.get('page_number', 'N/A')}"
                    )
                    score_parts = []
                    if c.get("vector_score") is not None:
                        score_parts.append(f"Vector: {c['vector_score']:.3f}")
                    if c.get("rerank_score") is not None:
                        score_parts.append(f"Reranker: {c['rerank_score']:.3f}")
                    if score_parts:
                        st.caption(" | ".join(score_parts))
                    if "image_path" in c:
                        st.image(c["image_path"], caption=c.get("content_snippet", ""), width=400)
                    elif c.get("content_snippet"):
                        st.caption(c["content_snippet"][:200])
