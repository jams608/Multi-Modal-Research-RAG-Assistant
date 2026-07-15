import streamlit as st

st.set_page_config(
    page_title="Research RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

pg = st.navigation(
    {
        "Research RAG": [
            st.Page("pages/search_ingest.py", title="Search & Ingest", icon="🔍"),
            st.Page("pages/library.py", title="Library", icon="📚"),
            st.Page("pages/chat.py", title="Chat", icon="💬"),
        ],
    }
)

pg.run()
