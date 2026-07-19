import streamlit as st
from langchain_core.messages import HumanMessage

from src.database.connection import get_session, init_db
from src.database.repository import (
    add_message,
    create_conversation,
    delete_conversation,
    get_conversation,
    get_conversation_messages,
    get_paper_ids_by_library,
    list_conversations,
    list_libraries,
    update_conversation_library,
)
from src.generation.runtime_credentials import (
    clear_runtime_credentials,
    set_runtime_credentials,
)
from src.graph.builder import get_graph
from src.ui.components.chat_renderer import render_message
from src.ui.components.settings_panel import render_settings_panel


init_db()
st.title("Research Chat")
if reranker_warning := st.session_state.pop("reranker_warning", None):
    st.warning(reranker_warning)

# Ephemeral LLM settings (API key and model are never stored in the database).
settings = render_settings_panel()


def _message_dicts(conversation_id: str) -> list[dict]:
    session = get_session()
    try:
        return [
            {"role": message.role, "content": message.content, "citations": message.cited_paper_ids}
            for message in get_conversation_messages(session, conversation_id)
        ]
    finally:
        session.close()


# Ensure there is a current conversation before rendering its library selector.
session = get_session()
try:
    libraries = list_libraries(session)
    default_library_id = libraries[0].id
    current_conv_id = st.session_state.get("current_conv_id")
    current_conversation = (
        get_conversation(session, current_conv_id) if current_conv_id else None
    )
    if current_conversation is None:
        current_conversation = create_conversation(
            session,
            title="New Conversation",
            llm_provider="session",
            llm_model="session-only",
            library_id=default_library_id,
        )
        st.session_state["current_conv_id"] = current_conversation.id
        st.session_state["messages"] = []
    # create_conversation() commits and expires objects loaded by this session.
    # Reload and copy scalar values before the session is closed.
    libraries = list_libraries(session)
    library_names = {library.id: library.name for library in libraries}
    current_conversation_id = current_conversation.id
    current_conversation_library_id = current_conversation.library_id
finally:
    session.close()

if "messages" not in st.session_state:
    st.session_state["messages"] = _message_dicts(current_conversation_id)

# Each conversation remembers its own paper library.
current_library_id = current_conversation_library_id or default_library_id
if current_library_id not in library_names:
    current_library_id = default_library_id

st.sidebar.divider()
st.sidebar.subheader("Paper library for this chat")
selected_library_id = st.sidebar.selectbox(
    "Only papers in this library will be searched",
    options=list(library_names),
    index=list(library_names).index(current_library_id),
    format_func=lambda library_id: library_names[library_id],
    key=f"chat_library_{current_conversation_id}",
)

if selected_library_id != current_conversation_library_id:
    session = get_session()
    try:
        update_conversation_library(
            session,
            current_conversation_id,
            selected_library_id,
        )
    finally:
        session.close()

session = get_session()
try:
    paper_count = len(get_paper_ids_by_library(session, selected_library_id))
finally:
    session.close()
st.sidebar.caption(f"{paper_count} papers in the selected library")

# Conversation management.
st.sidebar.divider()
st.sidebar.subheader("Conversations")

if st.sidebar.button("+ New Conversation", use_container_width=True):
    session = get_session()
    try:
        conversation = create_conversation(
            session,
            title="New Conversation",
            llm_provider="session",
            llm_model="session-only",
            library_id=selected_library_id,
        )
        st.session_state["current_conv_id"] = conversation.id
        st.session_state["messages"] = []
    finally:
        session.close()
    st.rerun()

session = get_session()
try:
    conversations = list_conversations(session)
    for conversation in conversations:
        col_btn, col_del = st.sidebar.columns([4, 1])
        with col_btn:
            label = conversation.title[:24]
            if conversation.library_id in library_names:
                label += f" · {library_names[conversation.library_id][:12]}"
            if st.button(
                label,
                key=f"conv_btn_{conversation.id}",
                use_container_width=True,
            ):
                st.session_state["current_conv_id"] = conversation.id
                st.session_state["messages"] = _message_dicts(conversation.id)
                st.rerun()
        with col_del:
            if st.button(":x:", key=f"conv_del_{conversation.id}"):
                delete_conversation(session, conversation.id)
                if st.session_state.get("current_conv_id") == conversation.id:
                    st.session_state.pop("current_conv_id", None)
                    st.session_state["messages"] = []
                st.rerun()
finally:
    session.close()

st.caption(
    f"Searching library: {library_names[selected_library_id]} ({paper_count} papers)"
)
if paper_count == 0:
    st.info("This paper library is empty. Add papers in Search & Ingest before asking questions.")

# Display chat history.
for message in st.session_state["messages"]:
    render_message(
        role=message["role"],
        content=message["content"],
        citations=message.get("citations"),
    )

# Chat input.
if prompt := st.chat_input("Ask a question about your research papers..."):
    if not settings["api_key"]:
        st.error("Please enter an API key in LLM Settings. It is kept in memory only.")
        st.stop()
    if not settings["model"]:
        st.error("Please select a model or enter a custom model ID.")
        st.stop()
    if paper_count == 0:
        st.error("The selected paper library is empty.")
        st.stop()

    st.session_state["messages"].append(
        {"role": "user", "content": prompt, "citations": []}
    )
    render_message("user", prompt)

    session = get_session()
    try:
        add_message(
            session,
            {
                "conversation_id": current_conversation_id,
                "role": "user",
                "content": prompt,
            },
        )
    finally:
        session.close()

    graph = get_graph()
    thread_id = current_conversation_id
    set_runtime_credentials(thread_id, settings["api_key"], settings["temperature"])
    try:
        with st.spinner("Retrieving papers and reranking candidate passages..."):
            result = graph.invoke(
                {
                    "query": prompt,
                    "messages": [HumanMessage(content=prompt)],
                    "provider": settings["provider"],
                    "model": settings["model"],
                    "retrieval_mode": settings["retrieval_mode"],
                    "library_id": selected_library_id,
                    "use_reranker": settings["use_reranker"],
                    "reranker_candidate_k": settings["reranker_candidate_k"],
                },
                config={"configurable": {"thread_id": thread_id}},
            )
    finally:
        clear_runtime_credentials(thread_id)

    answer = result.get("answer", "Sorry, I could not generate an answer.")
    citations = result.get("citations", [])
    if result.get("reranker_error"):
        st.session_state["reranker_warning"] = result["reranker_error"]

    session = get_session()
    try:
        add_message(
            session,
            {
                "conversation_id": current_conversation_id,
                "role": "assistant",
                "content": answer,
                "cited_paper_ids": citations,
                "cited_image_ids": [
                    citation.get("image_path", "")
                    for citation in citations
                    if isinstance(citation, dict) and citation.get("image_path")
                ],
            },
        )
    finally:
        session.close()

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "citations": citations}
    )
    render_message("assistant", answer, citations)
    st.rerun()
