import uuid

import streamlit as st
from langchain_core.messages import HumanMessage

from src.database.connection import get_session, init_db
from src.database.repository import (
    list_conversations,
    create_conversation,
    delete_conversation,
    get_conversation_messages,
    add_message,
)
from src.graph.builder import get_graph
from src.generation.runtime_credentials import (
    RuntimeCredentials,
    temporary_runtime_credentials,
)
from src.memory.conversation_memory import (
    prepare_conversation_context,
    update_memory_if_eligible,
)
from src.ui.components.settings_panel import render_settings_panel
from src.ui.components.chat_renderer import render_message

init_db()

st.title("Research Chat")

# Sidebar: settings
settings = render_settings_panel()

# Sidebar: conversations
st.sidebar.divider()
st.sidebar.subheader("Conversations")

if st.sidebar.button("+ New Conversation", use_container_width=True):
    session = get_session()
    try:
        conv = create_conversation(
            session,
            title="New Conversation",
            llm_provider="session-only",
            llm_model="session-only",
        )
        st.session_state["current_conv_id"] = conv.id
        st.session_state["messages"] = []
        st.rerun()
    finally:
        session.close()

session = get_session()
try:
    conversations = list_conversations(session)
    for i, conv in enumerate(conversations):
        col_btn, col_del = st.sidebar.columns([4, 1])
        with col_btn:
            if st.button(f"{conv.title[:30]}...", key=f"conv_btn_{conv.id}", use_container_width=True):
                st.session_state["current_conv_id"] = conv.id
                msgs = get_conversation_messages(session, conv.id)
                st.session_state["messages"] = [
                    {"role": m.role, "content": m.content, "citations": m.cited_paper_ids}
                    for m in msgs
                ]
                st.rerun()
        with col_del:
            if st.button(":x:", key=f"conv_del_{conv.id}"):
                delete_conversation(session, conv.id)
                if st.session_state.get("current_conv_id") == conv.id:
                    st.session_state.pop("current_conv_id", None)
                    st.session_state["messages"] = []
                st.rerun()
finally:
    session.close()

# Init session state
if "current_conv_id" not in st.session_state:
    st.session_state["current_conv_id"] = str(uuid.uuid4())
    session = get_session()
    try:
        conv = create_conversation(
            session,
            title="New Conversation",
            llm_provider="session-only",
            llm_model="session-only",
        )
        st.session_state["current_conv_id"] = conv.id
    finally:
        session.close()
    st.session_state["messages"] = []

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display chat history
for msg in st.session_state["messages"]:
    render_message(
        role=msg["role"],
        content=msg["content"],
        citations=msg.get("citations"),
    )

# Chat input
if prompt := st.chat_input("Ask a question about your research papers..."):
    if not settings["model"]:
        st.error("Select a model or enter a custom model ID before chatting.")
        st.stop()

    st.session_state["messages"].append({"role": "user", "content": prompt, "citations": []})
    render_message("user", prompt)

    # Read only completed prior turns before persisting the current prompt.
    session = get_session()
    try:
        conversation_context = prepare_conversation_context(
            session, st.session_state["current_conv_id"]
        )
    finally:
        session.close()

    # Save user message
    session = get_session()
    try:
        add_message(session, {
            "conversation_id": st.session_state["current_conv_id"],
            "role": "user",
            "content": prompt,
        })
    finally:
        session.close()

    # Invoke RAG graph
    graph = get_graph()
    runtime = RuntimeCredentials(
        provider=settings["provider"],
        model=settings["model"],
        temperature=settings["temperature"],
        api_key=settings["api_key"],
    )
    with temporary_runtime_credentials(runtime) as credential_id:
        result = graph.invoke(
            {
                "query": prompt,
                "messages": [HumanMessage(content=prompt)],
                "retrieval_mode": settings["retrieval_mode"],
                "conversation_context": conversation_context,
            },
            config={
                "configurable": {
                    "thread_id": st.session_state["current_conv_id"],
                    "runtime_credential_id": credential_id,
                }
            },
        )

    answer = result.get("answer", "Sorry, I could not generate an answer.")
    citations = result.get("citations", [])

    # Save assistant message
    session = get_session()
    try:
        add_message(session, {
            "conversation_id": st.session_state["current_conv_id"],
            "role": "assistant",
            "content": answer,
            "cited_paper_ids": citations,
            "cited_image_ids": [c.get("image_path", "") for c in citations if isinstance(c, dict) and c.get("image_path")],
        })
    finally:
        session.close()

    # Summarization is best-effort and must not disrupt a successful response.
    try:
        session = get_session()
        try:
            update_memory_if_eligible(
                session,
                st.session_state["current_conv_id"],
                settings["provider"],
                settings["model"],
                settings["api_key"],
            )
        finally:
            session.close()
    except Exception:
        pass

    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "citations": citations,
    })
    render_message("assistant", answer, citations)
    st.rerun()
