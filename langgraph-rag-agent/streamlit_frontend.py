"""Streamlit chat interface for the LangGraph agent."""

import logging
import uuid
from collections.abc import Iterator

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from chatbot_backend import build_chatbot, list_thread_ids
from tools import index_pdf

logger = logging.getLogger(__name__)


@st.cache_resource
def get_chatbot() -> CompiledStateGraph:
    """Build the agent once and share it across reruns."""
    return build_chatbot()


def init_session_state(chatbot: CompiledStateGraph) -> None:
    if "chat_threads" not in st.session_state:
        threads = list_thread_ids(chatbot) or [str(uuid.uuid4())]
        st.session_state["chat_threads"] = threads
        st.session_state["current_thread"] = threads[0]
        st.session_state["document_id"] = str(uuid.uuid4())


def thread_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "document_id": st.session_state["document_id"],
        },
        "metadata": {"thread_id": thread_id, "source": "streamlit_frontend"},
        "run_name": "My_App_Chat_Turn",
    }


def get_messages(chatbot: CompiledStateGraph, thread_id: str) -> list:
    return chatbot.get_state(thread_config(thread_id)).values.get("messages", [])


def render_pdf_upload() -> None:
    st.write("**📄 Document Q&A**")
    uploaded_pdf = st.file_uploader("Upload a PDF to query", type=["pdf"])

    # file_id changes on every upload, so a new file with the same name is indexed too.
    if uploaded_pdf is None or st.session_state.get("last_file_id") == uploaded_pdf.file_id:
        return
    try:
        with st.spinner("Indexing PDF for the agent..."):
            index_pdf(uploaded_pdf.getvalue(), st.session_state["document_id"])
    except ValueError as error:
        st.error(str(error))
        return
    st.session_state["last_file_id"] = uploaded_pdf.file_id
    st.success(f"{uploaded_pdf.name} indexed! The AI can now search it.")


def render_sidebar(chatbot: CompiledStateGraph) -> None:
    with st.sidebar:
        st.title("💬 Conversations")
        st.divider()
        render_pdf_upload()
        st.divider()

        if st.button("➕ New Chat", width="stretch"):
            new_thread = str(uuid.uuid4())
            st.session_state["chat_threads"].insert(0, new_thread)
            st.session_state["current_thread"] = new_thread
            st.rerun()

        st.divider()
        st.write("**Previous Chats**")

        for thread_id in st.session_state["chat_threads"]:
            messages = get_messages(chatbot, thread_id)
            label = messages[0].content[:25] + "..." if messages else "Empty Chat"
            if st.button(label, key=thread_id, width="stretch"):
                st.session_state["current_thread"] = thread_id
                st.rerun()


def stream_response(
    chatbot: CompiledStateGraph, user_input: str, config: dict, status_container
) -> Iterator[str]:
    """Yield the assistant's text and report tool activity in the status box."""
    stream = chatbot.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
        stream_mode="messages",
    )
    for message, _ in stream:
        if isinstance(message, ToolMessage):
            outcome = "❌ Tool `{}` failed." if message.status == "error" else "✅ Tool `{}` returned results."
            status_container.write(outcome.format(message.name))
            continue
        for tool_call in getattr(message, "tool_call_chunks", []):
            if tool_call.get("name"):
                status_container.write(f"🛠️ Calling tool: `{tool_call['name']}`...")
        if isinstance(message, AIMessage) and message.content:
            yield message.content


def main() -> None:
    st.title("My AI Agent (with Tools)")

    try:
        chatbot = get_chatbot()
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    init_session_state(chatbot)
    render_sidebar(chatbot)
    active_thread = st.session_state["current_thread"]

    # Tool messages are left out so the conversation stays readable.
    for message in get_messages(chatbot, active_thread):
        if isinstance(message, HumanMessage):
            st.chat_message("user").markdown(message.content)
        elif isinstance(message, AIMessage) and message.content:
            st.chat_message("assistant").markdown(message.content)

    if user_input := st.chat_input("Type here..."):
        st.chat_message("user").markdown(user_input)
        with st.chat_message("assistant"):
            status = st.status("🤖 Agent thinking...", expanded=True)
            try:
                st.write_stream(stream_response(chatbot, user_input, thread_config(active_thread), status))
                status.update(label="✅ Response complete", state="complete", expanded=False)
            except Exception:
                logger.exception("Chat turn failed")
                status.update(label="❌ Response failed", state="error")
                st.error("The request failed. Check your API key and connection, then try again.")


if __name__ == "__main__":
    main()
