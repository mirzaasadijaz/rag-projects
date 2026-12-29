"""Streamlit interface for asking questions about a YouTube video."""

import logging
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from youtube_transcript_api import (
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
)

from agent import get_conversational_chain
from rag import build_vector_store
from utils import extract_video_id

load_dotenv()

logger = logging.getLogger(__name__)
RETRIEVED_CHUNKS = 4

st.set_page_config(page_title="YouTube Chat Agent", page_icon="🎬", layout="wide")

st.markdown("""
<style>
    .stChatMessage { border-radius: 10px; margin-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_video_id" not in st.session_state:
    st.session_state.current_video_id = None
if "agent_chain" not in st.session_state:
    st.session_state.agent_chain = None

# Sidebar
with st.sidebar:
    st.title("⚙️ Video Source")
    youtube_input = st.text_input("YouTube URL or Video ID", placeholder="e.g. lLS0EGR_hjU")

    col_proc, col_clear = st.columns(2)
    process_btn = col_proc.button("Load Video", width="stretch")
    if col_clear.button("Reset Chat", width="stretch"):
        st.session_state.chat_history = []
        st.rerun()

    if process_btn and youtube_input:
        vid = extract_video_id(youtube_input)
        if not vid:
            st.error("Invalid YouTube URL or ID.")
        elif not os.getenv("GROQ_API_KEY"):
            st.error("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        else:
            with st.spinner("Fetching transcript & creating embeddings..."):
                try:
                    v_store, _ = build_vector_store(vid)
                    retriever = v_store.as_retriever(search_kwargs={"k": RETRIEVED_CHUNKS})
                    st.session_state.agent_chain = get_conversational_chain(retriever)
                    st.session_state.current_video_id = vid
                    st.session_state.chat_history = []
                    st.success("Transcript loaded successfully!")
                except TranscriptsDisabled:
                    st.error("Captions/Transcripts are disabled on this video.")
                except NoTranscriptFound:
                    st.error("No transcript found for this video.")
                except VideoUnavailable:
                    st.error("This video is unavailable.")
                except RequestBlocked:
                    st.error("YouTube blocked the transcript request from this network. Try another connection.")
                except Exception:
                    logger.exception("Loading video %s failed", vid)
                    st.error("The video could not be loaded. See the terminal for details.")

    if st.session_state.current_video_id:
        st.divider()
        st.video(f"https://www.youtube.com/watch?v={st.session_state.current_video_id}")

# Main Chat Area
st.title("🎬 YouTube Video Q&A Agent")

if not st.session_state.agent_chain:
    st.info("👈 Enter a YouTube URL or Video ID in the sidebar to start talking to the video.")
else:
    for msg in st.session_state.chat_history:
        with st.chat_message("user" if isinstance(msg, HumanMessage) else "assistant"):
            st.write(msg.content)

    if user_query := st.chat_input("Ask a question about the video..."):
        with st.chat_message("user"):
            st.write(user_query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Analyzing transcript..."):
                    response_stream = st.session_state.agent_chain.stream({
                        "question": user_query,
                        "chat_history": st.session_state.chat_history
                    })
                    full_reply = st.write_stream(response_stream)
            except Exception:
                logger.exception("Answering failed")
                st.error("The request failed. Check your API key and connection, then try again.")
                st.stop()

        st.session_state.chat_history.append(HumanMessage(content=user_query))
        st.session_state.chat_history.append(AIMessage(content=full_reply))
