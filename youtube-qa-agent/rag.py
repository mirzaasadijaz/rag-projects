"""Transcript retrieval and indexing."""

from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Load the embedding model once; it is downloaded on first use."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def fetch_transcript(video_id: str) -> str:
    """Return the transcript text, preferring English over other languages."""
    transcripts = YouTubeTranscriptApi().list(video_id)
    languages = [transcript.language_code for transcript in transcripts]
    # The API only looks for "en" by default, which misses "en-GB" and non-English videos.
    preferred = ["en", *(code for code in languages if code.startswith("en-")), *languages]
    transcript = transcripts.find_transcript(preferred).fetch()

    text = " ".join(snippet.text for snippet in transcript)
    if not text.strip():
        raise ValueError("The transcript was empty.")
    return text


def build_vector_store(video_id: str) -> tuple[FAISS, str]:
    """Index a video's transcript in memory and return the store and full text."""
    transcript = fetch_transcript(video_id)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs = splitter.create_documents(texts=[transcript], metadatas=[{"video_id": video_id}])
    return FAISS.from_documents(docs, get_embeddings()), transcript
