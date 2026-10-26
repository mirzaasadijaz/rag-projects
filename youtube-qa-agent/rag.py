from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def build_vector_store(video_id: str):
    ytt_api = YouTubeTranscriptApi()
    
    # Fetch transcript
    fetched_transcript = ytt_api.fetch(video_id)
    transcript_list = fetched_transcript.to_raw_data()
    full_transcript = " ".join(chunk.get("text", "") for chunk in transcript_list)

    if not full_transcript.strip():
        raise ValueError("The transcript was empty.")

    # Chunk the text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.create_documents(
        texts=[full_transcript],
        metadatas=[{"video_id": video_id}]
    )

    # Initialize Hugging Face Embeddings
    # This will download the model to your machine the first time it runs
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # Generate embeddings and store in memory
    vector_store = FAISS.from_documents(docs, embeddings)
    
    return vector_store, full_transcript