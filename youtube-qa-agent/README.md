# 🎬 YouTube Video Q&A Agent

A Streamlit app that lets you chat with any YouTube video. It fetches the video's transcript, indexes it in a vector store, and uses a Groq-hosted LLM to answer your questions using only what was said in the video (Retrieval-Augmented Generation).

## Features

- Paste a YouTube URL or an 11-character video ID
- Supports `watch?v=`, `youtu.be/`, `embed/`, and `shorts/` links
- Semantic search over the transcript using FAISS and Hugging Face embeddings
- Conversational memory, so follow-up questions work
- Streaming responses
- Answers grounded strictly in the transcript; the model says so when the transcript lacks the information
- Embedded video player in the sidebar

## How It Works

```
YouTube URL/ID
      │
      ▼
 extract_video_id()            (utils.py)
      │
      ▼
 Fetch transcript              (rag.py, youtube-transcript-api)
      │
      ▼
 Split into chunks             (1000 chars, 200 overlap)
      │
      ▼
 Embed with all-mpnet-base-v2  (Hugging Face, runs locally)
      │
      ▼
 FAISS in-memory vector store
      │
      ▼
 Retriever (top k=4)  ──►  Prompt + chat history  ──►  Groq LLM  ──►  Streamed answer
                                                       (agent.py)
```

## Project Structure

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, session state, and chat loop |
| `agent.py` | Builds the conversational RAG chain (prompt, LLM, retriever) |
| `rag.py` | Fetches the transcript, chunks it, creates embeddings, builds the FAISS store |
| `utils.py` | Helper for extracting the video ID from a URL |
| `requirements.txt` | Python dependencies |

## Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)
- Internet access (for the transcript, the Groq API, and the first-time embedding model download)

## Installation

```bash
# 1. Clone or copy the project files into a folder
cd your-project-folder

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The app loads this automatically with `python-dotenv`.

## Running the App

```bash
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

## Usage

1. Enter a YouTube URL or video ID in the sidebar (e.g. `lLS0EGR_hjU`).
2. Click **Load Video** and wait while the transcript is fetched and embedded.
3. Ask questions in the chat box.
4. Click **Reset Chat** to clear the conversation while keeping the loaded video.
5. Load a different video at any time. The chat history resets automatically.

## Customization

| What | Where | Default |
|------|-------|---------|
| LLM model | `agent.py` → `ChatGroq(model=...)` | `openai/gpt-oss-20b` |
| Temperature | `agent.py` | `0.3` |
| Chunk size / overlap | `rag.py` → `RecursiveCharacterTextSplitter` | `1000` / `200` |
| Embedding model | `rag.py` → `HuggingFaceEmbeddings` | `sentence-transformers/all-mpnet-base-v2` |
| Chunks retrieved per question | `app.py` → `search_kwargs={"k": 4}` | `4` |
| System prompt | `agent.py` → `ChatPromptTemplate` | Transcript-only answers |

## Troubleshooting

- **"Captions/Transcripts are disabled on this video."** The uploader turned off captions. Try another video.
- **"No transcript found for this video."** No transcript exists in an available language.
- **"Invalid YouTube URL or ID."** Check the link or use the 11-character ID.
- **Slow first load.** The embedding model (~400 MB) is downloaded on first use and then cached.
- **`GROQ_API_KEY` errors.** Make sure `.env` exists in the folder you run `streamlit run` from and contains a valid key.
- **Requests blocked when fetching transcripts.** YouTube sometimes blocks cloud/VPN IPs. Try running locally or see the `youtube-transcript-api` docs for proxy options.

## Limitations

- The vector store lives in memory and is rebuilt every time you load a video.
- Only the transcript is used. Visual content and on-screen text are not analyzed.
- Auto-generated captions may contain errors that affect answer quality.
- Very long videos take longer to embed on the first load.

## Tech Stack

- [Streamlit](https://streamlit.io/): UI
- [LangChain](https://www.langchain.com/): RAG orchestration
- [Groq](https://groq.com/): LLM inference
- [Hugging Face Sentence Transformers](https://www.sbert.net/): embeddings
- [FAISS](https://github.com/facebookresearch/faiss): vector search
- [youtube-transcript-api](https://github.com/jdepoix/youtube-transcript-api): transcript retrieval

## Note on Dependencies

`requirements.txt` includes `langchain-google-genai`, which the current code doesn't import. You can remove it unless you plan to use Gemini models.