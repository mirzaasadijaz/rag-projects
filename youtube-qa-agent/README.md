# YouTube Video Q&A

A Streamlit app for asking questions about a YouTube video. It indexes the video's transcript and asks a language model to answer only from the retrieved excerpts.

> **Status:** learning project for local use. It is not production-ready.

## Learning objectives

- Build a basic RAG pipeline: fetch, split, embed, retrieve, answer.
- Limit answers to the source text through the prompt.
- Add chat history and streamed answers to a LangChain chain.

## How it works

```mermaid
flowchart LR
    V[YouTube link] --> T[Transcript] --> S[1,000-character chunks] --> E[Embeddings<br/>all-mpnet-base-v2] --> F[(FAISS)]
    Q[Question] --> F
    F -->|top 4 chunks| P[Prompt + chat history] --> L[Groq gpt-oss-20b] --> A[Streamed answer]
```

**Knowledge source.** Only the video's transcript. English is preferred. If there is none, the first available language is used.

Unlike the [LangGraph agent](../langgraph-rag-agent/), this app retrieves on every question and does not choose between tools.

## Technology

Streamlit, LangChain, Groq, FAISS, Sentence Transformers, youtube-transcript-api.

## Setup

You need Python 3.10 or newer and a [Groq API key](https://console.groq.com/keys). From this folder:

```bash
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# Put your key in .env
streamlit run app.py
```

The first video downloads the embedding model (about 400 MB).

## Usage

1. Paste a YouTube link or 11-character video ID in the sidebar. `watch`, `youtu.be`, `shorts`, `live`, and `embed` links work.
2. Click **Load Video**.
3. Ask questions. **Reset Chat** clears the conversation and keeps the video.

Example questions:

- What problem does the speaker say they are solving?
- Which tools or books are mentioned?
- What does the speaker recommend for beginners?
- A question that the video does not cover, to check that the app says so.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `agent.py` | Prompt and answer chain |
| `rag.py` | Transcript download, splitting, and indexing |
| `utils.py` | Video ID extraction |
| `tests/` | Tests with fake transcripts and a scripted model |

To change the model or chunk settings, edit the constants at the top of `agent.py`, `rag.py`, and `app.py`.

## Results

The automated tests cover link parsing, transcript language choice, the prompt sent to the model, and the interface. On 24 questions about one written document, this project's retrieval settings found the right passage in the top 4 for 21 questions (0.88), compared with 13 (0.54) for a keyword baseline. See the [evaluation](../evaluation/) for the method and its limits. Retrieval on real transcripts and answer quality have not been measured.

## Limitations

- Follow-up questions such as "tell me more" are searched as written. The model sees the chat history, but the search does not, so it can retrieve the wrong excerpts.
- The embedding model is mainly for English, so retrieval is weaker for other languages.
- Summary questions see only 4 chunks, not the whole video.
- Auto-generated captions contain mistakes, and visual content is not used.
- The prompt asks the model to stay within the transcript, but it can still make mistakes.
- Transcript excerpts are sent to Groq.
- The index is kept in memory and rebuilt for each video.

## Troubleshooting

- **Captions are disabled, or no transcript was found:** try another video.
- **YouTube blocked the request:** YouTube often blocks cloud and VPN addresses. Try a home connection.
- **GROQ_API_KEY is not set:** check that `.env` is in this folder.

## Author

**Asad Ijaz** ([@mirzaasadijaz](https://github.com/mirzaasadijaz))
