# LangGraph RAG Agent

A Streamlit chatbot that decides for itself when to search an uploaded PDF, search the web, or use a calculator. It is built with LangGraph and remembers past conversations.

> **Status:** learning project for local, single-user use. It is not production-ready.

## Learning objectives

- Build a tool-calling agent as a LangGraph state graph.
- Offer retrieval as a tool, so the model searches the PDF only when it needs to.
- Save and resume conversations with a SQLite checkpointer.
- Handle model-generated input safely, such as calculator expressions.

## How it works

```mermaid
flowchart LR
    U[User question] --> C[Chat node<br/>Groq gpt-oss-20b]
    C -->|needs a tool| T[Tool node]
    T --> C
    C -->|done| A[Streamed answer]
    T -.-> P[PDF search<br/>FAISS + MiniLM]
    T -.-> W[Web search<br/>DuckDuckGo, Tavily]
    T -.-> M[Calculator]
    C <-.-> D[(SQLite history)]
```

**Retrieval.** PyMuPDF extracts the text of each page. The text is split into 800-character chunks with a 200-character overlap and embedded locally with `all-MiniLM-L6-v2`. For each search, FAISS returns the 5 closest chunks with their page numbers.

**Knowledge sources.** The PDF you upload, live web results, and the model's own knowledge. Nothing is indexed in advance.

## Technology

Streamlit, LangGraph, LangChain, Groq, FAISS, Sentence Transformers, PyMuPDF, SQLite.

## Setup

You need Python 3.10 or newer and a [Groq API key](https://console.groq.com/keys). A Tavily key is optional. From this folder:

```bash
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# Put your key in .env
streamlit run streamlit_frontend.py
```

The first PDF upload downloads the embedding model (about 90 MB).

## Usage

- Upload a PDF in the sidebar and wait for the "indexed" message.
- **New Chat** starts a conversation. Click an earlier chat to resume it.
- The indexed PDF is available in all chats of the current browser session, until you upload another one or restart the app.

Example questions:

| Question | Expected tool |
|---|---|
| What are the main conclusions of the uploaded document? | `query_uploaded_pdf` |
| Which page mentions the refund deadline? | `query_uploaded_pdf` |
| What is 18% of 4,250, plus 99? | `calculator` |
| What are today's top technology headlines? | `duckduckgo_search` or `tavily_search` |

## Files

| File | Purpose |
|---|---|
| `streamlit_frontend.py` | Chat interface, PDF upload, conversation list |
| `chatbot_backend.py` | LangGraph agent and SQLite history |
| `tools.py` | PDF indexing and search, web search, calculator tool |
| `calculator.py` | Arithmetic evaluator that does not use `eval` |
| `prompt.py` | System prompt |
| `tests/` | Tests with a scripted model |

## Results

On 24 questions about one document, the current settings retrieved the right passage in the top 5 for 21 questions (0.88), compared with 15 (0.62) for a keyword baseline. The previous settings found 17 in the top 3. See the [evaluation](../evaluation/) for the method and its limits. The quality of the final answers and of the tool choice has not been measured.

## Limitations

- PDFs without a text layer (scans) are rejected, because there is no OCR.
- Summary questions see only 5 chunks, not the whole document.
- Everyone who can open the app sees all saved chats, because there are no accounts. Run it only on your own machine.
- Chats are stored unencrypted in `chatbot.db`. PDF excerpts are sent to Groq, and search queries go to the search providers.
- The PDF index is kept in memory and is lost on restart.
- Long conversations are sent to the model in full and can reach its context limit.
- FAISS and DuckDuckGo use `langchain-community`, which is no longer actively maintained. Its version is limited in `requirements.txt`.

## Author

**Asad Ijaz** ([@mirzaasadijaz](https://github.com/mirzaasadijaz))
