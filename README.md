# RAG Projects

Two small learning projects that explore retrieval-augmented generation (RAG): answering questions from a document or transcript instead of from a language model's memory alone.

> **Status:** educational and experimental. These apps run locally for one user. They are not production-ready.

## Projects

| Project | What it does | Pattern practised |
|---|---|---|
| [langgraph-rag-agent](langgraph-rag-agent/) | Chatbot that can search an uploaded PDF, search the web, and do arithmetic | Agent that chooses its own tools |
| [youtube-qa-agent](youtube-qa-agent/) | Chat about a YouTube video using its transcript | Fixed pipeline that retrieves on every question |

## Learning objectives

- Split, embed, and search text with FAISS and sentence-transformer models.
- Compare a fixed RAG chain (LangChain) with a tool-calling agent (LangGraph).
- Keep conversation history across turns and restarts.
- Measure retrieval separately from the generated answer.

## Repository structure

```text
rag-projects/
├── langgraph-rag-agent/    # PDF and web agent, with its own README and tests
├── youtube-qa-agent/       # YouTube transcript Q&A, with its own README and tests
├── evaluation/             # Retrieval evaluation: script, questions, source document
├── pyproject.toml          # Test and lint settings
└── requirements-dev.txt    # Dependencies for tests and evaluation
```

There are no notebooks, trained models, or private datasets in this repository.

## Installation

You need Python 3.10 or newer and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/mirzaasadijaz/rag-projects.git
cd rag-projects
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Then follow the README of the project you want to run. The first install downloads PyTorch, which can take several gigabytes on Linux.

## Results

Retrieval was measured on 24 hand-written questions about [PEP 8](https://peps.python.org/pep-0008/). A hit means that one of the top *k* chunks contains the passage that answers the question.

| Settings | Embedding search | TF-IDF keyword baseline | Random chunks |
|---|---|---|---|
| PDF agent before: 1,500-character chunks, k=3 | 17/24 (0.71) | 17/24 (0.71) | 0.09 |
| PDF agent now: 800-character chunks, k=5 | **21/24 (0.88)** | 15/24 (0.62) | 0.07 |
| YouTube Q&A: 1,000-character chunks, k=4 | **21/24 (0.88)** | 13/24 (0.54) | 0.08 |

The PDF agent's old chunks were longer than the 256 tokens that the embedding model reads, so the end of each chunk was never indexed. This is a small test on one document, and the new settings were compared on the same questions, so read it as a direction and not as a general accuracy figure. See [evaluation](evaluation/) for the method and how to run it.

The YouTube settings were tested on this written document, not on a real transcript. The quality of the generated answers has **not** been measured.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
ruff check .
```

The tests use fake models and transcripts, so they need no API keys, downloads, or network access.

## Author

**Asad Ijaz** ([@mirzaasadijaz](https://github.com/mirzaasadijaz))
