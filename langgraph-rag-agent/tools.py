"""Tools the agent can call: calculator, web search, and PDF retrieval."""

import os
from functools import lru_cache

import pymupdf
from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from calculator import evaluate_expression

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# The embedding model reads at most 256 tokens, so text past that point in a longer
# chunk is never indexed. 800 characters keeps nearly all chunks within the limit.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
RETRIEVED_CHUNKS = 5
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_INDEXED_PDFS = 20

# One vector store per browser session, so one user's PDF is never searched for another.
_vector_stores: dict[str, FAISS] = {}


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression.
    Use this for all math calculations. Example input: '45 * 10 / 2'
    Supports + - * / // % **, parentheses, pi, e, abs, round, min, max,
    sqrt, exp, log, log10, sin, cos, and tan (radians).
    """
    try:
        return str(evaluate_expression(expression))
    except (ValueError, TypeError, ArithmeticError, RecursionError) as error:
        return f"Error calculating expression: {error}"


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Load the embedding model once; it is downloaded on first use."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def split_pdf(pdf_bytes: bytes) -> list[Document]:
    """Extract the text of a PDF and split it into overlapping chunks.

    Raises ``ValueError`` when the file is too large, unreadable, or has no text.
    """
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError(f"The PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB.")
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("The PDF is password protected.")
            pages = [
                Document(page_content=page.get_text(), metadata={"page": number})
                for number, page in enumerate(pdf, start=1)
            ]
    except pymupdf.FileDataError as error:
        raise ValueError("The file could not be read as a PDF.") from error

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No text was found in the PDF. Scanned pages need OCR first.")
    return chunks


def index_pdf(pdf_bytes: bytes, document_id: str) -> int:
    """Index a PDF for one session, replacing its previous one. Returns the chunk count."""
    chunks = split_pdf(pdf_bytes)
    store = FAISS.from_documents(chunks, get_embeddings())
    _vector_stores.pop(document_id, None)
    _vector_stores[document_id] = store
    while len(_vector_stores) > MAX_INDEXED_PDFS:
        del _vector_stores[next(iter(_vector_stores))]
    return len(chunks)


@tool
def query_uploaded_pdf(query: str, config: RunnableConfig) -> str:
    """Use this tool to search the uploaded PDF document for information matching the query."""
    document_id = config.get("configurable", {}).get("document_id")
    store = _vector_stores.get(document_id)
    if store is None:
        return "No PDF document is currently loaded. Please ask the user to upload a PDF first."

    docs = store.similarity_search(query, k=RETRIEVED_CHUNKS)
    return "\n\n".join(f"Excerpt (page {d.metadata['page']}):\n{d.page_content}" for d in docs)


def get_tools() -> list[BaseTool]:
    """Return the agent's tools. Tavily is included only when its API key is set."""
    tools: list[BaseTool] = [
        calculator,
        DuckDuckGoSearchRun(
            name="duckduckgo_search",
            description="Search the internet for current events, news, or up-to-date web information.",
        ),
        query_uploaded_pdf,
    ]
    if os.getenv("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        tools.append(
            TavilySearch(
                max_results=3,
                name="tavily_search",
                description="Use this tool for comprehensive, accurate, and AI-optimized web searches.",
            )
        )
    return tools
