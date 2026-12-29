"""Measure how often retrieval returns the passage that answers a question.

A hit means that one of the top-k chunks contains the question's evidence text.
Each project's own chunk settings are compared with a TF-IDF keyword baseline
and with the hit rate expected from picking k chunks at random. Only retrieval
is measured, not the answers written by the language model.

    python evaluation/evaluate_retrieval.py --show-misses
"""

import argparse
import importlib.util
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).parent
ROOT = HERE.parent


def load_module(name: str, path: Path):
    """Import a project file by path; the project folders are not packages."""
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize(vectors) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=float)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def squash(text: str) -> str:
    return " ".join(text.split())


def evaluate(name: str, embeddings, chunk_size: int, overlap: int, k: int, show_misses: bool) -> None:
    text = (HERE / "data" / "pep-0008.rst").read_text(encoding="utf-8")
    cases = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    questions = [case["question"] for case in cases]
    chunks = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap).split_text(text)
    relevant = np.array([[squash(case["evidence"]) in squash(chunk) for chunk in chunks] for case in cases])
    if not relevant.any(axis=1).all():
        raise SystemExit(f"No chunk contains the evidence for: {questions[int(relevant.any(axis=1).argmin())]}")

    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(chunks)
    scores = {
        name: normalize(embeddings.embed_documents(questions)) @ normalize(embeddings.embed_documents(chunks)).T,
        "TF-IDF baseline": (tfidf.transform(questions) @ tfidf.transform(chunks).T).toarray(),
    }

    print(f"\nChunks of {chunk_size}/{overlap} characters: {len(chunks)} chunks, {len(cases)} questions, k={k}")
    for label, score in scores.items():
        ranking = np.argsort(-score, axis=1, kind="stable")
        first_hit = np.take_along_axis(relevant, ranking, axis=1).argmax(axis=1) + 1
        hits = first_hit <= k
        print(f"  {label:<20} hit@{k} {hits.sum()}/{len(cases)} = {hits.mean():.2f}   MRR {(1 / first_hit).mean():.2f}")
        if show_misses:
            for question, rank in zip(questions, first_hit, strict=True):
                if rank > k:
                    print(f"      missed (rank {rank}): {question}")
    n = len(chunks)
    chance = np.mean([1 - comb(n - int(r), k) / comb(n, k) for r in relevant.sum(axis=1)])
    print(f"  {'Random chunks':<20} hit@{k} {chance:.2f} expected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunk-size", type=int, help="try another chunk size for the PDF agent")
    parser.add_argument("--k", type=int, help="try another number of retrieved chunks for the PDF agent")
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    pdf = load_module("pdf_tools", ROOT / "langgraph-rag-agent" / "tools.py")
    chunk_size = args.chunk_size or pdf.CHUNK_SIZE
    k = args.k or pdf.RETRIEVED_CHUNKS
    evaluate("all-MiniLM-L6-v2", pdf.get_embeddings(), chunk_size, pdf.CHUNK_OVERLAP, k, args.show_misses)

    video = load_module("video_rag", ROOT / "youtube-qa-agent" / "rag.py")
    # 4 matches RETRIEVED_CHUNKS in youtube-qa-agent/app.py, which cannot be imported without starting the UI.
    settings = (video.CHUNK_SIZE, video.CHUNK_OVERLAP, 4)
    evaluate("all-mpnet-base-v2", video.get_embeddings(), *settings, args.show_misses)


if __name__ == "__main__":
    main()
