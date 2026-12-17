"""FAISS vector store with source metadata.

Purpose: index chunk embeddings and return the most similar actual paper passages for a
query, each with its paper title and page number. Can be saved to / loaded from disk.
"""
import json
from pathlib import Path

import faiss
import numpy as np

from agents import embedding as emb


class VectorStore:
    def __init__(self, embed_fn=None):
        self.embed_fn = embed_fn or emb.embed_texts
        self.index = None
        self.chunks = []

    def __len__(self):
        return len(self.chunks)

    def build(self, chunks: list) -> "VectorStore":
        if not chunks:
            raise ValueError("No chunks to index.")
        vecs = self.embed_fn([c["text"] for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.chunks = list(chunks)
        return self

    def search(self, query: str, k: int = 5, paper_id: str = None) -> list:
        """Top-k passages; optionally restricted to a single paper."""
        if self.index is None or not self.chunks:
            return []
        qv = self.embed_fn([query])
        n = len(self.chunks) if paper_id else min(k, len(self.chunks))
        scores, idxs = self.index.search(qv, n)
        results = []
        for s, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            c = self.chunks[i]
            if paper_id and c["paper_id"] != paper_id:
                continue
            results.append({**c, "score": float(s)})
            if len(results) >= k:
                break
        return results

    def save(self, directory) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "chunks.faiss"))
        (d / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory, embed_fn=None) -> "VectorStore":
        d = Path(directory)
        if not (d / "chunks.faiss").exists() or not (d / "chunks.json").exists():
            raise FileNotFoundError(f"No saved index in {d}")
        vs = cls(embed_fn)
        vs.index = faiss.read_index(str(d / "chunks.faiss"))
        vs.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        return vs


def build_corpus(papers: list, embed_fn=None):
    """Extract text from every downloaded PDF, chunk it, and build one FAISS index.

    Updates each paper's 'processing_status' ('indexed', 'needs_ocr', 'no_pdf', 'error: ...')
    and returns (VectorStore or None, papers). Never raises for a single bad PDF."""
    from agents.pdf_processor import PDFError, extract_pdf
    from agents.text_chunker import chunk_pages

    all_chunks = []
    for p in papers:
        pid = (p.get("openalex_id") or p["title"]).rsplit("/", 1)[-1]
        p["paper_id"] = pid
        if p.get("pdf_status") != "downloaded" or not p.get("pdf_path"):
            p["processing_status"] = "no_pdf"
            continue
        try:
            res = extract_pdf(p["pdf_path"])
        except PDFError as exc:
            p["processing_status"] = f"error: {exc}"
            continue
        if res["status"] == "needs_ocr":
            p["processing_status"] = "needs_ocr"
            continue
        chunks = chunk_pages(res["pages"], pid, p["title"])
        p["processing_status"] = "indexed"
        p["n_chunks"] = len(chunks)
        all_chunks.extend(chunks)
    if not all_chunks:
        return None, papers
    return VectorStore(embed_fn).build(all_chunks), papers
