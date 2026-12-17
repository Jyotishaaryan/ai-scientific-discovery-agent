import hashlib

import numpy as np
import pytest

from agents.pdf_processor import PDFError, clean_text, extract_pdf
from agents.text_chunker import chunk_pages, chunk_text
from agents.vector_store import VectorStore, build_corpus


def fake_embed(texts):
    """Deterministic bag-of-words hashing embedding (tests the FAISS plumbing without downloading a model)."""
    out = np.zeros((len(texts), 256), dtype="float32")
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.strip('.,').encode()).hexdigest(), 16) % 256] += 1
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


def make_pdf(path, pages):
    import fitz

    doc = fitz.open()
    for text in pages:
        pg = doc.new_page()
        pg.insert_textbox(fitz.Rect(50, 50, 550, 780), text, fontsize=10)
    doc.save(str(path))


LONG1 = "CLAHE contrast enhancement improved plant leaf disease classification accuracy with MobileNet. " * 8
LONG2 = "The PlantVillage dataset contains tomato and potato leaf images used for training convolutional networks. " * 8


def test_clean_text():
    assert clean_text("hyphen-\nated line\nnext") == "hyphenated line next"


def test_extract_ok_and_pages(tmp_path):
    f = tmp_path / "a.pdf"
    make_pdf(f, [LONG1, LONG2])
    r = extract_pdf(f)
    assert r["status"] == "ok" and [p["page"] for p in r["pages"]] == [1, 2]


def test_extract_scanned_missing_corrupt(tmp_path):
    import fitz

    scanned = tmp_path / "s.pdf"
    doc = fitz.open(); doc.new_page(); doc.save(str(scanned))  # blank page: no text layer
    assert extract_pdf(scanned)["status"] == "needs_ocr"
    with pytest.raises(PDFError):
        extract_pdf(tmp_path / "nope.pdf")
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf at all")
    with pytest.raises(PDFError):
        extract_pdf(bad)


def test_chunking_overlap_and_refs():
    text = " ".join(f"word{i}" for i in range(600))
    ch = chunk_text(text, 300, 50)
    assert len(ch) > 3 and all(len(c) <= 300 for c in ch)
    assert ch[0][-20:].split()[-1] in ch[1]  # overlap carries text forward
    with pytest.raises(ValueError):
        chunk_text("x", 100, 100)
    refs = chunk_pages([{"page": 3, "text": text}], "W1", "T", 300, 50)
    assert refs[0]["page"] == 3 and refs[0]["paper_id"] == "W1" and refs[0]["chunk_id"].startswith("W1:p3")


def test_vector_search_returns_passages_with_pages(tmp_path):
    f1, f2 = tmp_path / "1.pdf", tmp_path / "2.pdf"
    make_pdf(f1, [LONG2, LONG1]); make_pdf(f2, [LONG2])
    papers = [
        {"openalex_id": "https://openalex.org/W1", "title": "One", "pdf_status": "downloaded", "pdf_path": str(f1)},
        {"openalex_id": "https://openalex.org/W2", "title": "Two", "pdf_status": "downloaded", "pdf_path": str(f2)},
        {"openalex_id": "https://openalex.org/W3", "title": "Three", "pdf_status": "no_open_pdf", "pdf_path": None},
    ]
    vs, papers = build_corpus(papers, fake_embed)
    assert [p["processing_status"] for p in papers] == ["indexed", "indexed", "no_pdf"]
    hits = vs.search("CLAHE contrast enhancement accuracy", 2)
    assert hits[0]["paper_id"] == "W1" and hits[0]["page"] == 2 and "CLAHE" in hits[0]["text"]
    only2 = vs.search("tomato potato dataset", 3, paper_id="W2")
    assert only2 and all(h["paper_id"] == "W2" for h in only2)
    vs.save(tmp_path / "idx")
    again = VectorStore.load(tmp_path / "idx", fake_embed)
    assert again.search("CLAHE", 1)[0]["paper_id"] == "W1"
    with pytest.raises(FileNotFoundError):
        VectorStore.load(tmp_path / "none")


def test_build_corpus_no_text_returns_none(tmp_path):
    vs, papers = build_corpus([{"openalex_id": "W1", "title": "x", "pdf_status": "failed", "pdf_path": None}], fake_embed)
    assert vs is None and papers[0]["processing_status"] == "no_pdf"
