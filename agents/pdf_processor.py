"""PDF text extraction with PyMuPDF.

Purpose: read a PDF page by page (keeping page numbers), clean the text, and clearly report
failures: missing file, corrupted PDF, or a scanned PDF with no text layer (OCR needed).
"""
import re
from pathlib import Path

MIN_CHARS_PER_DOC = 200  # below this the PDF is treated as scanned / unreadable


class PDFError(RuntimeError):
    pass


def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated line breaks
    text = re.sub(r"\n(?!\n)", " ", text)  # single newlines -> spaces
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def extract_pdf(path) -> dict:
    """Return {'pages': [{'page': n, 'text': str}], 'status': 'ok'|'needs_ocr', 'n_pages': int, 'n_chars': int, 'message': str}.
    Raises PDFError for a missing or corrupted file."""
    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:  # older PyMuPDF
        import fitz

    p = Path(path)
    if not p.exists():
        raise PDFError(f"PDF not found: {p}")
    try:
        doc = fitz.open(str(p))
    except Exception as exc:
        raise PDFError(f"Could not open PDF (corrupted?): {p.name}: {exc}") from exc
    pages = []
    try:
        for i, page in enumerate(doc, start=1):
            try:
                raw = page.get_text("text")
            except Exception:
                raw = ""
            txt = clean_text(raw)
            if txt:
                pages.append({"page": i, "text": txt})
        n_pages = doc.page_count
    finally:
        doc.close()
    n_chars = sum(len(x["text"]) for x in pages)
    if n_chars < MIN_CHARS_PER_DOC:
        return {"pages": [], "status": "needs_ocr", "n_pages": n_pages, "n_chars": n_chars,
                "message": "No usable text layer found. This PDF is probably scanned; OCR is needed (not performed by this project)."}
    return {"pages": pages, "status": "ok", "n_pages": n_pages, "n_chars": n_chars, "message": "Text extracted."}
