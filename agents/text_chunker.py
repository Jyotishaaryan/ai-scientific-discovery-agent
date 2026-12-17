"""Split page text into overlapping chunks, keeping paper and page references.

Purpose: RAG needs passages small enough to embed, with enough overlap not to cut ideas in
half. Each chunk carries paper_id, title and page so every claim can cite its source.
"""


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size")
    text = (text or "").strip()
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:  # prefer to break at a sentence end or space near the boundary
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind(" "))
            if cut > chunk_size * 0.6:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages: list, paper_id: str, title: str, chunk_size: int = 900, overlap: int = 150) -> list:
    """pages: [{'page': n, 'text': str}] -> list of chunk dicts with source metadata."""
    out = []
    for pg in pages:
        for j, piece in enumerate(chunk_text(pg["text"], chunk_size, overlap)):
            out.append({"paper_id": paper_id, "title": title, "page": pg["page"], "chunk_id": f"{paper_id}:p{pg['page']}:c{j}", "text": piece})
    return out
