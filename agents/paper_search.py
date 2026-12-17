"""Literature retrieval from OpenAlex.

Purpose: turn a research question into 5-10 unique papers with metadata (title, authors,
year, abstract, DOI, OpenAlex ID, open-access PDF info), save them to JSON, and download
PDFs only when they are genuinely accessible (response must be a real PDF).
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import requests

import config

OPENALEX_URL = "https://api.openalex.org/works"
UA = "ai-scientific-discovery-agent/1.0 (student research prototype)"


class PaperSearchError(RuntimeError):
    pass


def reconstruct_abstract(inv: Optional[dict]) -> str:
    """OpenAlex stores abstracts as an inverted index {word: [positions]}; rebuild the text."""
    if not inv:
        return ""
    positions = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    return " ".join(w for _, w in sorted(positions))


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def parse_work(work: dict) -> Optional[dict]:
    """Convert one OpenAlex work into our paper record. Returns None if there is no title."""
    title = (work.get("title") or work.get("display_name") or "").strip()
    if not title:
        return None
    authors = [
        (a.get("author") or {}).get("display_name")
        for a in (work.get("authorships") or [])
        if (a.get("author") or {}).get("display_name")
    ]
    oa = work.get("best_oa_location") or {}
    primary = work.get("primary_location") or {}
    pdf_url = oa.get("pdf_url") or None
    if not pdf_url:
        for loc in work.get("locations") or []:
            if loc.get("is_oa") and loc.get("pdf_url"):
                pdf_url = loc["pdf_url"]
                break
    doi = work.get("doi")
    return {
        "openalex_id": work.get("id"),
        "title": title,
        "authors": authors,
        "year": work.get("publication_year"),
        "abstract": reconstruct_abstract(work.get("abstract_inverted_index")) or "Not available",
        "doi": doi,
        "landing_page_url": oa.get("landing_page_url") or primary.get("landing_page_url") or doi,
        "is_open_access": bool((work.get("open_access") or {}).get("is_oa")),
        "oa_pdf_url": pdf_url,
        "cited_by_count": work.get("cited_by_count"),
        # Filled in later; never claim a PDF is available until a download has been verified.
        "pdf_status": "not_attempted",
        "pdf_path": None,
        "processing_status": "metadata_only",
    }


def dedupe(papers: list) -> list:
    seen_ids, seen_titles, out = set(), set(), []
    for p in papers:
        key_id = p.get("openalex_id")
        key_title = _norm_title(p["title"])
        key_doi = (p.get("doi") or "").lower()
        if key_id in seen_ids or key_title in seen_titles or (key_doi and key_doi in seen_ids):
            continue
        seen_ids.add(key_id)
        seen_titles.add(key_title)
        if key_doi:
            seen_ids.add(key_doi)
        out.append(p)
    return out


def search_papers(question: str, max_papers: int = 8, session=None, pdf_only_preferred: bool = True) -> list:
    """Query OpenAlex. Prefers papers with an open-access PDF and an abstract, but fills up
    with others so the user always gets ~5-10 results. Raises PaperSearchError on API failure."""
    if not question or not question.strip():
        raise PaperSearchError("Research question is empty.")
    max_papers = max(1, min(int(max_papers), 10))
    http = session or requests
    params = {
        "search": question,
        "per-page": 40,
        "select": ",".join(
            ["id", "doi", "title", "display_name", "publication_year", "authorships", "abstract_inverted_index",
             "open_access", "best_oa_location", "primary_location", "locations", "cited_by_count"]
        ),
    }
    if os.getenv("OPENALEX_MAILTO"):
        params["mailto"] = os.getenv("OPENALEX_MAILTO")
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.getenv("OPENALEX_API_KEY")
    last_err = None
    data = None
    for attempt in range(3):
        try:
            r = http.get(OPENALEX_URL, params=params, headers={"User-Agent": UA}, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"OpenAlex returned HTTP {r.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            break
        except (requests.RequestException, ValueError) as exc:
            last_err = str(exc)
            time.sleep(1.0 * (attempt + 1))
    if data is None:
        raise PaperSearchError(f"OpenAlex request failed: {last_err}")
    papers = [p for p in (parse_work(w) for w in data.get("results", [])) if p]
    papers = dedupe(papers)
    if pdf_only_preferred:
        papers.sort(key=lambda p: (not bool(p["oa_pdf_url"]), p["abstract"] == "Not available"))
    return papers[:max_papers]


def save_papers(papers: list, path: Path = None) -> Path:
    path = Path(path or config.PAPERS_JSON)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_papers(path: Path = None) -> list:
    path = Path(path or config.PAPERS_JSON)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _safe_name(paper: dict) -> str:
    oid = (paper.get("openalex_id") or paper["title"]).rsplit("/", 1)[-1]
    return re.sub(r"[^A-Za-z0-9_-]", "_", oid)[:60]


def download_pdf(paper: dict, dest_dir: Path = None, session=None) -> dict:
    """Try to download the open-access PDF. Updates and returns the paper record.
    pdf_status is one of: downloaded, no_open_pdf, failed (with pdf_error)."""
    dest_dir = Path(dest_dir or config.PAPERS_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = paper.get("oa_pdf_url")
    if not url:
        paper["pdf_status"], paper["pdf_path"] = "no_open_pdf", None
        return paper
    http = session or requests
    try:
        r = http.get(url, headers={"User-Agent": UA}, timeout=60, allow_redirects=True)
        r.raise_for_status()
        content = r.content
        if not content[:1024].lstrip().startswith(b"%PDF"):
            paper.update(pdf_status="failed", pdf_path=None, pdf_error="URL did not return a PDF (likely a landing page or paywall).")
            return paper
        path = dest_dir / f"{_safe_name(paper)}.pdf"
        path.write_bytes(content)
        paper.update(pdf_status="downloaded", pdf_path=str(path), pdf_error=None)
    except requests.RequestException as exc:
        paper.update(pdf_status="failed", pdf_path=None, pdf_error=str(exc)[:200])
    return paper


def download_all(papers: list, dest_dir: Path = None) -> list:
    for p in papers:
        download_pdf(p, dest_dir)
    return papers
