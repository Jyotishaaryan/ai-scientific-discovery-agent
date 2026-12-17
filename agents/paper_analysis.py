"""Groq-based structured analysis of each paper, grounded in retrieved passages.

Purpose: for every paper, retrieve the most relevant ACTUAL passages from the FAISS index
(RAG), ask the LLM to fill a fixed schema using only that evidence, then verify that every
cited passage id exists. Missing information is "Not found". Papers without an extractable
PDF are analysed from their abstract only, and are labelled that way.
"""
import json
import re

import config
from agents import llm_client

FIELDS = ["research_problem", "dataset", "number_of_classes", "model_or_algorithm", "image_preprocessing",
          "experimental_methodology", "evaluation_metrics", "reported_results", "limitations", "future_research"]
NOT_FOUND = "Not found"

QUERIES = [
    "research problem and objective of the study",
    "dataset used, number of classes and images",
    "model architecture or algorithm proposed",
    "image preprocessing, enhancement, augmentation, contrast, noise, blur",
    "experimental setup, training and evaluation methodology, metrics",
    "reported results accuracy precision recall F1",
    "limitations of the study and future work",
]

SYSTEM = (
    "You are a careful scientific reading assistant. Use ONLY the passages provided. "
    "Do not use outside knowledge and do not guess. If a field is not stated in the passages, write exactly \"Not found\". "
    "Return one JSON object with keys: " + ", ".join(FIELDS) + ", and evidence. "
    "Each field is a short string. 'evidence' is a list of objects {\"field\": <field name>, \"passage_id\": <id from the passages>, \"quote\": <short exact quote from that passage>}. "
    "Never invent numbers."
)


def gather_evidence(vs, paper: dict, per_query: int = 2) -> list:
    seen, passages = set(), []
    for q in QUERIES:
        for r in vs.search(q, k=per_query, paper_id=paper["paper_id"]):
            if r["chunk_id"] not in seen:
                seen.add(r["chunk_id"])
                passages.append(r)
    return passages[:12]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def validate_analysis(raw: dict, passages: list, source_kind: str) -> dict:
    """Keep only schema fields, fill gaps with 'Not found', drop evidence pointing to unknown passages."""
    by_id = {p["chunk_id"]: p for p in passages}
    out = {f: (str(raw.get(f)).strip() if raw.get(f) not in (None, "", [], {}) else NOT_FOUND) for f in FIELDS}
    evidence = []
    for e in raw.get("evidence", []) if isinstance(raw.get("evidence"), list) else []:
        if not isinstance(e, dict):
            continue
        p = by_id.get(e.get("passage_id"))
        if not p:
            continue
        quote = str(e.get("quote", ""))[:300]
        evidence.append({"field": e.get("field"), "passage_id": p["chunk_id"], "page": p.get("page"), "quote": quote,
                         "quote_found_in_passage": bool(quote) and _norm(quote) in _norm(p["text"])})
    out["evidence"] = evidence
    out["evidence_source"] = source_kind
    out["passages_used"] = [{"passage_id": p["chunk_id"], "page": p.get("page"), "text": p["text"]} for p in passages]
    if source_kind == "abstract_only":
        out["note"] = "Full text unavailable (no accessible/readable PDF). Extracted from the abstract only; fields may be incomplete."
    return out


def analyze_paper(paper: dict, vs=None) -> dict:
    """Analyse one paper. Raises llm_client.LLMError on LLM problems."""
    passages, kind = [], "abstract_only"
    if vs is not None and paper.get("processing_status") == "indexed":
        passages = gather_evidence(vs, paper)
        if passages:
            kind = "full_text_passages"
    if kind == "abstract_only":
        if paper.get("abstract", "Not available") == "Not available":
            return {"paper_id": paper.get("paper_id"), "title": paper["title"], "status": "skipped",
                    "reason": "No readable full text and no abstract available."}
        passages = [{"chunk_id": f"{paper.get('paper_id', 'paper')}:abstract", "page": None, "text": paper["abstract"]}]
    ctx = "\n\n".join(f"[{p['chunk_id']}] (page {p.get('page')}) {p['text']}" for p in passages)
    user = f"Paper title: {paper['title']}\nYear: {paper.get('year')}\n\nPASSAGES:\n{ctx}"
    raw = llm_client.chat_json(SYSTEM, user[:14000])
    res = validate_analysis(raw, passages, kind)
    res.update({"paper_id": paper.get("paper_id"), "title": paper["title"], "year": paper.get("year"), "doi": paper.get("doi"), "status": "analyzed"})
    return res


def analyze_all(papers: list, vs=None, progress_cb=None) -> list:
    results = []
    for i, p in enumerate(papers):
        if progress_cb:
            progress_cb(f"Analysing paper {i + 1}/{len(papers)}: {p['title'][:60]}")
        try:
            results.append(analyze_paper(p, vs))
        except llm_client.LLMError as exc:
            msg = str(exc)
            if any(k in msg for k in ("not set", "API key", "rejected the model")):
                raise  # configuration problems affect every paper; stop and tell the user
            results.append({"paper_id": p.get("paper_id"), "title": p["title"], "status": "error", "reason": msg})
    return results


def save_analysis(results: list, path=None):
    path = path or config.ANALYSIS_JSON
    config.ensure_dirs()
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_analysis(path=None):
    path = path or config.ANALYSIS_JSON
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
