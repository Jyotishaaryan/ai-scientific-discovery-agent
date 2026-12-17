"""Cross-paper comparison and potential research-gap detection.

Purpose: compare the analysed papers (approaches, datasets, models, enhancement techniques,
limitations), then ask the LLM for a *potential* gap that must cite real paper ids from the
analysed set. The output is explicitly labelled an AI-generated suggestion with uncertainty,
never a claim of novelty.
"""
import json

import config
from agents import llm_client

SYSTEM = (
    "You compare analysed scientific papers and propose a POTENTIAL research gap relevant to the research question. "
    "Rules: use only the supplied paper analyses; every statement must cite supporting paper_ids from the list; "
    "do not claim guaranteed novelty and do not claim nobody has studied the topic; state uncertainty and insufficient evidence plainly. "
    "Return one JSON object with keys: common_approaches (list of strings), common_datasets (list), frequent_models (list), "
    "image_enhancement_techniques (list), reported_limitations (list), limited_evidence_areas (list), unexplored_combinations (list), "
    "potential_gap: {statement, supporting_paper_ids (list), why_evidence_is_limited, uncertainty, confidence: one of low|medium}. "
    "Use \"Not found\" where the analyses do not say."
)


def compact(analyses: list) -> list:
    keep = ["research_problem", "dataset", "model_or_algorithm", "image_preprocessing", "evaluation_metrics", "reported_results", "limitations", "future_research"]
    out = []
    for a in analyses:
        if a.get("status") != "analyzed":
            continue
        out.append({"paper_id": a["paper_id"], "title": a["title"], "year": a.get("year"), "evidence_source": a.get("evidence_source"),
                    **{k: a.get(k, "Not found") for k in keep}})
    return out


def validate_gap(raw: dict, valid_ids: set, titles: dict) -> dict:
    gap = raw.get("potential_gap") if isinstance(raw.get("potential_gap"), dict) else {}
    cited = [i for i in (gap.get("supporting_paper_ids") or []) if i in valid_ids]
    dropped = [i for i in (gap.get("supporting_paper_ids") or []) if i not in valid_ids]
    warnings = []
    if not cited:
        warnings.append("The model cited no valid supporting papers; treat this gap as unsupported.")
    if dropped:
        warnings.append(f"Removed {len(dropped)} citation(s) that do not match any analysed paper.")
    lists = {k: [str(x) for x in raw.get(k, [])] if isinstance(raw.get(k), list) else [] for k in
             ["common_approaches", "common_datasets", "frequent_models", "image_enhancement_techniques", "reported_limitations",
              "limited_evidence_areas", "unexplored_combinations"]}
    return {
        "label": "AI-generated suggestion based on the analysed papers. Not an experimentally verified result and not a claim of novelty.",
        **lists,
        "potential_gap": {
            "statement": str(gap.get("statement", "Not found")),
            "supporting_papers": [{"paper_id": i, "title": titles[i]} for i in cited],
            "why_evidence_is_limited": str(gap.get("why_evidence_is_limited", "Not found")),
            "uncertainty": str(gap.get("uncertainty", "Not found")),
            "confidence": gap.get("confidence") if gap.get("confidence") in ("low", "medium") else "low",
        },
        "warnings": warnings,
    }


def detect_gap(analyses: list, question: str = None) -> dict:
    comp = compact(analyses)
    if len(comp) < 2:
        raise llm_client.LLMError("Need at least 2 analysed papers to compare. Run paper analysis first.")
    user = f"Research question: {question or config.RESEARCH_QUESTION}\n\nPAPER ANALYSES:\n{json.dumps(comp, indent=1)[:15000]}"
    raw = llm_client.chat_json(SYSTEM, user, max_tokens=3000)
    res = validate_gap(raw, {c["paper_id"] for c in comp}, {c["paper_id"]: c["title"] for c in comp})
    res["n_papers_compared"] = len(comp)
    res["n_full_text"] = sum(1 for c in comp if c["evidence_source"] == "full_text_passages")
    config.ensure_dirs()
    config.GAP_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
