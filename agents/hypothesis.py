"""Hypothesis generation.

Purpose: turn the potential research gap into a measurable, falsifiable hypothesis for the
fixed experiment (MobileNetV3 with vs without enhancement on degraded PlantVillage images).
The hypothesis is a proposal; it becomes evidence only after the experiment is run.
"""
import json

import config
from agents import llm_client

REQUIRED = ["independent_variable", "dependent_variables", "baseline_configuration", "proposed_configuration",
            "expected_outcome", "experimental_method", "rejection_conditions"]

SYSTEM = (
    "You write a testable, falsifiable hypothesis for a fixed experiment: MobileNetV3 trained on degraded PlantVillage images "
    "WITHOUT enhancement (baseline) versus the SAME degraded images WITH image enhancement (proposed). Base it on the research gap "
    "and cite supporting paper ids only from the gap. Return one JSON object with keys: statement, independent_variable, "
    "dependent_variables (list; use accuracy, macro precision, macro recall, macro F1, inference time), baseline_configuration, "
    "proposed_configuration, expected_outcome, experimental_method, rejection_conditions (concrete measurable conditions under which the "
    "hypothesis is rejected, e.g. thresholds on metric differences), supporting_paper_ids (list). Do not state results; none exist yet."
)


def generate_hypothesis(gap: dict, question: str = None) -> dict:
    g = gap.get("potential_gap", {})
    user = json.dumps({"research_question": question or config.RESEARCH_QUESTION, "potential_gap": g,
                       "image_enhancement_techniques_in_papers": gap.get("image_enhancement_techniques", [])}, indent=1)
    raw = llm_client.chat_json(SYSTEM, user)
    valid = {p["paper_id"]: p["title"] for p in g.get("supporting_papers", [])}
    h = {"label": "AI-generated hypothesis. Unverified until the experiment is run.", "statement": str(raw.get("statement", "Not found"))}
    missing = []
    for k in REQUIRED:
        v = raw.get(k)
        if v in (None, "", [], {}):
            missing.append(k)
            v = "Not found"
        h[k] = v
    h["supporting_papers"] = [{"paper_id": i, "title": valid[i]} for i in raw.get("supporting_paper_ids", []) if i in valid]
    h["missing_fields"] = missing
    config.ensure_dirs()
    config.HYPOTHESIS_JSON.write_text(json.dumps(h, indent=2, ensure_ascii=False), encoding="utf-8")
    return h
