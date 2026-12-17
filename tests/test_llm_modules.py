"""LLM-dependent modules are tested with a scripted fake model (no network, no key).
These tests verify our validation/grounding logic, NOT the quality of real Groq output."""
import json

import pytest

import config
from agents import experiment_planner as ep
from agents import gap_detection, hypothesis, llm_client, paper_analysis, result_analysis


def test_extract_json_variants():
    assert llm_client.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm_client.extract_json('Here you go: {"a": 2} thanks') == {"a": 2}
    with pytest.raises(llm_client.LLMError):
        llm_client.extract_json("no json")
    with pytest.raises(llm_client.LLMError):
        llm_client.extract_json("")


def test_missing_key_and_model(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert llm_client.llm_status()["ready"] is False
    with pytest.raises(llm_client.LLMError, match="GROQ_API_KEY"):
        llm_client.chat("s", "u")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    with pytest.raises(llm_client.LLMError, match="GROQ_MODEL"):
        llm_client.chat("s", "u")


def test_invalid_model_error_is_readable(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("GROQ_MODEL", "bogus")

    class Boom:
        class chat:
            class completions:
                @staticmethod
                def create(**k):
                    raise Exception("Error code: 404 - The model `bogus` does not exist")

    monkeypatch.setattr(llm_client, "_client", lambda: (Boom, "bogus"))
    with pytest.raises(llm_client.LLMError, match="GROQ_MODEL"):
        llm_client.chat("s", "u")


PASSAGES = [{"chunk_id": "W1:p2:c0", "page": 2, "text": "We used the PlantVillage dataset with 38 classes."}]


def test_validate_analysis_drops_fake_evidence_and_fills_not_found():
    raw = {"dataset": "PlantVillage", "evidence": [
        {"field": "dataset", "passage_id": "W1:p2:c0", "quote": "PlantVillage dataset with 38 classes"},
        {"field": "dataset", "passage_id": "W9:p1:c0", "quote": "invented"},
        {"field": "dataset", "passage_id": "W1:p2:c0", "quote": "text not in passage"}]}
    out = paper_analysis.validate_analysis(raw, PASSAGES, "full_text_passages")
    assert out["dataset"] == "PlantVillage" and out["model_or_algorithm"] == "Not found"
    assert len(out["evidence"]) == 2
    assert out["evidence"][0]["quote_found_in_passage"] is True and out["evidence"][1]["quote_found_in_passage"] is False


def test_analyze_paper_abstract_only_and_skip(monkeypatch):
    monkeypatch.setattr(llm_client, "chat_json", lambda *a, **k: {"research_problem": "x", "evidence": []})
    r = paper_analysis.analyze_paper({"paper_id": "W1", "title": "T", "abstract": "An abstract.", "processing_status": "no_pdf"})
    assert r["evidence_source"] == "abstract_only" and "abstract" in r["note"].lower()
    s = paper_analysis.analyze_paper({"paper_id": "W2", "title": "T", "abstract": "Not available", "processing_status": "no_pdf"})
    assert s["status"] == "skipped"


def test_analyze_all_stops_on_config_error(monkeypatch):
    def boom(*a, **k):
        raise llm_client.LLMError("GROQ_API_KEY is not set.")
    monkeypatch.setattr(llm_client, "chat_json", boom)
    with pytest.raises(llm_client.LLMError):
        paper_analysis.analyze_all([{"paper_id": "W1", "title": "T", "abstract": "a", "processing_status": "no_pdf"}])


def analyses():
    return [{"status": "analyzed", "paper_id": f"W{i}", "title": f"T{i}", "evidence_source": "abstract_only"} for i in (1, 2, 3)]


def test_gap_validation_removes_unknown_citations(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "GAP_JSON", tmp_path / "research_gap.json")
    monkeypatch.setattr(llm_client, "chat_json", lambda *a, **k: {
        "common_datasets": ["PlantVillage"],
        "potential_gap": {"statement": "limited evidence on X", "supporting_paper_ids": ["W1", "W99"], "confidence": "high"}})
    g = gap_detection.detect_gap(analyses())
    assert [p["paper_id"] for p in g["potential_gap"]["supporting_papers"]] == ["W1"]
    assert g["potential_gap"]["confidence"] == "low" and g["warnings"]
    assert "AI-generated" in g["label"]
    assert json.loads((tmp_path / "research_gap.json").read_text())["n_papers_compared"] == 3
    with pytest.raises(llm_client.LLMError):
        gap_detection.detect_gap(analyses()[:1])


def test_hypothesis_flags_missing_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "HYPOTHESIS_JSON", tmp_path / "h.json")
    monkeypatch.setattr(llm_client, "chat_json", lambda *a, **k: {"statement": "S", "independent_variable": "enhancement", "supporting_paper_ids": ["W1", "bad"]})
    gap = {"potential_gap": {"supporting_papers": [{"paper_id": "W1", "title": "T1"}]}}
    h = hypothesis.generate_hypothesis(gap)
    assert h["supporting_papers"] == [{"paper_id": "W1", "title": "T1"}]
    assert "rejection_conditions" in h["missing_fields"] and h["rejection_conditions"] == "Not found"


def test_plan_default_is_valid_and_has_exactly_two_experiments():
    p = ep.validate_plan(ep.default_plan())
    assert [e["id"] for e in p["experiments"]] == ["A", "B"]
    assert p["experiments"][0]["enhancement_enabled"] is False and p["experiments"][1]["enhancement_enabled"] is True


@pytest.mark.parametrize("patch", [
    {"dataset": {"classes": ["a", "b"]}},
    {"dataset": {"name": "CIFAR"}},
    {"training": {"epochs": 9999}},
    {"training": {"lr": "fast"}},
    {"enhancement": {"technique": "os.system('rm -rf /')"}},
    {"experiments": [{"id": "A", "enhancement_enabled": False}]},
    {"experiments": [{"id": "A", "enhancement_enabled": True}, {"id": "B", "enhancement_enabled": True}]},
    {"degradation": {"noise_std_range": [30, 1]}},
])
def test_plan_rejects_invalid(patch):
    with pytest.raises(ep.PlanError):
        ep.validate_plan({**ep.default_plan(), **patch})


def test_plan_with_llm_validates_and_falls_back(monkeypatch):
    monkeypatch.setattr(llm_client, "chat_json", lambda *a, **k: {"training": {"epochs": 3}, "enhancement": {"technique": "clahe", "clip_limit": 3}, "code": "import os", "rationale": "r"})
    p = ep.plan_with_llm({}, {})
    assert p["training"]["epochs"] == 3 and p["enhancement"]["clip_limit"] == 3 and "code" not in p
    monkeypatch.setattr(llm_client, "chat_json", lambda *a, **k: {"training": {"epochs": 10_000}})
    p = ep.plan_with_llm({}, {})
    assert p["source"] == "default" and p["warning"]


def fake_results():
    def exp(acc, ms, best=3):
        pc = {c: {"precision": acc, "recall": acc, "f1": acc, "support": 20} for c in ("c1", "c2", "c3")}
        return {"metrics": {"accuracy": acc, "precision_macro": acc, "recall_macro": acc, "f1_macro": acc, "per_class": pc, "confusion_matrix": [[1]]},
                "inference_time": {"model_ms_mean": ms, "pipeline_ms_mean": ms + 1},
                "training": {"best_epoch": best, "history": [{"epoch": i, "train_acc": 0.9, "val_acc": 0.7, "train_loss": 0.1, "val_loss": 0.5} for i in (1, 2, 3)]}}
    return {"class_names": ["c1", "c2", "c3"], "plan": {"training": {"seed": 1, "epochs": 3}}, "experiment_A": exp(0.80, 4.0), "experiment_B": exp(0.82, 4.1)}


def test_result_facts_and_rule_based_inconclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "INTERPRETATION_JSON", tmp_path / "i.json")
    out = result_analysis.interpret_results(fake_results(), None, use_llm=False)
    assert out["source"] == "rule_based"
    assert out["measured_facts"]["deltas_B_minus_A"]["accuracy"] == pytest.approx(0.02)
    assert out["interpretation"]["hypothesis_supported"] == "inconclusive"  # 0.02 < 2 test errors (2/60)


def test_result_llm_failure_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "INTERPRETATION_JSON", tmp_path / "i.json")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    out = result_analysis.interpret_results(fake_results(), None, use_llm=True)
    assert out["source"] == "rule_based" and "GROQ_API_KEY" in out["llm_error"]
