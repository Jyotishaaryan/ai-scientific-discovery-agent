"""AI Result Critic.

Purpose: let the LLM *interpret* metrics that Python already computed. It receives the real
numbers plus facts computed here (deltas, per-class differences, train/val gaps), is told
not to alter or invent numbers, and its output is clearly labelled as interpretation.
Without a Groq key, a rule-based summary of the same facts is returned instead (labelled).
"""
import json

import config
from agents import llm_client

SYSTEM = (
    "You are a rigorous, sceptical ML result critic. Interpret ONLY the supplied measured results. Do not change, recompute or invent any number; "
    "quote numbers exactly as given. If the results do not support the hypothesis, say so plainly. Mention that a single seed and a small test set "
    "limit conclusions. Return one JSON object with keys: improved_accuracy, improved_precision_recall_f1, inference_time_change, "
    "consistent_across_classes, overfitting_signs, limitations (list), hypothesis_supported (one of yes|no|inconclusive), hypothesis_assessment, "
    "next_experiment (object: question, change_to_make, why), summary. Each of the first five is a short string answer."
)


def derive_facts(results: dict, hypothesis: dict = None) -> dict:
    """Facts computed in Python (not by the LLM) that the critic must reason from."""
    A, B = results["experiment_A"], results["experiment_B"]
    mA, mB = A["metrics"], B["metrics"]
    d = {k: mB[k] - mA[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}
    per_class = {}
    for c in results["class_names"]:
        per_class[c] = {"f1_A": mA["per_class"][c]["f1"], "f1_B": mB["per_class"][c]["f1"], "f1_delta": mB["per_class"][c]["f1"] - mA["per_class"][c]["f1"]}
    better = sum(1 for v in per_class.values() if v["f1_delta"] > 0)
    worse = sum(1 for v in per_class.values() if v["f1_delta"] < 0)
    n_test = sum(r["support"] for r in mA["per_class"].values())

    def gap(e):
        h = e["training"]["history"][-1]
        best = e["training"]["history"][e["training"]["best_epoch"] - 1]
        return {"final_train_acc": h["train_acc"], "final_val_acc": h["val_acc"], "best_epoch": e["training"]["best_epoch"],
                "best_val_acc": best["val_acc"], "train_minus_val_acc": h["train_acc"] - h["val_acc"]}

    tA, tB = A["inference_time"], B["inference_time"]
    return {
        "test_set_size": n_test, "deltas_B_minus_A": d, "per_class": per_class, "classes_improved": better, "classes_worse": worse,
        "inference_ms": {"model_A": tA["model_ms_mean"], "model_B": tB["model_ms_mean"], "pipeline_A": tA["pipeline_ms_mean"], "pipeline_B": tB["pipeline_ms_mean"]},
        "one_test_error_equals_accuracy_change_of": 1 / n_test if n_test else None,
        "overfitting_A": gap(A), "overfitting_B": gap(B), "seed": results["plan"]["training"]["seed"], "epochs": results["plan"]["training"]["epochs"],
    }


def rule_based_summary(facts: dict) -> dict:
    d = facts["deltas_B_minus_A"]
    step = facts["one_test_error_equals_accuracy_change_of"] or 0
    verdict = "inconclusive" if abs(d["accuracy"]) < 2 * step else ("yes" if d["accuracy"] > 0 else "no")
    return {
        "label": "Rule-based summary computed from the measured metrics (no LLM used).",
        "improved_accuracy": f"Accuracy changed by {d['accuracy']:+.4f} (B minus A).",
        "improved_precision_recall_f1": f"Macro precision {d['precision_macro']:+.4f}, recall {d['recall_macro']:+.4f}, F1 {d['f1_macro']:+.4f}.",
        "inference_time_change": f"Full pipeline time changed from {facts['inference_ms']['pipeline_A']:.2f} ms to {facts['inference_ms']['pipeline_B']:.2f} ms per image.",
        "consistent_across_classes": f"F1 improved in {facts['classes_improved']} and dropped in {facts['classes_worse']} of {len(facts['per_class'])} classes.",
        "overfitting_signs": f"Train minus validation accuracy: A {facts['overfitting_A']['train_minus_val_acc']:+.3f}, B {facts['overfitting_B']['train_minus_val_acc']:+.3f}.",
        "limitations": ["Single seed", "Small test set", "One dataset, one model, one enhancement technique"],
        "hypothesis_supported": verdict,
        "hypothesis_assessment": "Differences smaller than about two test-set errors are treated as inconclusive." if verdict == "inconclusive" else "Based on accuracy difference only; see limitations.",
        "next_experiment": {"question": "Does the effect hold across several random seeds?", "change_to_make": "Repeat both experiments with 3-5 seeds and compare mean and spread.", "why": "A single run cannot separate a real effect from random variation."},
        "summary": "Generated without an LLM. Add GROQ_API_KEY and GROQ_MODEL for a fuller interpretation.",
    }


def interpret_results(results: dict, hypothesis: dict = None, use_llm: bool = True) -> dict:
    facts = derive_facts(results, hypothesis)
    out = {"measured_facts": facts}
    if use_llm:
        user = json.dumps({"hypothesis": hypothesis, "measured_facts": facts,
                           "metrics_A": {k: v for k, v in results["experiment_A"]["metrics"].items() if k != "confusion_matrix"},
                           "metrics_B": {k: v for k, v in results["experiment_B"]["metrics"].items() if k != "confusion_matrix"}}, indent=1)
        try:
            raw = llm_client.chat_json(SYSTEM, user, max_tokens=2500)
            out["interpretation"] = {"label": "AI-generated interpretation of measured results. Numbers come from Python, not the AI.", **raw}
            out["source"] = "llm"
        except llm_client.LLMError as exc:
            out["interpretation"] = rule_based_summary(facts)
            out["source"] = "rule_based"
            out["llm_error"] = str(exc)
    else:
        out["interpretation"] = rule_based_summary(facts)
        out["source"] = "rule_based"
    config.ensure_dirs()
    config.INTERPRETATION_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
