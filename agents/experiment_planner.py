"""Experiment planning: a validated JSON configuration, never LLM-written code.

Purpose: produce exactly two experiment configurations (A baseline, B proposed) that a
predefined runner executes. The LLM may only suggest values for whitelisted parameters;
every value is validated against allowed ranges, and anything invalid is rejected or
replaced by the documented default.
"""
import copy
import json

import config
from agents import llm_client
from experiment.image_enhancement import SUPPORTED as ENH_TECHNIQUES
from experiment.preprocessing import DEFAULT_DEGRADATION

DEFAULT_CLASSES = ["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___healthy"]


class PlanError(ValueError):
    pass


def default_plan(question: str = None) -> dict:
    return {
        "research_question": question or config.RESEARCH_QUESTION,
        "dataset": {
            "name": "PlantVillage",
            "root": "data/dataset",
            "classes": list(DEFAULT_CLASSES),
            "max_images_per_class": 300,
            "val_fraction": 0.15,
            "test_fraction": 0.20,
        },
        "degradation": copy.deepcopy(DEFAULT_DEGRADATION),
        "enhancement": {"technique": "clahe", "clip_limit": 2.0, "tile_grid": 8},
        "training": {
            "model": "mobilenet_v3_small", "pretrained": True, "freeze_backbone": True,
            "epochs": 5, "batch_size": 32, "lr": 0.001, "weight_decay": 0.0001, "img_size": 224, "seed": 42,
        },
        "evaluation": {"inference_warmup_runs": 10, "inference_timed_runs": 100, "torch_threads": 1},
        "experiments": [
            {"id": "A", "name": "Baseline", "model": "MobileNetV3", "input": "degraded images", "enhancement_enabled": False},
            {"id": "B", "name": "Proposed method", "model": "MobileNetV3", "input": "same degraded images after enhancement", "enhancement_enabled": True},
        ],
        "notes": "Experiments A and B share the dataset split, class distribution, architecture, training settings, evaluation protocol and seed.",
    }


def _num(v, name, lo, hi, typ=float):
    try:
        x = typ(v)
    except (TypeError, ValueError):
        raise PlanError(f"{name} must be a number")
    if not lo <= x <= hi:
        raise PlanError(f"{name}={x} is outside the allowed range [{lo}, {hi}]")
    return x


def _range(v, name, lo, hi):
    if not (isinstance(v, (list, tuple)) and len(v) == 2):
        raise PlanError(f"{name} must be [min, max]")
    a, b = _num(v[0], name, lo, hi), _num(v[1], name, lo, hi)
    if a > b:
        raise PlanError(f"{name} min must be <= max")
    return [a, b]


def validate_plan(plan: dict) -> dict:
    """Return a cleaned copy of the plan or raise PlanError. Unknown keys are dropped."""
    if not isinstance(plan, dict):
        raise PlanError("Plan must be a JSON object")
    base = default_plan()
    out = copy.deepcopy(base)
    out["research_question"] = config.RESEARCH_QUESTION
    d = plan.get("dataset", {})
    if d.get("name", "PlantVillage") != "PlantVillage":
        raise PlanError("Only the PlantVillage dataset is supported in this MVP")
    classes = d.get("classes", out["dataset"]["classes"])
    if not isinstance(classes, list) or not 3 <= len(classes) <= 5 or len(set(classes)) != len(classes):
        raise PlanError("dataset.classes must list 3-5 distinct class names")
    out["dataset"]["classes"] = [str(c) for c in classes]
    out["dataset"]["root"] = str(d.get("root", out["dataset"]["root"]))
    out["dataset"]["max_images_per_class"] = _num(d.get("max_images_per_class", 300), "max_images_per_class", 30, 2000, int)
    out["dataset"]["val_fraction"] = _num(d.get("val_fraction", 0.15), "val_fraction", 0.05, 0.3)
    out["dataset"]["test_fraction"] = _num(d.get("test_fraction", 0.20), "test_fraction", 0.1, 0.4)
    if out["dataset"]["val_fraction"] + out["dataset"]["test_fraction"] > 0.6:
        raise PlanError("val_fraction + test_fraction must be <= 0.6")
    g = plan.get("degradation", {})
    out["degradation"] = {
        "contrast_range": _range(g.get("contrast_range", base["degradation"]["contrast_range"]), "contrast_range", 0.2, 1.0),
        "brightness_shift_range": _range(g.get("brightness_shift_range", base["degradation"]["brightness_shift_range"]), "brightness_shift_range", -80, 40),
        "blur_sigma_range": _range(g.get("blur_sigma_range", base["degradation"]["blur_sigma_range"]), "blur_sigma_range", 0, 5),
        "noise_std_range": _range(g.get("noise_std_range", base["degradation"]["noise_std_range"]), "noise_std_range", 0, 40),
    }
    e = plan.get("enhancement", {})
    tech = e.get("technique", "clahe")
    if tech not in ENH_TECHNIQUES:
        raise PlanError(f"enhancement.technique must be one of {ENH_TECHNIQUES}")
    enh = {"technique": tech}
    if tech == "clahe":
        enh["clip_limit"] = _num(e.get("clip_limit", 2.0), "clip_limit", 0.5, 10)
        enh["tile_grid"] = _num(e.get("tile_grid", 8), "tile_grid", 2, 16, int)
    elif tech == "gamma":
        enh["gamma"] = _num(e.get("gamma", 0.7), "gamma", 0.2, 3.0)
    out["enhancement"] = enh
    t = plan.get("training", {})
    out["training"] = {
        "model": "mobilenet_v3_small",
        "pretrained": bool(t.get("pretrained", True)),
        "freeze_backbone": bool(t.get("freeze_backbone", True)),
        "epochs": _num(t.get("epochs", 5), "epochs", 1, 50, int),
        "batch_size": _num(t.get("batch_size", 32), "batch_size", 4, 256, int),
        "lr": _num(t.get("lr", 0.001), "lr", 1e-6, 0.1),
        "weight_decay": _num(t.get("weight_decay", 1e-4), "weight_decay", 0, 0.1),
        "img_size": _num(t.get("img_size", 224), "img_size", 64, 320, int),
        "seed": _num(t.get("seed", 42), "seed", 0, 2**31 - 1, int),
    }
    ev = plan.get("evaluation", {})
    out["evaluation"] = {
        "inference_warmup_runs": _num(ev.get("inference_warmup_runs", 10), "inference_warmup_runs", 1, 100, int),
        "inference_timed_runs": _num(ev.get("inference_timed_runs", 100), "inference_timed_runs", 10, 1000, int),
        "torch_threads": _num(ev.get("torch_threads", 1), "torch_threads", 1, 16, int),
    }
    exps = plan.get("experiments")
    if exps is not None:
        ids = [x.get("id") for x in exps] if isinstance(exps, list) else None
        if ids != ["A", "B"]:
            raise PlanError("Exactly two experiments (A and B) are allowed")
        if exps[0].get("enhancement_enabled") is not False or exps[1].get("enhancement_enabled") is not True:
            raise PlanError("Experiment A must have enhancement disabled and B enabled")
    out["notes"] = base["notes"]
    return out


def plan_with_llm(hypothesis: dict, gap: dict, available_classes: list = None) -> dict:
    """Ask the LLM to propose parameter values within the whitelist. The result is validated;
    on any failure the validated default plan is returned together with a warning."""
    sys_p = ("You plan a small ML experiment. You only choose parameter VALUES for a fixed JSON schema; you never write code. "
             "Return one JSON object with optional keys: dataset{classes,max_images_per_class}, degradation{contrast_range,brightness_shift_range,blur_sigma_range,noise_std_range}, "
             "enhancement{technique in [clahe,gamma,hist_eq],clip_limit,tile_grid}, training{epochs,batch_size,lr,seed}, rationale (string). "
             "Keep the plan small enough to train on a laptop CPU. Do not invent results.")
    user = json.dumps({"hypothesis": hypothesis, "research_gap": gap.get("potential_gap"), "available_classes_in_dataset": available_classes,
                       "defaults": default_plan()}, indent=2)[:9000]
    warning = None
    try:
        proposal = llm_client.chat_json(sys_p, user)
        rationale = proposal.pop("rationale", "")
        plan = validate_plan(proposal)
        plan["llm_rationale"] = rationale
        plan["source"] = "llm_proposal_validated"
    except (llm_client.LLMError, PlanError) as exc:
        plan = default_plan()
        plan["source"] = "default"
        warning = f"LLM proposal not used ({exc}). Using the default validated plan."
    plan["warning"] = warning
    return plan


def save_plan(plan: dict, path=None):
    path = path or config.PLAN_JSON
    config.ensure_dirs()
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return path


def load_plan(path=None) -> dict:
    path = path or config.PLAN_JSON
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
