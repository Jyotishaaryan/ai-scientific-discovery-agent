"""Predefined experiment runner: executes exactly Experiment A and Experiment B.

Purpose: load the data once, split it once (stratified, seeded), then train and evaluate
MobileNetV3 on (A) degraded images and (B) the same degraded images after enhancement.
Saves results (JSON + CSV), charts and checkpoints. Requires an explicit approval flag.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
from agents.experiment_planner import PlanError, validate_plan
from experiment import dataset_loader as dl
from experiment import evaluation as ev
from experiment.model import build_model
from experiment.trainer import TrainingError, evaluate_loader, get_device, set_seed, train_model
from torch.utils.data import DataLoader


class ApprovalError(RuntimeError):
    pass


def _resolve_root(root: str) -> Path:
    p = Path(root)
    return p if p.is_absolute() else config.ROOT / p


def run_experiments(plan: dict, approved: bool, results_dir=None, progress_cb=None) -> dict:
    """Run A and B. `approved` must be True (human approval); raises ApprovalError otherwise."""
    if approved is not True:
        raise ApprovalError("Experiments need explicit human approval before they can run.")
    try:
        plan = validate_plan(plan)
    except PlanError as exc:
        raise PlanError(f"Invalid experiment configuration: {exc}") from exc
    results_dir = Path(results_dir or config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    say = progress_cb or (lambda m: None)
    ds, tr = plan["dataset"], plan["training"]
    seed = tr["seed"]
    set_seed(seed)

    say("Selecting samples and creating the stratified split...")
    paths, labels, class_names = dl.select_samples(_resolve_root(ds["root"]), ds["classes"], ds["max_images_per_class"], seed)
    split = dl.stratified_split(paths, labels, ds["val_fraction"], ds["test_fraction"], seed)
    overlap = set(split["train"]) & set(split["test"]) | set(split["train"]) & set(split["val"]) | set(split["val"]) & set(split["test"])
    assert not overlap, "split leakage detected"
    split_counts = {k: {class_names[c]: int((labels[v] == c).sum()) for c in range(len(class_names))} for k, v in split.items()}

    say("Degrading images (reproducible) ...")
    degraded = dl.build_images(paths, tr["img_size"], seed, plan["degradation"], None)
    say("Applying enhancement to the same degraded images ...")
    enh_cfg = {**plan["enhancement"], "enabled": True}
    enhanced = np.stack([__import__("experiment.image_enhancement", fromlist=["enhance"]).enhance(
        im, enh_cfg["technique"], **{k: v for k, v in enh_cfg.items() if k not in ("enabled", "technique")}) for im in degraded])

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": "All metrics below were computed by Python (scikit-learn) from real model predictions on the held-out test split. They are experimentally measured, not AI-generated.",
        "plan": plan, "class_names": class_names, "split_counts": split_counts,
        "device": str(get_device()), "n_images": int(len(paths)),
    }
    for tag, imgs, enabled in (("A", degraded, False), ("B", enhanced, True)):
        say(f"Experiment {tag}: training MobileNetV3 ({'with' if enabled else 'without'} enhancement)...")
        set_seed(seed)
        model = build_model(len(class_names), tr["pretrained"], tr["freeze_backbone"])
        train_ds = dl.ArrayDataset(imgs[split["train"]], labels[split["train"]], train=True, seed=seed)
        val_ds = dl.ArrayDataset(imgs[split["val"]], labels[split["val"]])
        test_ds = dl.ArrayDataset(imgs[split["test"]], labels[split["test"]])
        t0 = time.time()
        try:
            fit = train_model(model, train_ds, val_ds, tr, results_dir / "checkpoints" / f"experiment_{tag}.pt",
                              progress_cb=lambda r, t=tag: say(f"  [{t}] epoch {r['epoch']}: train_acc={r['train_acc']:.3f} val_acc={r['val_acc']:.3f}"))
        except TrainingError:
            raise
        except Exception as exc:
            raise TrainingError(f"Training failed in experiment {tag}: {exc}") from exc
        train_seconds = time.time() - t0
        preds, targets, _ = evaluate_loader(model, DataLoader(test_ds, batch_size=64), get_device())  # test set used once, after model selection on val
        metrics = ev.compute_metrics(targets, preds, class_names)
        say(f"  [{tag}] test accuracy={metrics['accuracy']:.4f}; timing inference...")
        timing = ev.measure_inference_time(
            model, degraded[split["test"]], {**plan["enhancement"], "enabled": enabled},
            plan["evaluation"]["inference_warmup_runs"], plan["evaluation"]["inference_timed_runs"], plan["evaluation"]["torch_threads"])
        out[f"experiment_{tag}"] = {
            "id": tag, "enhancement_enabled": enabled, "training": fit, "train_seconds": train_seconds,
            "metrics": metrics, "inference_time": timing, "checkpoint": str(results_dir / "checkpoints" / f"experiment_{tag}.pt"),
        }
    table = ev.comparison_table(out)
    out["comparison"] = table.to_dict(orient="records")
    out["charts"] = ev.make_charts(out, results_dir)
    (results_dir / config.RESULTS_JSON.name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    table.to_csv(results_dir / config.RESULTS_CSV.name, index=False)
    say("Done. Results saved.")
    return out
