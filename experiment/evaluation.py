"""Metric calculation (scikit-learn), inference timing, comparison tables and charts.

Purpose: every number reported by the project is computed here by Python from real
predictions. The LLM only reads these numbers; it never produces them.

Inference timing protocol (documented in the output JSON): batch size 1, CPU, torch
threads fixed as reported, 10 warm-up runs, then N timed runs over test images cycled in
order. Two numbers: 'model_ms' (forward pass only) and 'pipeline_ms' (image enhancement, if
enabled, plus normalisation plus forward pass), because enhancement itself costs time.
"""
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from experiment.image_enhancement import enhance
from experiment.preprocessing import to_tensor_array


def compute_metrics(y_true, y_pred, class_names: list) -> dict:
    labels = list(range(len(class_names)))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "per_class": {
            class_names[i]: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sc[i])} for i in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


@torch.no_grad()
def measure_inference_time(model, degraded_images: np.ndarray, enhancement: dict = None, warmup: int = 10, runs: int = 100, num_threads: int = 1) -> dict:
    """Batch-size-1 CPU timing on degraded (pre-enhancement) test images."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    model = model.to("cpu").eval()
    n = len(degraded_images)
    params = {}
    use_enh = bool(enhancement and enhancement.get("enabled"))
    if use_enh:
        params = {k: v for k, v in enhancement.items() if k not in ("enabled", "technique")}
    technique = (enhancement or {}).get("technique", "clahe")

    def prep(img):
        if use_enh:
            img = enhance(img, technique, **params)
        return torch.from_numpy(to_tensor_array(img)).unsqueeze(0)

    for i in range(warmup):
        model(prep(degraded_images[i % n]))
    model_t, pipe_t = [], []
    for i in range(runs):
        img = degraded_images[i % n]
        t0 = time.perf_counter()
        x = prep(img)
        t1 = time.perf_counter()
        model(x)
        t2 = time.perf_counter()
        pipe_t.append((t2 - t0) * 1000)
        model_t.append((t2 - t1) * 1000)
    torch.set_num_threads(prev_threads)
    return {
        "model_ms_mean": float(np.mean(model_t)), "model_ms_std": float(np.std(model_t)),
        "pipeline_ms_mean": float(np.mean(pipe_t)), "pipeline_ms_std": float(np.std(pipe_t)),
        "protocol": {"device": "cpu", "batch_size": 1, "warmup_runs": warmup, "timed_runs": runs, "torch_threads": num_threads},
    }


def comparison_table(results: dict):
    import pandas as pd

    rows = []
    for key, label in (("experiment_A", "A: Baseline (no enhancement)"), ("experiment_B", "B: Proposed (enhancement)")):
        m = results[key]["metrics"]
        t = results[key]["inference_time"]
        rows.append({
            "experiment": label, "accuracy": m["accuracy"], "precision_macro": m["precision_macro"], "recall_macro": m["recall_macro"],
            "f1_macro": m["f1_macro"], "inference_model_ms": t["model_ms_mean"], "inference_pipeline_ms": t["pipeline_ms_mean"],
        })
    df = pd.DataFrame(rows)
    delta = {"experiment": "B - A (difference)"}
    for c in df.columns[1:]:
        delta[c] = df[c].iloc[1] - df[c].iloc[0]
    return pd.concat([df, pd.DataFrame([delta])], ignore_index=True)


def make_charts(results: dict, out_dir) -> dict:
    """Save accuracy, PRF, inference-time charts and one confusion matrix per experiment. Returns {name: path}."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A, B = results["experiment_A"], results["experiment_B"]
    colors = ["#6c8ebf", "#d79b00"]
    paths = {}

    fig, ax = plt.subplots(figsize=(4, 4))
    vals = [A["metrics"]["accuracy"], B["metrics"]["accuracy"]]
    bars = ax.bar(["A: Baseline", "B: Enhanced"], vals, color=colors)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Test accuracy"); ax.set_title("Accuracy")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
    fig.tight_layout(); paths["accuracy"] = str(out / "chart_accuracy.png"); fig.savefig(paths["accuracy"], dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    names = ["precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(3)
    for i, (e, lab) in enumerate(((A, "A: Baseline"), (B, "B: Enhanced"))):
        ax.bar(x + (i - 0.5) * 0.35, [e["metrics"][n] for n in names], 0.35, label=lab, color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels(["Precision", "Recall", "F1"]); ax.set_ylim(0, 1.05); ax.legend(); ax.set_title("Macro precision / recall / F1")
    fig.tight_layout(); paths["prf"] = str(out / "chart_prf.png"); fig.savefig(paths["prf"], dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (e, lab) in enumerate(((A, "A: Baseline"), (B, "B: Enhanced"))):
        t = e["inference_time"]
        ax.bar([0 + (i - 0.5) * 0.35, 1 + (i - 0.5) * 0.35], [t["model_ms_mean"], t["pipeline_ms_mean"]], 0.35, label=lab, color=colors[i])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Model forward only", "Full pipeline (incl. enhancement)"]); ax.set_ylabel("ms per image (batch 1, CPU)"); ax.legend(); ax.set_title("Inference time")
    fig.tight_layout(); paths["inference_time"] = str(out / "chart_inference_time.png"); fig.savefig(paths["inference_time"], dpi=130); plt.close(fig)

    for key, tag in (("experiment_A", "A"), ("experiment_B", "B")):
        cm = np.array(results[key]["metrics"]["confusion_matrix"])
        names = results["class_names"]
        fig, ax = plt.subplots(figsize=(5.5, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
        short = [n.split("___")[-1][:14] for n in names]
        ax.set_xticklabels(short, rotation=45, ha="right"); ax.set_yticklabels(short)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix - Experiment {tag}")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout(); paths[f"confusion_{tag}"] = str(out / f"confusion_matrix_{tag}.png"); fig.savefig(paths[f"confusion_{tag}"], dpi=130); plt.close(fig)
    return paths
