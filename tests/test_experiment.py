import numpy as np
import pytest
from PIL import Image

from agents.experiment_planner import default_plan
from experiment import dataset_loader as dl
from experiment import evaluation as ev
from experiment.image_enhancement import enhance
from experiment.preprocessing import degrade, image_seed, to_tensor_array
from experiment.runner import ApprovalError, run_experiments


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory):
    """Tiny synthetic 'PlantVillage-like' folder-per-class dataset. Used only to test code paths."""
    root = tmp_path_factory.mktemp("pv") / "PlantVillage"
    rng = np.random.default_rng(0)
    for ci, name in enumerate(["Tomato___A", "Tomato___B", "Tomato___C"]):
        (root / name).mkdir(parents=True)
        for i in range(30):
            base = np.zeros((48, 48, 3), dtype=np.uint8)
            base[..., ci] = 150 + rng.integers(0, 60, (48, 48))
            Image.fromarray(base).save(root / name / f"{i:03d}.jpg")
    return root.parent


def test_degradation_is_reproducible_and_changes_image():
    img = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    s = image_seed(42, "/x/a.jpg")
    assert np.array_equal(degrade(img, s), degrade(img, s))
    assert not np.array_equal(degrade(img, s), degrade(img, image_seed(42, "/x/b.jpg")))
    assert not np.array_equal(degrade(img, s), img)
    assert image_seed(42, "/x/a.jpg") == image_seed(42, "/other/dir/a.jpg")  # depends on file name only


def test_enhancement_techniques():
    img = (np.random.default_rng(2).integers(40, 90, (64, 64, 3))).astype(np.uint8)
    for t in ("clahe", "gamma", "hist_eq"):
        out = enhance(img, t)
        assert out.shape == img.shape and out.dtype == np.uint8
    assert enhance(img, "clahe").std() > img.std()  # contrast actually increased
    with pytest.raises(ValueError):
        enhance(img, "magic")
    with pytest.raises(ValueError):
        enhance(img.astype("float32"))


def test_tensor_normalisation_shape():
    assert to_tensor_array(np.zeros((32, 32, 3), np.uint8)).shape == (3, 32, 32)


def test_dataset_errors(tmp_path, synthetic_root):
    with pytest.raises(dl.DatasetError, match="not found"):
        dl.find_class_root(tmp_path / "missing")
    with pytest.raises(dl.DatasetError, match="No class folders"):
        dl.find_class_root(tmp_path)
    with pytest.raises(dl.DatasetError, match="Classes not found"):
        dl.select_samples(synthetic_root, ["Tomato___A", "Tomato___B", "Nope"], 10, 0)
    with pytest.raises(dl.DatasetError, match="between 3 and 5"):
        dl.select_samples(synthetic_root, ["Tomato___A", "Tomato___B"], 10, 0)


def test_stratified_split_no_leakage_and_stable(synthetic_root):
    paths, labels, names = dl.select_samples(synthetic_root, ["Tomato___A", "Tomato___B", "Tomato___C"], 30, 7)
    s1 = dl.stratified_split(paths, labels, 0.15, 0.2, 7)
    s2 = dl.stratified_split(paths, labels, 0.15, 0.2, 7)
    assert all(np.array_equal(s1[k], s2[k]) for k in s1)
    tr, va, te = (set(s1[k]) for k in ("train", "val", "test"))
    assert not (tr & va or tr & te or va & te) and len(tr | va | te) == len(paths)
    for k in s1:
        assert len(set(labels[s1[k]])) == 3  # every class in every split


def test_metrics_match_hand_calculation():
    m = ev.compute_metrics([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["recall_macro"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert m["precision_macro"] == pytest.approx((0.5 + 2 / 3 + 1.0) / 3)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_runner_requires_approval_and_valid_plan(synthetic_root, tmp_path):
    with pytest.raises(ApprovalError):
        run_experiments(default_plan(), approved=False, results_dir=tmp_path)
    with pytest.raises(ApprovalError):
        run_experiments(default_plan(), approved="yes", results_dir=tmp_path)
    bad = default_plan(); bad["training"]["epochs"] = 0
    with pytest.raises(ValueError):
        run_experiments(bad, approved=True, results_dir=tmp_path)


def test_runner_missing_dataset(tmp_path):
    plan = default_plan(); plan["dataset"]["root"] = str(tmp_path / "nothing")
    with pytest.raises(dl.DatasetError):
        run_experiments(plan, approved=True, results_dir=tmp_path)


def test_runner_end_to_end_synthetic(synthetic_root, tmp_path):
    """Full A/B run on a tiny synthetic dataset with randomly initialised MobileNetV3 (no downloads)."""
    plan = default_plan()
    plan["dataset"].update(root=str(synthetic_root), classes=["Tomato___A", "Tomato___B", "Tomato___C"], max_images_per_class=30)
    plan["training"].update(pretrained=False, freeze_backbone=False, epochs=2, batch_size=8, img_size=64)
    plan["evaluation"].update(inference_timed_runs=10, inference_warmup_runs=2)
    res = run_experiments(plan, approved=True, results_dir=tmp_path)
    for tag in "AB":
        m = res[f"experiment_{tag}"]["metrics"]
        assert 0 <= m["accuracy"] <= 1 and len(res[f"experiment_{tag}"]["training"]["history"]) == 2
    assert res["experiment_A"]["enhancement_enabled"] is False and res["experiment_B"]["enhancement_enabled"] is True
    for f in ("experiment_results.json", "experiment_results.csv", "chart_accuracy.png", "chart_prf.png", "chart_inference_time.png",
              "confusion_matrix_A.png", "confusion_matrix_B.png"):
        assert (tmp_path / f).exists(), f


def test_find_class_root_prefers_color_folder(tmp_path):
    """Kaggle PlantVillage has color/, grayscale/ and segmented/ copies: the colour one must win."""
    from PIL import Image
    from experiment.dataset_loader import find_class_root

    for version in ("segmented", "grayscale", "color"):
        for cls in ("A___x", "B___y"):
            d = tmp_path / "plantvillage dataset" / version / cls
            d.mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(d / "1.jpg")
    assert find_class_root(tmp_path).name == "color"
