"""PlantVillage loading, class selection and stratified splitting.

Purpose: find the dataset on disk (folder-per-class layout), select 3-5 classes, split
stratified into train/val/test with a fixed seed, and build in-memory tensors for each
experiment configuration. Enhancement is applied per image after degradation, so nothing
depends on the test set.
"""
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from experiment.image_enhancement import enhance
from experiment.preprocessing import degrade, image_seed, load_resized, to_tensor_array

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


class DatasetError(RuntimeError):
    pass


def find_class_root(root) -> Path:
    """Locate the folder whose subfolders are the class folders (handles color/, PlantVillage/ nesting)."""
    root = Path(root)
    if not root.exists():
        raise DatasetError(
            f"Dataset folder not found: {root}\nDownload PlantVillage and place class folders there (see README, 'PlantVillage dataset')."
        )

    def class_dirs(d):
        return [c for c in d.iterdir() if c.is_dir() and any(f.suffix.lower() in IMG_EXT for f in c.iterdir() if f.is_file())]

    queue = [root]
    for _ in range(4):
        nxt = []
        for d in queue:
            if len(class_dirs(d)) >= 2:
                return d
            nxt.extend(c for c in d.iterdir() if c.is_dir())
        # Kaggle PlantVillage ships color/, grayscale/ and segmented/ versions: always prefer the colour images,
        # and make the order the same on every operating system.
        queue = sorted(nxt, key=lambda c: (c.name.lower() in ("grayscale", "segmented"), c.name.lower() != "color", c.name.lower()))
    raise DatasetError(f"No class folders with images found under {root}. Expected layout: {root}/<ClassName>/*.jpg")


def list_classes(root) -> dict:
    base = find_class_root(root)
    return {c.name: sorted(f for f in c.iterdir() if f.suffix.lower() in IMG_EXT) for c in sorted(base.iterdir()) if c.is_dir()}


def select_samples(root, classes: list, max_images_per_class: int, seed: int):
    """Return (paths, labels, class_names) for the chosen classes, subsampled reproducibly."""
    if not 3 <= len(classes) <= 5:
        raise DatasetError(f"Choose between 3 and 5 classes (got {len(classes)}).")
    available = list_classes(root)
    missing = [c for c in classes if c not in available]
    if missing:
        raise DatasetError(f"Classes not found in dataset: {missing}. Available classes: {sorted(available)}")
    rng = np.random.default_rng(seed)
    paths, labels = [], []
    for li, c in enumerate(classes):
        files = available[c]
        if len(files) < 20:
            raise DatasetError(f"Class '{c}' has only {len(files)} images; need at least 20.")
        idx = rng.permutation(len(files))[: int(max_images_per_class)]
        for i in sorted(idx):
            paths.append(str(files[i]))
            labels.append(li)
    return paths, np.array(labels), list(classes)


def stratified_split(paths, labels, val_frac: float, test_frac: float, seed: int) -> dict:
    """Stratified train/val/test split by index. Same seed => identical split for both experiments."""
    idx = np.arange(len(paths))
    trainval, test = train_test_split(idx, test_size=test_frac, stratify=labels, random_state=seed)
    train, val = train_test_split(trainval, test_size=val_frac / (1 - test_frac), stratify=labels[trainval], random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def build_images(paths, img_size: int, seed: int, degradation: dict, enhancement: dict = None) -> np.ndarray:
    """Load -> degrade (reproducible) -> optionally enhance. Returns uint8 N x H x W x 3."""
    out = np.zeros((len(paths), img_size, img_size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        try:
            img = load_resized(p, img_size)
        except Exception as exc:
            raise DatasetError(f"Could not read image {p}: {exc}") from exc
        img = degrade(img, image_seed(seed, p), degradation)
        if enhancement and enhancement.get("enabled"):
            params = {k: v for k, v in enhancement.items() if k not in ("enabled", "technique")}
            img = enhance(img, enhancement.get("technique", "clahe"), **params)
        out[i] = img
    return out


class ArrayDataset(Dataset):
    """In-memory dataset of uint8 images. Training split may use a seeded horizontal flip (same for A and B)."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = False, seed: int = 0):
        self.images, self.labels, self.train = images, np.asarray(labels), train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.train and self.rng.random() < 0.5:
            img = img[:, ::-1]
        return torch.from_numpy(to_tensor_array(np.ascontiguousarray(img))), int(self.labels[i])
