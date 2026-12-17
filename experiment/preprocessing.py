"""Reproducible image degradation and tensor preprocessing.

Purpose: simulate poor field-capture conditions (low light, blur, sensor noise) with a
documented pipeline. The degradation of each image depends only on (seed, file path), so
Experiment A and B see exactly the same degraded pixels.

Degradation pipeline (applied in this order, parameters sampled per image):
  1. Brightness/contrast reduction:  out = alpha * img + beta,  alpha ~ U(contrast_range), beta ~ U(brightness_shift_range)
  2. Gaussian blur with sigma ~ U(blur_sigma_range)
  3. Additive Gaussian noise with std ~ U(noise_std_range) (in 0-255 units)
"""
import zlib

import cv2
import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype="float32")

DEFAULT_DEGRADATION = {
    "contrast_range": [0.45, 0.75],
    "brightness_shift_range": [-40, -10],
    "blur_sigma_range": [0.5, 2.0],
    "noise_std_range": [5, 20],
}


def load_resized(path, size: int) -> np.ndarray:
    """Load an image as RGB uint8 resized to size x size."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def image_seed(seed: int, path) -> int:
    """Stable per-image seed (independent of ordering / splits)."""
    return (int(seed) * 1_000_003 + zlib.crc32(str(path).replace("\\", "/").split("/")[-1].encode())) % (2**32)


def degrade(img: np.ndarray, seed: int, params: dict = None) -> np.ndarray:
    p = {**DEFAULT_DEGRADATION, **(params or {})}
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(*p["contrast_range"])
    beta = rng.uniform(*p["brightness_shift_range"])
    sigma = rng.uniform(*p["blur_sigma_range"])
    noise_std = rng.uniform(*p["noise_std_range"])
    out = img.astype("float32") * alpha + beta
    out = np.clip(out, 0, 255).astype("uint8")
    if sigma > 0.1:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(sigma))
    noise = rng.normal(0.0, noise_std, out.shape).astype("float32")
    return np.clip(out.astype("float32") + noise, 0, 255).astype("uint8")


def to_tensor_array(img: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 -> float32 3xHxW normalized with ImageNet statistics (as MobileNetV3 expects)."""
    x = (img.astype("float32") / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))
