"""Image enhancement techniques (configurable; CLAHE is the default).

Purpose: the 'proposed method' applies enhancement to already-degraded images. Every
technique here is per-image and parameter-only, so nothing is fitted on data and there is
no train/test leakage.
"""
import cv2
import numpy as np

SUPPORTED = ("clahe", "gamma", "hist_eq")


def clahe_enhance(img_rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE on the lightness channel of LAB so colours (important for disease) are preserved."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)


def gamma_enhance(img_rgb: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    table = ((np.arange(256) / 255.0) ** float(gamma) * 255).astype("uint8")
    return cv2.LUT(img_rgb, table)


def hist_eq_enhance(img_rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


def enhance(img_rgb: np.ndarray, technique: str = "clahe", **params) -> np.ndarray:
    """img_rgb: HxWx3 uint8 RGB. Returns an enhanced uint8 RGB image of the same size."""
    if img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("enhance() expects an HxWx3 uint8 RGB array")
    if technique == "clahe":
        return clahe_enhance(img_rgb, params.get("clip_limit", 2.0), params.get("tile_grid", 8))
    if technique == "gamma":
        return gamma_enhance(img_rgb, params.get("gamma", 0.7))
    if technique == "hist_eq":
        return hist_eq_enhance(img_rgb)
    raise ValueError(f"Unsupported enhancement technique '{technique}'. Supported: {SUPPORTED}")
