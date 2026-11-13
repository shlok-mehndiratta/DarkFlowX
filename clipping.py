"""
Sensor Clipping (Saturation) corruption module for DarkFlow-X.
Scales linear intensities such that a targeted fraction p of pixels reaches 1.0 (saturation clipping).
"""
from typing import Dict, Tuple, Union, Optional
import numpy as np
from corruption.linearize import srgb_to_linear, linear_to_srgb


CLIPPING_TARGETS = {
    "S0": 0.0,
    "S1": 0.05,    # 5% clipped
    "S2": 0.15,    # 15% clipped
    "S3": 0.30,    # 30% clipped
    "S4": 0.50     # 50% clipped
}


def compute_clipping_gain(img_linear: np.ndarray, target_fraction: float) -> float:
    """
    Computes scale gain = 1 / quantile(max_rgb(x), 1 - p).
    Hitting this quantile ensures exactly fraction p of pixels saturate at >= 1.0.
    """
    if target_fraction <= 0.0:
        return 1.0
    # Max intensity across color channels per pixel
    max_rgb = np.max(img_linear, axis=-1)
    q_val = float(np.quantile(max_rgb, 1.0 - target_fraction))
    if q_val < 1e-6:
        return 1.0
    return 1.0 / q_val


def apply_clipping(
    img: np.ndarray,
    level: str,
    gamma: float = 2.2,
    return_linear: bool = False
) -> np.ndarray:
    """
    Applies clipping corruption to a single image.
    """
    if level not in CLIPPING_TARGETS:
        raise ValueError(f"Invalid severity level '{level}'. Must be one of {list(CLIPPING_TARGETS.keys())}")

    p = CLIPPING_TARGETS[level]
    x_lin = srgb_to_linear(img, gamma=gamma)
    if level == "S0" or p <= 0.0:
        if return_linear:
            return x_lin
        return linear_to_srgb(x_lin, gamma=gamma, to_uint8=(img.dtype == np.uint8))

    gain = compute_clipping_gain(x_lin, p)
    x_clipped = np.clip(gain * x_lin, 0.0, 1.0)

    if return_linear:
        return x_clipped
    return linear_to_srgb(x_clipped, gamma=gamma, to_uint8=(img.dtype == np.uint8))


def apply_clipping_pair(
    img1: np.ndarray,
    img2: np.ndarray,
    level: str,
    gamma: float = 2.2,
    return_linear: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies clipping corruption to a frame pair with consistent joint exposure gain.
    """
    if level not in CLIPPING_TARGETS:
        raise ValueError(f"Invalid severity level '{level}'. Must be one of {list(CLIPPING_TARGETS.keys())}")

    p = CLIPPING_TARGETS[level]
    x1_lin = srgb_to_linear(img1, gamma=gamma)
    x2_lin = srgb_to_linear(img2, gamma=gamma)

    if level == "S0" or p <= 0.0:
        out1 = x1_lin if return_linear else linear_to_srgb(x1_lin, gamma=gamma, to_uint8=(img1.dtype == np.uint8))
        out2 = x2_lin if return_linear else linear_to_srgb(x2_lin, gamma=gamma, to_uint8=(img2.dtype == np.uint8))
        return out1, out2

    # Compute shared gain from frame 1
    gain = compute_clipping_gain(x1_lin, p)
    y1_lin = np.clip(gain * x1_lin, 0.0, 1.0)
    y2_lin = np.clip(gain * x2_lin, 0.0, 1.0)

    if return_linear:
        return y1_lin, y2_lin
    out1 = linear_to_srgb(y1_lin, gamma=gamma, to_uint8=(img1.dtype == np.uint8))
    out2 = linear_to_srgb(y2_lin, gamma=gamma, to_uint8=(img2.dtype == np.uint8))
    return out1, out2
