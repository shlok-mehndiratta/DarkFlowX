"""
Ground-truth lost-evidence mask computation for DarkFlow-X.
Used for evaluation only (never shown to the model).
Computes:
1. Dark mask: expected SNR < 1.0
2. Clipped mask: saturation >= 0.98
3. Glare mask: glare accounts for > 50% of pixel value
4. Forward correspondence warping: M_lost(x) = M_1(x) | warp(M_2, x + flow_gt)
"""
from typing import Optional, Tuple
import numpy as np
from corruption.linearize import srgb_to_linear
from corruption.darkness import LIGHT_FACTORS
from corruption.glare import GLARE_CONFIG, generate_glare_map


def compute_frame_lost_mask(
    img: np.ndarray,
    level: str,
    family: str,
    glare_map: Optional[np.ndarray] = None,
    K: float = 4000.0,
    sigma_r: float = 3.0,
    gamma: float = 2.2
) -> np.ndarray:
    """
    Computes per-frame binary mask indicating where visual evidence is destroyed.
    Returns: bool ndarray (H, W) where True indicates destroyed evidence.
    """
    H, W = img.shape[:2]
    if level == "S0":
        return np.zeros((H, W), dtype=bool)

    x_lin = srgb_to_linear(img, gamma=gamma)
    r = LIGHT_FACTORS.get(level, 1.0) if family in ("darkness", "combined") else 1.0

    # 1. Dark mask: expected SNR < 1.0
    # Mean signal in electrons across color channels
    sig_electrons = K * r * np.mean(x_lin, axis=-1)
    snr = sig_electrons / np.sqrt(np.maximum(0.0, sig_electrons) + (sigma_r ** 2) + 1e-6)
    dark_mask = (snr < 1.0) if family in ("darkness", "combined") else np.zeros((H, W), dtype=bool)

    # 2. Glare mask: glare accounts for > 50% of intensity
    if glare_map is not None and family in ("glare", "combined"):
        g_mean = np.mean(glare_map, axis=-1)
        total_opt = r * np.mean(x_lin, axis=-1) + g_mean
        glare_mask = (g_mean / (total_opt + 1e-6)) > 0.5
    else:
        glare_mask = np.zeros((H, W), dtype=bool)

    # 3. Clipped mask: any channel saturated >= 0.98
    if glare_map is not None:
        total_lin = r * x_lin + glare_map
    else:
        total_lin = x_lin
    clipped_mask = np.any(total_lin >= 0.98, axis=-1) if family in ("clipping", "glare", "combined") else np.zeros((H, W), dtype=bool)

    return (dark_mask | glare_mask | clipped_mask)


def warp_mask(mask: np.ndarray, flow_gt: np.ndarray) -> np.ndarray:
    """
    Warps a binary mask M2 to frame 1 using forward flow_gt:
    M2_warped(x, y) = M2(x + u, y + v)
    Out of bounds pixels default to False (or occluded).
    """
    H, W = mask.shape[:2]
    ys, xs = np.indices((H, W), dtype=np.float32)

    if flow_gt.ndim == 3 and flow_gt.shape[0] == 2:
        u, v = flow_gt[0], flow_gt[1]
    elif flow_gt.ndim == 3 and flow_gt.shape[2] == 2:
        u, v = flow_gt[:, :, 0], flow_gt[:, :, 1]
    else:
        raise ValueError(f"Unexpected flow_gt shape {flow_gt.shape}")

    x_tgt = np.round(xs + u).astype(np.int32)
    y_tgt = np.round(ys + v).astype(np.int32)

    valid_coords = (x_tgt >= 0) & (x_tgt < W) & (y_tgt >= 0) & (y_tgt < H)

    warped = np.zeros((H, W), dtype=bool)
    warped[valid_coords] = mask[y_tgt[valid_coords], x_tgt[valid_coords]]
    return warped


def compute_pair_lost_evidence_mask(
    img1: np.ndarray,
    img2: np.ndarray,
    flow_gt: np.ndarray,
    level: str,
    family: str,
    glare_map1: Optional[np.ndarray] = None,
    glare_map2: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Computes M_lost(x) = M_1(x) | warp(M_2, x + flow_gt).
    """
    if level == "S0":
        return np.zeros(img1.shape[:2], dtype=bool)

    m1 = compute_frame_lost_mask(img1, level=level, family=family, glare_map=glare_map1)
    m2 = compute_frame_lost_mask(img2, level=level, family=family, glare_map=glare_map2)

    warped_m2 = warp_mask(m2, flow_gt)
    return m1 | warped_m2
