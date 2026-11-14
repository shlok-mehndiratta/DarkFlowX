
"""
Optical glare corruption module for DarkFlow-X.
Simulates lens flare with concentrated core hotspots and diffuse halos,
supporting scene-attached or camera-fixed motion.
"""
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from .linearize import srgb_to_linear, linear_to_srgb


GLARE_CONFIG = {
    "S0": {"sources": 0, "peak": 0.0,  "halo_sigma": 0.0},
    "S1": {"sources": 1, "peak": 2.0,  "halo_sigma": 0.03},
    "S2": {"sources": 2, "peak": 4.0,  "halo_sigma": 0.05},
    "S3": {"sources": 3, "peak": 8.0,  "halo_sigma": 0.08},
    "S4": {"sources": 4, "peak": 16.0, "halo_sigma": 0.12},
}


def generate_glare_map(
    shape: Tuple[int, int],
    source_centers: List[Tuple[float, float]],
    peak_intensity: float,
    halo_sigma_px: float,
    core_sigma_px: float
) -> np.ndarray:

    H, W = shape[:2]
    glare_map = np.zeros((H, W, 1), dtype=np.float32)
    if not source_centers or peak_intensity <= 0:
        return np.repeat(glare_map, 3, axis=2)

    ys, xs = np.ogrid[:H, :W]

    for (cx, cy) in source_centers:
        dist_sq = (xs - cx) ** 2 + (ys - cy) ** 2
        # Halo (wide) + Core (concentrated central hotspot)
        halo = np.exp(-dist_sq / (2.0 * (halo_sigma_px ** 2) + 1e-6))
        core = np.exp(-dist_sq / (2.0 * (core_sigma_px ** 2) + 1e-6))
        glare_map[:, :, 0] += peak_intensity * (0.7 * halo + 0.3 * core).astype(np.float32)

    return np.repeat(glare_map, 3, axis=2)


def apply_glare_pair(
    img1: np.ndarray,
    img2: np.ndarray,
    level: str,
    flow_gt: Optional[np.ndarray] = None,
    pair_rng: Optional[np.random.Generator] = None,
    motion: str = "scene_attached",
    gamma: float = 2.2,
    return_linear: bool = False,
    return_glare_maps: bool = False
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:

    if level not in GLARE_CONFIG:
        raise ValueError(f"Invalid severity level '{level}'. Must be one of {list(GLARE_CONFIG.keys())}")

    conf = GLARE_CONFIG[level]
    num_sources = conf["sources"]
    peak_intensity = conf["peak"]
    halo_sigma_frac = conf["halo_sigma"]

    H, W = img1.shape[:2]
    x1_lin = srgb_to_linear(img1, gamma=gamma)
    x2_lin = srgb_to_linear(img2, gamma=gamma)

    if level == "S0" or num_sources == 0:
        g1_map = np.zeros_like(x1_lin)
        g2_map = np.zeros_like(x2_lin)
        out1 = x1_lin if return_linear else linear_to_srgb(x1_lin, gamma=gamma, to_uint8=(img1.dtype == np.uint8))
        out2 = x2_lin if return_linear else linear_to_srgb(x2_lin, gamma=gamma, to_uint8=(img2.dtype == np.uint8))
        if return_glare_maps:
            return out1, out2, g1_map, g2_map
        return out1, out2

    if pair_rng is None:
        pair_rng = np.random.default_rng()

    halo_sigma_px = halo_sigma_frac * float(W)
    core_sigma_px = 0.005 * float(W)

    # Sample source centers for frame 1
    # Restrict centers slightly inside margins [0.1*W, 0.9*W] and [0.1*H, 0.9*H]
    c_xs = pair_rng.uniform(0.1 * W, 0.9 * W, size=num_sources)
    c_ys = pair_rng.uniform(0.1 * H, 0.9 * H, size=num_sources)
    sources_frame1 = list(zip(c_xs, c_ys))

    sources_frame2 = []
    for cx, cy in sources_frame1:
        if motion == "scene_attached" and flow_gt is not None:
            # flow_gt shape: (2, H, W) or (H, W, 2)
            ix = int(np.clip(np.round(cx), 0, W - 1))
            iy = int(np.clip(np.round(cy), 0, H - 1))
            if flow_gt.ndim == 3 and flow_gt.shape[0] == 2:
                u = flow_gt[0, iy, ix]
                v = flow_gt[1, iy, ix]
            elif flow_gt.ndim == 3 and flow_gt.shape[2] == 2:
                u = flow_gt[iy, ix, 0]
                v = flow_gt[iy, ix, 1]
            else:
                u, v = 0.0, 0.0
            sources_frame2.append((cx + u, cy + v))
        else:
            # camera_fixed or no flow: identical location
            sources_frame2.append((cx, cy))

    g1_map = generate_glare_map((H, W), sources_frame1, peak_intensity, halo_sigma_px, core_sigma_px)
    g2_map = generate_glare_map((H, W), sources_frame2, peak_intensity, halo_sigma_px, core_sigma_px)

    y1_lin = x1_lin + g1_map
    y2_lin = x2_lin + g2_map

    if return_linear:
        out1 = np.clip(y1_lin, 0.0, 1.0)
        out2 = np.clip(y2_lin, 0.0, 1.0)
    else:
        out1 = linear_to_srgb(y1_lin, gamma=gamma, to_uint8=(img1.dtype == np.uint8))
        out2 = linear_to_srgb(y2_lin, gamma=gamma, to_uint8=(img2.dtype == np.uint8))

    if return_glare_maps:
        return out1, out2, g1_map, g2_map
    return out1, out2
