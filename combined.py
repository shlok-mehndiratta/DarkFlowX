"""
Physics-based Combined corruption module for DarkFlow-X.
Applies corruptions in strict physical optical order:
Linearize -> Exposure attenuation & Glare -> Sensor Shot/Read Noise -> Auto-Gain -> Sensor Clipping -> De-linearize.
"""
from typing import Optional, Tuple
import numpy as np

from corruption.linearize import srgb_to_linear, linear_to_srgb
from corruption.darkness import LIGHT_FACTORS
from corruption.glare import GLARE_CONFIG, generate_glare_map
from corruption.clipping import CLIPPING_TARGETS, compute_clipping_gain


def apply_combined_pair(
    img1: np.ndarray,
    img2: np.ndarray,
    level: str,
    flow_gt: Optional[np.ndarray] = None,
    rng1: Optional[np.random.Generator] = None,
    rng2: Optional[np.random.Generator] = None,
    pair_rng: Optional[np.random.Generator] = None,
    K: float = 4000.0,
    sigma_r: float = 3.0,
    auto_gain: bool = True,
    motion: str = "scene_attached",
    gamma: float = 2.2,
    return_linear: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies the full combined degradation pipeline to a pair of frames.
    """
    if level == "S0":
        x1_lin = srgb_to_linear(img1, gamma=gamma)
        x2_lin = srgb_to_linear(img2, gamma=gamma)
        if return_linear:
            return x1_lin, x2_lin
        out1 = linear_to_srgb(x1_lin, gamma=gamma, to_uint8=(img1.dtype == np.uint8))
        out2 = linear_to_srgb(x2_lin, gamma=gamma, to_uint8=(img2.dtype == np.uint8))
        return out1, out2

    if rng1 is None:
        rng1 = np.random.default_rng()
    if rng2 is None:
        rng2 = np.random.default_rng()
    if pair_rng is None:
        pair_rng = np.random.default_rng()

    H, W = img1.shape[:2]
    r = LIGHT_FACTORS[level]
    glare_conf = GLARE_CONFIG[level]
    num_glare = glare_conf["sources"]
    peak_glare = glare_conf["peak"]
    halo_sigma_px = glare_conf["halo_sigma"] * float(W)
    core_sigma_px = 0.005 * float(W)
    target_clip = CLIPPING_TARGETS[level]

    # 1. Linearize
    x1_lin = srgb_to_linear(img1, gamma=gamma)
    x2_lin = srgb_to_linear(img2, gamma=gamma)

    # 2. Exposure & Glare (optical, before sensor)
    # Sample glare source locations
    c_xs = pair_rng.uniform(0.1 * W, 0.9 * W, size=num_glare)
    c_ys = pair_rng.uniform(0.1 * H, 0.9 * H, size=num_glare)
    sources1 = list(zip(c_xs, c_ys))
    sources2 = []
    for cx, cy in sources1:
        if motion == "scene_attached" and flow_gt is not None:
            ix = int(np.clip(np.round(cx), 0, W - 1))
            iy = int(np.clip(np.round(cy), 0, H - 1))
            if flow_gt.ndim == 3 and flow_gt.shape[0] == 2:
                u, v = flow_gt[0, iy, ix], flow_gt[1, iy, ix]
            elif flow_gt.ndim == 3 and flow_gt.shape[2] == 2:
                u, v = flow_gt[iy, ix, 0], flow_gt[iy, ix, 1]
            else:
                u, v = 0.0, 0.0
            sources2.append((cx + u, cy + v))
        else:
            sources2.append((cx, cy))

    g1_map = generate_glare_map((H, W), sources1, peak_glare, halo_sigma_px, core_sigma_px)
    g2_map = generate_glare_map((H, W), sources2, peak_glare, halo_sigma_px, core_sigma_px)

    opt1 = np.maximum(0.0, r * x1_lin + g1_map)
    opt2 = np.maximum(0.0, r * x2_lin + g2_map)

    # 3. Sensor: Poisson shot noise + Gaussian read noise
    # Sample independent noise per frame
    y1 = rng1.poisson(np.maximum(0.0, K * opt1)).astype(np.float32)
    y1 += rng1.normal(0.0, sigma_r, size=opt1.shape).astype(np.float32)

    y2 = rng2.poisson(np.maximum(0.0, K * opt2)).astype(np.float32)
    y2 += rng2.normal(0.0, sigma_r, size=opt2.shape).astype(np.float32)

    # 4. Auto-gain
    if auto_gain:
        y1_g = y1 / (r * K)
        y2_g = y2 / (r * K)
    else:
        y1_g = y1 / K
        y2_g = y2 / K

    # 5. Additional clipping if target_clip > 0
    if target_clip > 0:
        gain = compute_clipping_gain(np.clip(y1_g, 0.0, None), target_clip)
        y1_g = y1_g * gain
        y2_g = y2_g * gain

    # Hard sensor clipping [0, 1]
    y1_clip = np.clip(y1_g, 0.0, 1.0)
    y2_clip = np.clip(y2_g, 0.0, 1.0)

    if return_linear:
        return y1_clip, y2_clip

    out1 = linear_to_srgb(y1_clip, gamma=gamma, to_uint8=(img1.dtype == np.uint8))
    out2 = linear_to_srgb(y2_clip, gamma=gamma, to_uint8=(img2.dtype == np.uint8))
    return out1, out2
