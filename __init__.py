"""
DarkFlow-X Physics-based Corruption Engine.
Provides deterministic, seed-based corruption pipelines across 4 families:
- 'darkness'
- 'glare'
- 'clipping'
- 'combined'
and 5 severity levels: S0 (clean identity) through S4 (extreme degradation).
"""
from typing import Optional, Tuple
import numpy as np

from corruption.seeds import get_generator, get_pair_generator
from corruption.darkness import apply_darkness, LIGHT_FACTORS
from corruption.glare import apply_glare_pair, GLARE_CONFIG
from corruption.clipping import apply_clipping_pair, CLIPPING_TARGETS
from corruption.combined import apply_combined_pair


SUPPORTED_FAMILIES = ("darkness", "glare", "clipping", "combined")
SUPPORTED_LEVELS = ("S0", "S1", "S2", "S3", "S4")


def apply_corruption(
    img1: np.ndarray,
    img2: np.ndarray,
    family: str,
    level: str,
    dataset: str = "MPI-Sintel",
    scene: str = "default_scene",
    frame1_id: str = "frame_0001",
    frame2_id: str = "frame_0002",
    flow_gt: Optional[np.ndarray] = None,
    engine_version: str = "v1.0",
    gamma: float = 2.2,
    motion: str = "scene_attached"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies deterministic corruption to a frame pair (img1, img2).

    Parameters:
        img1, img2: np.ndarray (H, W, 3), uint8 [0, 255] or float [0, 1]
        family: 'darkness', 'glare', 'clipping', or 'combined'
        level: 'S0', 'S1', 'S2', 'S3', 'S4'
        dataset, scene, frame1_id, frame2_id: identifiers used for deterministic SHA-256 seeding
        flow_gt: optional ground-truth optical flow (2, H, W) or (H, W, 2) for scene-attached glare
        engine_version: version tag for cache/manifest tracking
        gamma: display gamma (default 2.2)
        motion: 'scene_attached' or 'camera_fixed'

    Returns:
        (corrupted_img1, corrupted_img2) with same dtype and range as input
    """
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unknown family '{family}'. Supported: {SUPPORTED_FAMILIES}")
    if level not in SUPPORTED_LEVELS:
        raise ValueError(f"Unknown level '{level}'. Supported: {SUPPORTED_LEVELS}")

    if level == "S0":
        return img1.copy(), img2.copy()

    # Deterministic generators
    pair_rng = get_pair_generator(dataset, scene, frame1_id, frame2_id, family, level, engine_version)
    rng1 = get_generator(dataset, scene, frame1_id, family, level, engine_version)
    rng2 = get_generator(dataset, scene, frame2_id, family, level, engine_version)

    if family == "darkness":
        out1 = apply_darkness(img1, level=level, rng=rng1, gamma=gamma)
        out2 = apply_darkness(img2, level=level, rng=rng2, gamma=gamma)
        return out1, out2

    elif family == "glare":
        return apply_glare_pair(
            img1, img2,
            level=level,
            flow_gt=flow_gt,
            pair_rng=pair_rng,
            motion=motion,
            gamma=gamma
        )

    elif family == "clipping":
        return apply_clipping_pair(img1, img2, level=level, gamma=gamma)

    elif family == "combined":
        return apply_combined_pair(
            img1, img2,
            level=level,
            flow_gt=flow_gt,
            rng1=rng1,
            rng2=rng2,
            pair_rng=pair_rng,
            motion=motion,
            gamma=gamma
        )

    raise RuntimeError("Unreachable state in apply_corruption")
