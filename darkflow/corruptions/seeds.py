"""
Deterministic seed generation for DarkFlow-X.
Uses SHA-256 with NumPy's PCG64 (never Python's built-in hash()).
"""
import hashlib
import numpy as np


def get_generator(
    dataset: str,
    scene: str,
    frame_id: str,
    family: str,
    level: str,
    engine_version: str = "v1.0"
) -> np.random.Generator:
    """
    Returns a deterministic NumPy PCG64 random generator for a specific frame.
    Key format: '{dataset}/{scene}/{frame}/{family}/{level}/{engine_version}'
    """
    key = f"{dataset}/{scene}/{frame_id}/{family}/{level}/{engine_version}"
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.Generator(np.random.PCG64(seed))


def get_pair_generator(
    dataset: str,
    scene: str,
    frame1_id: str,
    frame2_id: str,
    family: str,
    level: str,
    engine_version: str = "v1.0"
) -> np.random.Generator:
    """
    Returns a deterministic generator shared across a pair of frames.
    Used for pair-level parameters (e.g. glare source positions, clipping gain).
    """
    key = f"{dataset}/{scene}/{frame1_id}_{frame2_id}/{family}/{level}/{engine_version}"
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return np.random.Generator(np.random.PCG64(seed))
