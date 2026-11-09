from __future__ import annotations

from pathlib import Path

import numpy as np


def save_flow_npy(flow: np.ndarray, path: str | Path) -> None:
    """
    Save optical flow as float32 NumPy array.

    Expected shape:
        [H, W, 2]
    """
    flow = np.asarray(flow, dtype=np.float32)

    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(
            f"Expected flow shape [H, W, 2], got {flow.shape}"
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, flow)


def load_flow_npy(path: str | Path) -> np.ndarray:
    """Load a cached [H, W, 2] flow array."""
    flow = np.load(path)

    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(
            f"Expected flow shape [H, W, 2], got {flow.shape}"
        )

    return flow.astype(np.float32, copy=False)


def flow_error(flow_pred: np.ndarray, flow_gt: np.ndarray) -> np.ndarray:
    """
    Compute per-pixel endpoint error.

    E(x,y) = ||F_pred(x,y) - F_gt(x,y)||_2

    Returns:
        [H, W] float32 error map.
    """
    if flow_pred.shape != flow_gt.shape:
        raise ValueError(
            f"Shape mismatch: pred={flow_pred.shape}, gt={flow_gt.shape}"
        )

    diff = flow_pred - flow_gt
    error = np.linalg.norm(diff, axis=-1)

    return error.astype(np.float32)


def observability_from_error(
    error: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """
    Convert flow error into continuous observability.

        M_obs = exp(-E^2 / (2*sigma^2))

    Higher values indicate better observability/reliability.
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")

    error = np.asarray(error, dtype=np.float32)

    m_obs = np.exp(
        -(error ** 2) / (2.0 * sigma ** 2)
    )

    return m_obs.astype(np.float32)
