"""
Middlebury .flo file reader and writer for optical flow.
Standard format used by Sintel, KITTI, and RAFT.
"""
import os
import numpy as np

TAG_FLOAT = 202021.25  # 'PIEH' in ASCII


def read_flow(filepath: str) -> np.ndarray:
    """
    Reads a Middlebury .flo file into a numpy array of shape (H, W, 2).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Flow file not found: {filepath}")

    with open(filepath, 'rb') as f:
        tag = np.fromfile(f, np.float32, count=1)[0]
        if tag != TAG_FLOAT:
            raise ValueError(f"Invalid .flo header tag: {tag} (expected {TAG_FLOAT})")
        width = int(np.fromfile(f, np.int32, count=1)[0])
        height = int(np.fromfile(f, np.int32, count=1)[0])
        data = np.fromfile(f, np.float32, count=2 * width * height)
        flow = np.resize(data, (height, width, 2))
        return flow


def write_flow(filepath: str, flow: np.ndarray):
    """
    Writes a numpy array (H, W, 2) to Middlebury .flo format.
    """
    H, W = flow.shape[:2]
    with open(filepath, 'wb') as f:
        np.array([TAG_FLOAT], dtype=np.float32).tofile(f)
        np.array([W, H], dtype=np.int32).tofile(f)
        flow.astype(np.float32).tofile(f)
