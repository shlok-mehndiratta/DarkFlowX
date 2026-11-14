"""
Linearization (gamma unprocessing) and de-linearization routines for DarkFlow-X.
Pipeline per project spec:
Linearize: x = I^{2.2}
De-linearize: I_out = clip(x, 0, 1)^{1/2.2}
"""
import numpy as np


def srgb_to_linear(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Converts sRGB image (float in [0, 1] or uint8 in [0, 255]) to linear intensity [0, 1].
    x = I_sRGB ** 2.2
    """
    if img.dtype == np.uint8:
        img_f = img.astype(np.float32) / 255.0
    else:
        img_f = img.astype(np.float32)
    img_f = np.clip(img_f, 0.0, 1.0)
    return np.power(img_f, gamma)


def linear_to_srgb(img_linear: np.ndarray, gamma: float = 2.2, to_uint8: bool = True) -> np.ndarray:
    """
    Converts linear intensity back to sRGB.
    Clips to [0, 1], re-applies gamma 1/2.2, and quantizes to 8-bit uint8 if to_uint8=True.
    """
    clipped = np.clip(img_linear, 0.0, 1.0)
    srgb = np.power(clipped, 1.0 / gamma)
    if to_uint8:
        return np.round(srgb * 255.0).astype(np.uint8)
    return srgb.astype(np.float32)
