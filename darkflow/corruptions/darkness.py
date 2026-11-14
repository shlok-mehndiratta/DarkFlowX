
"""
Extreme darkness corruption module for DarkFlow-X.
Simulates photon starvation (shot noise) and sensor electronics read noise
under optical light attenuation factors r in {1, 1/4, 1/16, 1/64, 1/256}.
"""
from typing import Optional
import numpy as np
from .linearize import srgb_to_linear, linear_to_srgb


LIGHT_FACTORS = {
    "S0": 1.0,
    "S1": 0.25,         # 1/4
    "S2": 0.0625,       # 1/16
    "S3": 0.015625,     # 1/64
    "S4": 0.00390625    # 1/256
}


def apply_darkness(
    img: np.ndarray,
    level: str,
    rng: Optional[np.random.Generator] = None,
    K: float = 4000.0,
    sigma_r: float = 3.0,
    auto_gain: bool = True,
    gamma: float = 2.2,
    return_linear: bool = False
) -> np.ndarray:

    if level not in LIGHT_FACTORS:
        raise ValueError(f"Invalid severity level '{level}'. Must be one of {list(LIGHT_FACTORS.keys())}")

    r = LIGHT_FACTORS[level]
    x_linear = srgb_to_linear(img, gamma=gamma)

    # S0 represents clean identity
    if level == "S0":
        if return_linear:
            return x_linear
        return linear_to_srgb(x_linear, gamma=gamma, to_uint8=(img.dtype == np.uint8))

    if rng is None:
        rng = np.random.default_rng()

    # Optical attenuation before sensor
    x_prime = np.maximum(0.0, r * x_linear)

    # Sensor photon electrons (Poisson) + read noise (Gaussian)
    lambda_photons = np.maximum(0.0, K * x_prime)
    y_electrons = rng.poisson(lambda_photons).astype(np.float32)
    y_electrons += rng.normal(loc=0.0, scale=sigma_r, size=x_prime.shape).astype(np.float32)

    # Digital gain
    if auto_gain:
        y_prime = y_electrons / (r * K)
    else:
        y_prime = y_electrons / K

    if return_linear:
        return np.clip(y_prime, 0.0, 1.0)

    return linear_to_srgb(y_prime, gamma=gamma, to_uint8=(img.dtype == np.uint8))
