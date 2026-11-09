from __future__ import annotations

import torch
import torch.nn.functional as F


def localised_norm(
    image1: torch.Tensor,
    image2: torch.Tensor,
    kernel_size: int = 7,
) -> torch.Tensor:
    """
    Compute localised temporal difference norm.

    For each pixel:

        D = I2 - I1

        N_local =
            sqrt(mean_{local window}(D^2))

    Parameters
    ----------
    image1, image2:
        [C,H,W] or [B,C,H,W], expected in [0,1].

    kernel_size:
        Size of the local averaging window.

    Returns
    -------
    torch.Tensor
        [1,H,W] or [B,1,H,W].
    """
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(
            "kernel_size must be a positive odd integer"
        )

    squeeze = False

    if image1.ndim == 3:
        image1 = image1.unsqueeze(0)
        image2 = image2.unsqueeze(0)
        squeeze = True

    if image1.shape != image2.shape:
        raise ValueError(
            f"Image shape mismatch: "
            f"{image1.shape} vs {image2.shape}"
        )

    if image1.ndim != 4:
        raise ValueError(
            f"Expected [C,H,W] or [B,C,H,W], got {image1.shape}"
        )

    diff = image2 - image1

    squared = diff.square()

    local_mean = F.avg_pool2d(
        squared,
        kernel_size=kernel_size,
        stride=1,
        padding=kernel_size // 2,
    )

    # Aggregate RGB channels into a scalar local norm.
    local_norm = torch.sqrt(
        local_mean.mean(dim=1, keepdim=True) + 1e-8
    )

    return (
        local_norm.squeeze(0)
        if squeeze
        else local_norm
    )
