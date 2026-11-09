from __future__ import annotations

import torch
import torch.nn.functional as F


def _sobel_kernels(device, dtype):
    kernel_x = torch.tensor(
        [
            [-1.0, 0.0, 1.0],
            [-2.0, 0.0, 2.0],
            [-1.0, 0.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)

    kernel_y = torch.tensor(
        [
            [-1.0, -2.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)

    return kernel_x, kernel_y


def gradient_magnitude(image: torch.Tensor) -> torch.Tensor:
    """
    Compute grayscale Sobel gradient magnitude.

    Parameters
    ----------
    image:
        [C, H, W] or [B, C, H, W], expected in [0, 1].

    Returns
    -------
    torch.Tensor
        [1, H, W] or [B, 1, H, W].
    """
    squeeze = False

    if image.ndim == 3:
        image = image.unsqueeze(0)
        squeeze = True

    if image.ndim != 4:
        raise ValueError(
            f"Expected [C,H,W] or [B,C,H,W], got {image.shape}"
        )

    if image.shape[1] == 3:
        gray = (
            0.299 * image[:, 0:1]
            + 0.587 * image[:, 1:2]
            + 0.114 * image[:, 2:3]
        )
    elif image.shape[1] == 1:
        gray = image
    else:
        raise ValueError(
            f"Expected 1 or 3 channels, got {image.shape[1]}"
        )

    kernel_x, kernel_y = _sobel_kernels(
        gray.device,
        gray.dtype,
    )

    grad_x = F.conv2d(
        gray,
        kernel_x,
        padding=1,
    )

    grad_y = F.conv2d(
        gray,
        kernel_y,
        padding=1,
    )

    magnitude = torch.sqrt(
        grad_x.square() + grad_y.square() + 1e-8
    )

    return magnitude.squeeze(0) if squeeze else magnitude
