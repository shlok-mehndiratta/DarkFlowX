from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Basic convolutional block:
        Conv2d -> BatchNorm -> ReLU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
    ):
        super().__init__()

        padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ObservabilityNet(nn.Module):
    """
    Auxiliary CNN for predicting the observability map.

    Input:
        [B, 2, H, W]
        Channel 0: Gradient
        Channel 1: Localised Norm

    Output:
        [B, 1, H, W]
        M_obs_pred in [0, 1]
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            ConvBlock(in_channels, base_channels),
            ConvBlock(base_channels, base_channels),
            ConvBlock(base_channels, base_channels * 2),
            ConvBlock(base_channels * 2, base_channels * 2),
        )

        self.head = nn.Sequential(
            nn.Conv2d(
                base_channels * 2,
                base_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                base_channels,
                1,
                kernel_size=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a probability-like observability map.

        Args:
            x: [B, 2, H, W]

        Returns:
            [B, 1, H, W] with values in [0, 1].
        """

        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input [B,C,H,W], got {tuple(x.shape)}"
            )

        if x.shape[1] != 2:
            raise ValueError(
                f"Expected 2 input channels "
                f"(Gradient + Localised Norm), got {x.shape[1]}"
            )

        features = self.encoder(x)
        logits = self.head(features)

        return torch.sigmoid(logits)
