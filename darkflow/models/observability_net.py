from __future__ import annotations

import torch
import torch.nn as nn


class DilatedResidualBlock(nn.Module):
    """
    Dilated residual block for observability estimation:
        Conv2d(dilation=d) -> BatchNorm -> ReLU -> Conv2d(dilation=d) -> BatchNorm -> (+residual) -> ReLU
    """

    def __init__(
        self,
        channels: int,
        dilation: int = 1,
    ):
        super().__init__()

        self.dilation = dilation

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class ObservabilityNet(nn.Module):
    """
    Auxiliary CNN for predicting the optical flow observability map (DarkFlow-X v2).

    Input:
        [B, in_channels, H, W]
        Channel 0: Gradient magnitude
        Channel 1: Localised Norm

    Output:
        [B, 1, H, W]
        M_obs_pred in [0, 1]

    Key Improvements:
        1. Dilated Residual Blocks: Expands receptive field across dilations [1, 2, 4, 8]
           to allow context from surrounding observable features to inform flat shadow
           and clipped glare regions.
        2. Residual gradient flow: Avoids vanishing gradients during joint optimization.
        3. Stable Sigmoid output: Strictly bounded in [0, 1].
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 32,
    ):
        super().__init__()

        self.in_proj = nn.Sequential(
            nn.Conv2d(
                in_channels,
                base_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )

        # Dilated residual blocks expanding receptive field to ~45 pixels
        self.blocks = nn.ModuleList([
            DilatedResidualBlock(base_channels, dilation=1),
            DilatedResidualBlock(base_channels, dilation=2),
            DilatedResidualBlock(base_channels, dilation=4),
            DilatedResidualBlock(base_channels, dilation=8),
        ])

        self.head = nn.Sequential(
            nn.Conv2d(
                base_channels,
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
        Returns a probability-like observability map in [0, 1].

        Args:
            x: [B, C, H, W]

        Returns:
            [B, 1, H, W] with values in [0, 1].
        """
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input [B,C,H,W], got {tuple(x.shape)}"
            )

        feat = self.in_proj(x)
        for block in self.blocks:
            feat = block(feat)

        logits = self.head(feat)
        return torch.sigmoid(logits)
