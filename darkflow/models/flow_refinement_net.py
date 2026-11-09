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


class FlowRefinementNet(nn.Module):
    """
    Main DarkFlow-X flow refinement network.

    Inputs:
        F_sea          : [B, 2, H, W]
        Gradient       : [B, 1, H, W]
        Localised Norm : [B, 1, H, W]
        M_obs_pred     : [B, 1, H, W]

    Concatenated input:
        [B, 5, H, W]

    Output:
        F_pred : [B, 2, H, W]
    """

    def __init__(
        self,
        in_channels: int = 5,
        base_channels: int = 64,
        out_channels: int = 2,
    ):
        super().__init__()

        if in_channels != 5:
            raise ValueError(
                f"DarkFlow-X expects 5 input channels, got {in_channels}"
            )

        if out_channels != 2:
            raise ValueError(
                f"Optical flow must have 2 output channels (u, v), "
                f"got {out_channels}"
            )

        self.encoder = nn.Sequential(
            ConvBlock(in_channels, base_channels),
            ConvBlock(base_channels, base_channels),
            ConvBlock(base_channels, base_channels * 2),
            ConvBlock(base_channels * 2, base_channels * 2),
            ConvBlock(base_channels * 2, base_channels),
        )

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
                out_channels,
                kernel_size=1,
            ),
        )

    def forward(
        self,
        f_sea: torch.Tensor,
        gradient: torch.Tensor,
        localised_norm: torch.Tensor,
        m_obs_pred: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict corrected optical flow.

        Args:
            f_sea:
                [B, 2, H, W]

            gradient:
                [B, 1, H, W]

            localised_norm:
                [B, 1, H, W]

            m_obs_pred:
                [B, 1, H, W]

        Returns:
            [B, 2, H, W]
        """

        tensors = {
            "F_sea": f_sea,
            "Gradient": gradient,
            "Localised Norm": localised_norm,
            "M_obs_pred": m_obs_pred,
        }

        batch_size = None
        spatial_size = None

        for name, tensor in tensors.items():

            if tensor.ndim != 4:
                raise ValueError(
                    f"{name} must have shape [B,C,H,W], "
                    f"got {tuple(tensor.shape)}"
                )

            if batch_size is None:
                batch_size = tensor.shape[0]
                spatial_size = tensor.shape[-2:]
            else:
                if tensor.shape[0] != batch_size:
                    raise ValueError(
                        f"Batch-size mismatch for {name}: "
                        f"expected {batch_size}, got {tensor.shape[0]}"
                    )

                if tensor.shape[-2:] != spatial_size:
                    raise ValueError(
                        f"Spatial-size mismatch for {name}: "
                        f"expected {spatial_size}, "
                        f"got {tensor.shape[-2:]}"
                    )

        if f_sea.shape[1] != 2:
            raise ValueError(
                f"F_sea must have 2 channels, got {f_sea.shape[1]}"
            )

        for name, tensor in (
            ("Gradient", gradient),
            ("Localised Norm", localised_norm),
            ("M_obs_pred", m_obs_pred),
        ):
            if tensor.shape[1] != 1:
                raise ValueError(
                    f"{name} must have 1 channel, got {tensor.shape[1]}"
                )

        x = torch.cat(
            [
                f_sea,
                gradient,
                localised_norm,
                m_obs_pred,
            ],
            dim=1,
        )

        if x.shape[1] != 5:
            raise RuntimeError(
                f"Internal channel-count error: expected 5, got {x.shape[1]}"
            )

        features = self.encoder(x)
        flow = self.head(features)

        return flow
