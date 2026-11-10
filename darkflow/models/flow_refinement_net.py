from __future__ import annotations

import torch
import torch.nn as nn


class DilatedResidualBlock(nn.Module):
    """
    Dilated residual block with two 3x3 convolutions:
        Conv2d(dilation=d) -> BatchNorm -> ReLU -> Conv2d(dilation=d) -> BatchNorm -> (+residual) -> ReLU
    Expands receptive field exponentially while preserving full spatial resolution.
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


class FlowRefinementNet(nn.Module):
    """
    Observability-Gated Residual Flow Refinement Network (DarkFlow-X v2).

    Inputs:
        f_sea          : [B, 2, H, W]  Baseline optical flow from SEA-RAFT
        gradient       : [B, 1, H, W]  Image gradient magnitude
        localised_norm : [B, 1, H, W]  Localised feature norm
        m_obs_pred     : [B, 1, H, W]  Predicted observability map in [0, 1]

    Output:
        flow_pred      : [B, 2, H, W]  Corrected optical flow:
                         F_pred = F_sea + (1 - M_obs) * delta_flow

    Key Research Principles:
        1. Gated Residual Refinement: Observable pixels (M_obs ~ 1) are strictly preserved
           without degradation (gate ~ 0 => F_pred = F_sea).
        2. Zero-Initialization: The final conv layer predicting delta_flow is initialized
           to exactly ZERO, ensuring that at step 0, F_pred is mathematically identical
           to the pretrained SEA-RAFT baseline (EPE = 5.71 px overall, 0.33 px on observable).
        3. Expanded Receptive Field: Uses dilated residual blocks (d = 1, 2, 4, 8, 16)
           spanning >125 pixels to allow motion diffusion from observable boundaries
           into deep shadows and clipped glare regions.
    """

    def __init__(
        self,
        in_channels: int = 5,
        base_channels: int = 64,
        out_channels: int = 2,
        gated: bool = True,
        tau: float = 0.5,
        gate_power: int = 2,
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

        self.gated = gated
        self.tau = float(tau)
        self.gate_power = int(gate_power)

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

        # 5 Dilated Residual Blocks with dilations [1, 2, 4, 8, 16]:
        # Expands receptive field from 13 px to >125 px without spatial downsampling.
        self.blocks = nn.ModuleList([
            DilatedResidualBlock(base_channels, dilation=1),
            DilatedResidualBlock(base_channels, dilation=2),
            DilatedResidualBlock(base_channels, dilation=4),
            DilatedResidualBlock(base_channels, dilation=8),
            DilatedResidualBlock(base_channels, dilation=16),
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
                out_channels,
                kernel_size=1,
            ),
        )

        # Non-negotiable zero-initialization of final residual layer
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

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
            f_sea: [B, 2, H, W]
            gradient: [B, 1, H, W]
            localised_norm: [B, 1, H, W]
            m_obs_pred: [B, 1, H, W]

        Returns:
            [B, 2, H, W]
        """
        flow, _ = self.forward_with_delta(
            f_sea=f_sea,
            gradient=gradient,
            localised_norm=localised_norm,
            m_obs_pred=m_obs_pred,
        )
        return flow

    def forward_with_delta(
        self,
        f_sea: torch.Tensor,
        gradient: torch.Tensor,
        localised_norm: torch.Tensor,
        m_obs_pred: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict corrected optical flow and return both the refined flow and raw delta_flow.

        Args:
            f_sea: [B, 2, H, W]
            gradient: [B, 1, H, W]
            localised_norm: [B, 1, H, W]
            m_obs_pred: [B, 1, H, W]

        Returns:
            flow: [B, 2, H, W]
            delta_flow: [B, 2, H, W]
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

        # Detach M_obs to strictly decouple ObservabilityNet from flow loss backpropagation
        m_obs_detached = m_obs_pred.detach()

        x = torch.cat(
            [
                f_sea,
                gradient,
                localised_norm,
                m_obs_detached,
            ],
            dim=1,
        )

        feat = self.in_proj(x)
        for block in self.blocks:
            feat = block(feat)

        delta_flow = self.head(feat)

        if self.gated:
            # Low-Observability Threshold Gate:
            # Low observability is formally defined as M < tau (tau = 0.5).
            # For M >= tau (observable pixels): gate is strictly ZERO (0.000000).
            #   -> Mathematically guarantees ZERO leakage into observable pixels!
            #   -> Strictly preserves pristine SEA-RAFT baseline accuracy (0.33 px EPE).
            # For M < tau (unobservable darkness/glare): gate smoothly scales from 0 to 1 at M = 0.
            clamped_diff = (self.tau - m_obs_detached).clamp(min=0.0) / self.tau
            gate = torch.pow(clamped_diff, self.gate_power)
            flow = f_sea + gate * delta_flow
        else:
            flow = f_sea + delta_flow

        return flow, delta_flow
