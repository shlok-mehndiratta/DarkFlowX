from __future__ import annotations

import torch
import torch.nn as nn


class FlowLoss(nn.Module):
    """
    Pixel-wise optical-flow endpoint error (EPE).

    Inputs:
        pred: [B, 2, H, W]
        target: [B, 2, H, W]

    Returns:
        Scalar mean EPE.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        if pred.shape != target.shape:
            raise ValueError(
                f"Flow prediction/target shape mismatch: "
                f"{tuple(pred.shape)} vs {tuple(target.shape)}"
            )

        error = torch.linalg.vector_norm(
            pred - target,
            dim=1,
        )

        return error.mean()


class ObservabilityLoss(nn.Module):
    """
    Pixel-wise loss for M_obs.

    M_obs_GT is a continuous target in [0, 1], so MSE
    is used for the initial implementation.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        if pred.shape != target.shape:
            raise ValueError(
                f"Observability prediction/target shape mismatch: "
                f"{tuple(pred.shape)} vs {tuple(target.shape)}"
            )

        return torch.mean((pred - target) ** 2)


class JointLoss(nn.Module):
    """
    Joint DarkFlow-X training objective.

        L_total = lambda_obs * L_obs
                + lambda_flow * L_flow

    Returns both the total loss and its components.
    """

    def __init__(
        self,
        lambda_obs: float = 1.0,
        lambda_flow: float = 1.0,
    ):
        super().__init__()

        if lambda_obs < 0:
            raise ValueError(
                f"lambda_obs must be >= 0, got {lambda_obs}"
            )

        if lambda_flow < 0:
            raise ValueError(
                f"lambda_flow must be >= 0, got {lambda_flow}"
            )

        if lambda_obs == 0 and lambda_flow == 0:
            raise ValueError(
                "At least one loss weight must be non-zero."
            )

        self.lambda_obs = float(lambda_obs)
        self.lambda_flow = float(lambda_flow)

        self.flow_loss = FlowLoss()
        self.observability_loss = ObservabilityLoss()

    def forward(
        self,
        flow_pred: torch.Tensor,
        flow_gt: torch.Tensor,
        m_obs_pred: torch.Tensor,
        m_obs_gt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        l_flow = self.flow_loss(
            flow_pred,
            flow_gt,
        )

        l_obs = self.observability_loss(
            m_obs_pred,
            m_obs_gt,
        )

        l_total = (
            self.lambda_obs * l_obs
            + self.lambda_flow * l_flow
        )

        return {
            "total": l_total,
            "flow": l_flow,
            "observability": l_obs,
        }
