from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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

    Supports:
        - "mse": Mean squared error
        - "bce": Binary cross entropy on continuous targets in [0, 1]
        - "smooth_l1": Smooth L1 (Huber) loss
    """

    def __init__(self, loss_type: str = "mse"):
        super().__init__()
        self.loss_type = loss_type.lower()
        if self.loss_type not in ("mse", "bce", "smooth_l1"):
            raise ValueError(
                f"Unsupported loss_type '{loss_type}', choose from 'mse', 'bce', 'smooth_l1'"
            )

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

        if self.loss_type == "bce":
            eps = 1e-7
            pred_clamped = pred.clamp(eps, 1.0 - eps)
            return -(target * torch.log(pred_clamped) + (1.0 - target) * torch.log(1.0 - pred_clamped)).mean()
        elif self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred, target)
        else:
            return torch.mean((pred - target) ** 2)


class JointLoss(nn.Module):
    """
    Joint DarkFlow-X training objective.

        L_total = lambda_obs * L_obs
                + lambda_flow * L_flow

    Returns both the total loss and its individual components.
    """

    def __init__(
        self,
        lambda_obs: float = 10.0,
        lambda_flow: float = 1.0,
        obs_loss_type: str = "mse",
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
        self.observability_loss = ObservabilityLoss(loss_type=obs_loss_type)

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
