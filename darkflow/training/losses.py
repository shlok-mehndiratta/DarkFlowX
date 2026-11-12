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
                + lambda_reg * L_reg

    Returns total loss and individual components in a dict:
        total: weighted combination for backprop
        flow: unweighted mean physical EPE
        observability: M_obs prediction loss
        reg: L2 regularization on delta_flow (anti-drift in darkness)
    """

    def __init__(
        self,
        lambda_obs: float = 10.0,
        lambda_flow: float = 1.0,
        lambda_reg: float = 0.001,
        alpha_focus: float = 0.5,
        tau: float = 0.5,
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

        if lambda_reg < 0:
            raise ValueError(
                f"lambda_reg must be >= 0, got {lambda_reg}"
            )

        if alpha_focus < 0:
            raise ValueError(
                f"alpha_focus must be >= 0, got {alpha_focus}"
            )

        if lambda_obs == 0 and lambda_flow == 0:
            raise ValueError(
                "At least one of lambda_obs or lambda_flow must be non-zero."
            )

        self.lambda_obs = float(lambda_obs)
        self.lambda_flow = float(lambda_flow)
        self.lambda_reg = float(lambda_reg)
        self.alpha_focus = float(alpha_focus)
        self.tau = float(tau)

        self.flow_loss = FlowLoss()
        self.observability_loss = ObservabilityLoss(loss_type=obs_loss_type)

    def forward(
        self,
        flow_pred: torch.Tensor,
        flow_gt: torch.Tensor,
        m_obs_pred: torch.Tensor,
        m_obs_gt: torch.Tensor,
        delta_flow: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if flow_pred.shape != flow_gt.shape:
            raise ValueError(
                f"Flow prediction/target shape mismatch: "
                f"{tuple(flow_pred.shape)} vs {tuple(flow_gt.shape)}"
            )

        if m_obs_pred.shape != m_obs_gt.shape:
            raise ValueError(
                f"Observability prediction/target shape mismatch: "
                f"{tuple(m_obs_pred.shape)} vs {tuple(m_obs_gt.shape)}"
            )

        # 1. Observability loss
        l_obs = self.observability_loss(
            m_obs_pred,
            m_obs_gt,
        )

        # 2. Flow loss: Dual-anchor formulation
        # A. Global stability anchor: unweighted mean physical EPE across all pixels
        pixel_epe = torch.linalg.vector_norm(
            flow_pred - flow_gt,
            dim=1,
            keepdim=True,
        )
        l_global = pixel_epe.mean()

        # B. Focused low-observability loss: normalized specifically over active low-obs pixels
        # For M >= tau, gate == 0, so clean observable pixels receive 0 gradient here.
        # For M < tau, this term normalizes error by the active area sum(gate), eliminating gradient dilution!
        if self.alpha_focus > 0:
            gate = (self.tau - m_obs_pred.detach()).clamp(min=0.0) / self.tau
            gate_sum = gate.sum()
            if gate_sum > 1e-4:
                l_focus = (gate * pixel_epe).sum() / (gate_sum + 1e-4)
            else:
                l_focus = torch.tensor(0.0, device=flow_pred.device)
        else:
            l_focus = torch.tensor(0.0, device=flow_pred.device)

        l_flow_total = l_global + self.alpha_focus * l_focus

        # 3. Regularization on delta flow to prevent hallucinating motion bias in dark voids
        if delta_flow is not None and self.lambda_reg > 0:
            l_reg = torch.mean(delta_flow ** 2)
        else:
            l_reg = torch.tensor(0.0, device=flow_pred.device)

        l_total = (
            self.lambda_obs * l_obs
            + self.lambda_flow * l_flow_total
            + self.lambda_reg * l_reg
        )

        return {
            "total": l_total,
            "flow": l_global,
            "flow_focus": l_focus,
            "observability": l_obs,
            "reg": l_reg,
        }
