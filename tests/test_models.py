from __future__ import annotations

import unittest
import torch

from darkflow.models.flow_refinement_net import FlowRefinementNet
from darkflow.models.observability_net import ObservabilityNet
from darkflow.training.losses import JointLoss, FlowLoss, ObservabilityLoss


class TestModelArchitecture(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device("cpu")
        self.B, self.H, self.W = 2, 64, 64
        self.f_sea = torch.randn(self.B, 2, self.H, self.W)
        self.gradient = torch.rand(self.B, 1, self.H, self.W)
        self.localised_norm = torch.rand(self.B, 1, self.H, self.W)
        self.m_obs_gt = torch.rand(self.B, 1, self.H, self.W)
        self.flow_gt = torch.randn(self.B, 2, self.H, self.W)

    def test_flow_refinement_zero_init_guarantee(self):
        """
        Verify the non-negotiable contract:
        At initialization (epoch 0, step 0), delta_flow is strictly ZERO,
        so F_pred is mathematically identical to F_sea.
        """
        net = FlowRefinementNet(in_channels=5, out_channels=2)
        m_obs_pred = torch.rand(self.B, 1, self.H, self.W)

        f_pred, delta_flow = net.forward_with_delta(
            f_sea=self.f_sea,
            gradient=self.gradient,
            localised_norm=self.localised_norm,
            m_obs_pred=m_obs_pred,
        )

        # delta_flow must be strictly 0
        self.assertTrue(torch.allclose(delta_flow, torch.zeros_like(delta_flow), atol=1e-7))
        # f_pred must equal f_sea exactly
        self.assertTrue(torch.allclose(f_pred, self.f_sea, atol=1e-7))

    def test_flow_refinement_observability_gating(self):
        """
        Verify that for observable pixels (M_obs = 1.0),
        gate = 0.0, so F_pred == F_sea regardless of delta_flow.
        """
        net = FlowRefinementNet(in_channels=5, out_channels=2)
        # Perturb head weights to simulate a trained state with non-zero delta_flow
        with torch.no_grad():
            net.head[-1].weight.add_(torch.randn_like(net.head[-1].weight))
            net.head[-1].bias.add_(torch.randn_like(net.head[-1].bias))

        # Test Case 1: All pixels observable (M_obs = 1.0)
        m_obs_ones = torch.ones(self.B, 1, self.H, self.W)
        f_pred_obs = net(self.f_sea, self.gradient, self.localised_norm, m_obs_ones)
        self.assertTrue(torch.allclose(f_pred_obs, self.f_sea, atol=1e-6))

        # Test Case 2: All pixels unobservable (M_obs = 0.0)
        m_obs_zeros = torch.zeros(self.B, 1, self.H, self.W)
        f_pred_unobs, delta = net.forward_with_delta(self.f_sea, self.gradient, self.localised_norm, m_obs_zeros)
        expected = self.f_sea + delta
        self.assertTrue(torch.allclose(f_pred_unobs, expected, atol=1e-6))

    def test_observability_net_bounds_and_shapes(self):
        """Verify ObservabilityNet produces values strictly in [0, 1] with exact shape."""
        obs_net = ObservabilityNet(in_channels=2)
        obs_input = torch.cat([self.gradient, self.localised_norm], dim=1)

        m_obs_pred = obs_net(obs_input)

        self.assertEqual(m_obs_pred.shape, (self.B, 1, self.H, self.W))
        self.assertTrue((m_obs_pred >= 0.0).all().item())
        self.assertTrue((m_obs_pred <= 1.0).all().item())

    def test_end_to_end_forward_backward(self):
        """Verify end-to-end forward and backward differentiation passes cleanly."""
        obs_net = ObservabilityNet(in_channels=2)
        flow_net = FlowRefinementNet(in_channels=5, out_channels=2)
        criterion = JointLoss(lambda_obs=10.0, lambda_flow=1.0)

        obs_input = torch.cat([self.gradient, self.localised_norm], dim=1)
        m_obs_pred = obs_net(obs_input)

        f_pred = flow_net(
            f_sea=self.f_sea,
            gradient=self.gradient,
            localised_norm=self.localised_norm,
            m_obs_pred=m_obs_pred,
        )

        losses = criterion(
            flow_pred=f_pred,
            flow_gt=self.flow_gt,
            m_obs_pred=m_obs_pred,
            m_obs_gt=self.m_obs_gt,
        )

        self.assertIn("total", losses)
        self.assertIn("flow", losses)
        self.assertIn("observability", losses)

        # Backward pass
        losses["total"].backward()

        # Check gradients exist on flow net and obs net
        has_flow_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in flow_net.parameters())
        has_obs_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in obs_net.parameters())

        self.assertTrue(has_flow_grad, "FlowRefinementNet parameters received no gradients")
        self.assertTrue(has_obs_grad, "ObservabilityNet parameters received no gradients")

    def test_m_obs_detached_gradient_isolation(self):
        """
        Verify the non-negotiable contract:
        FlowRefinementNet strictly detaches m_obs_pred, preventing flow error
        from backpropagating into ObservabilityNet parameters via the gate or input.
        """
        obs_net = ObservabilityNet(in_channels=2)
        flow_net = FlowRefinementNet(in_channels=5, out_channels=2)

        # Perturb head weights so delta_flow and flow loss are non-zero
        with torch.no_grad():
            flow_net.head[-1].weight.add_(torch.randn_like(flow_net.head[-1].weight))
            flow_net.head[-1].bias.add_(torch.randn_like(flow_net.head[-1].bias))

        obs_input = torch.cat([self.gradient, self.localised_norm], dim=1)
        m_obs_pred = obs_net(obs_input)

        f_pred = flow_net(
            f_sea=self.f_sea,
            gradient=self.gradient,
            localised_norm=self.localised_norm,
            m_obs_pred=m_obs_pred,
        )

        flow_loss = (f_pred - self.flow_gt).abs().sum()

        # Compute gradients with respect to obs_net parameters
        obs_grads = torch.autograd.grad(
            flow_loss,
            obs_net.parameters(),
            allow_unused=True,
        )

        for grad in obs_grads:
            self.assertIsNone(
                grad,
                "ObservabilityNet received gradients from FlowRefinementNet! "
                "m_obs must be detached to prevent the cheating gate dynamic."
            )

    def test_threshold_gate_zero_leakage_guarantee(self):
        """
        Verify the mathematical zero-leakage guarantee:
        For any pixel with M >= 0.5 (Observable region):
            gate == 0.000000 -> F_pred is IDENTICALLY equal to F_sea.
        For pitch darkness (M == 0.0):
            gate == 1.000000 -> F_pred = F_sea + delta_flow.
        For penumbra (M == 0.25):
            gate == 0.250000 with quadratic gate.
        """
        net = FlowRefinementNet(in_channels=5, out_channels=2, tau=0.5, gate_power=2.0)
        with torch.no_grad():
            net.head[-1].weight.add_(torch.randn_like(net.head[-1].weight))
            net.head[-1].bias.add_(torch.randn_like(net.head[-1].bias))

        # Test 1: Clean/Observable pixels (M >= 0.5) MUST have EXACT zero leakage
        for m_val in [0.50, 0.60, 0.75, 0.90, 1.00]:
            m_obs = torch.full((self.B, 1, self.H, self.W), m_val)
            f_pred = net(self.f_sea, self.gradient, self.localised_norm, m_obs)
            self.assertTrue(
                torch.allclose(f_pred, self.f_sea, atol=1e-7),
                f"Observable pixel with M={m_val} leaked residual flow! Gate was not zero."
            )

        # Test 2: Pure darkness (M = 0.0) -> full residual flow
        m_obs_00 = torch.zeros(self.B, 1, self.H, self.W)
        f_pred_dark, delta_dark = net.forward_with_delta(self.f_sea, self.gradient, self.localised_norm, m_obs_00)
        expected_dark = self.f_sea + delta_dark
        self.assertTrue(torch.allclose(f_pred_dark, expected_dark, atol=1e-6))

        # Test 3: Semi-darkness (M = 0.25) -> gate = ((0.5 - 0.25)/0.5)^2 = 0.25
        m_obs_25 = torch.full((self.B, 1, self.H, self.W), 0.25)
        f_pred_25, delta_25 = net.forward_with_delta(self.f_sea, self.gradient, self.localised_norm, m_obs_25)
        expected_25 = self.f_sea + 0.25 * delta_25
        self.assertTrue(torch.allclose(f_pred_25, expected_25, atol=1e-6))

    def test_linear_ramp_gate_and_dual_anchor_loss(self):
        """
        Verify default linear ramp gate (gate_power=1.0) and dual-anchor flow loss:
        - M >= 0.5: gate == 0.000000 (zero leakage preserved)
        - M == 0.25: gate == 0.500000 (linear scaling unlocks corrective power)
        - M == 0.0: gate == 1.000000
        - Dual-anchor loss properly computes global anchor and focused low-obs EPE.
        """
        net = FlowRefinementNet(in_channels=5, out_channels=2, tau=0.5, gate_power=1.0)
        with torch.no_grad():
            net.head[-1].weight.add_(torch.randn_like(net.head[-1].weight))
            net.head[-1].bias.add_(torch.randn_like(net.head[-1].bias))

        # Linear gate at M = 0.25 gives (0.5 - 0.25)/0.5 = 0.50
        m_obs_25 = torch.full((self.B, 1, self.H, self.W), 0.25)
        f_pred_25, delta_25 = net.forward_with_delta(self.f_sea, self.gradient, self.localised_norm, m_obs_25)
        expected_25 = self.f_sea + 0.50 * delta_25
        self.assertTrue(torch.allclose(f_pred_25, expected_25, atol=1e-6))

        # Zero leakage strictly holds for M >= 0.5 with linear ramp
        m_obs_obs = torch.full((self.B, 1, self.H, self.W), 0.8)
        f_pred_obs = net(self.f_sea, self.gradient, self.localised_norm, m_obs_obs)
        self.assertTrue(torch.allclose(f_pred_obs, self.f_sea, atol=1e-7))

        # Dual-anchor JointLoss verification
        criterion = JointLoss(lambda_obs=10.0, lambda_flow=1.0, alpha_focus=0.5)
        losses = criterion(
            flow_pred=f_pred_25,
            flow_gt=self.flow_gt,
            m_obs_pred=m_obs_25,
            m_obs_gt=self.m_obs_gt,
            delta_flow=delta_25,
        )
        self.assertIn("flow_focus", losses)
        self.assertGreater(losses["flow_focus"].item(), 0.0)

    def test_joint_loss_delta_regularization(self):
        """Verify JointLoss computes and weights delta_flow L2 regularization."""
        criterion = JointLoss(lambda_obs=10.0, lambda_flow=1.0, lambda_reg=0.01)
        delta_flow = torch.full((self.B, 2, self.H, self.W), 2.0)

        losses = criterion(
            flow_pred=self.f_sea,
            flow_gt=self.flow_gt,
            m_obs_pred=self.m_obs_gt,
            m_obs_gt=self.m_obs_gt,
            delta_flow=delta_flow,
        )

        expected_reg = 4.0  # mean(2^2) = 4.0
        self.assertAlmostEqual(losses["reg"].item(), expected_reg, places=5)
        self.assertIn("flow", losses)

    def test_loss_variants(self):
        """Verify BCE and Smooth L1 loss options work as expected."""
        pred = torch.tensor([[[[0.2, 0.8], [0.5, 0.9]]]], requires_grad=True)
        target = torch.tensor([[[[0.1, 0.9], [0.6, 0.8]]]])

        bce_loss = ObservabilityLoss(loss_type="bce")
        loss_val = bce_loss(pred, target)
        self.assertGreater(loss_val.item(), 0.0)

        smooth_loss = ObservabilityLoss(loss_type="smooth_l1")
        loss_val_smooth = smooth_loss(pred, target)
        self.assertGreater(loss_val_smooth.item(), 0.0)

    def test_full_resolution_image_dimensions(self):
        """Verify model handles full Darkness dataset resolution (436 x 1024)."""
        H, W = 436, 1024
        f_sea = torch.zeros(1, 2, H, W)
        grad = torch.zeros(1, 1, H, W)
        norm = torch.zeros(1, 1, H, W)
        m_obs = torch.full((1, 1, H, W), 0.5)

        flow_net = FlowRefinementNet(in_channels=5, out_channels=2)
        out = flow_net(f_sea, grad, norm, m_obs)
        self.assertEqual(out.shape, (1, 2, H, W))


if __name__ == "__main__":
    unittest.main()
