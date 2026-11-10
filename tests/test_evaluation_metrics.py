"""
Unit Tests for DarkFlow-X Evaluation Metrics
===========================================

Comprehensive unit test suite verifying:
    - Input shapes (channels-first, channels-last, batched, tensors, arrays)
    - Value bounds and exact numerical correctness
    - Edge cases: zero flow, static pixels, single-class targets, empty masks, NaNs
    - Mathematical properties: AUSE oracle optimality, bootstrap coverage
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

# Compatibility patch for scipy with certain numpy builds
if not hasattr(np, "long"):
    np.long = int
if not hasattr(np, "ulong"):
    np.ulong = int

import torch

# Ensure DarkFlowX is in python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from darkflow.evaluation.evaluate import (
    aggregate_scalar_metrics,
    choose_device,
    format_summary_table,
    load_checkpoint_models,
    sanitize_for_json,
)
from darkflow.evaluation.metrics import (
    AUSEResult,
    EPEResult,
    compute_ause,
    compute_epe,
    compute_kitti_fl_all,
    compute_observability_metrics,
    compute_outlier_rates,
    compute_regional_epe,
    compute_uncertainty_contrast,
    normalize_flow_shape,
    normalize_map_shape,
    paired_bootstrap_ci,
)


class TestEPE(unittest.TestCase):
    """Test Endpoint Error calculation across shapes and types."""

    def test_known_constant_epe(self):
        # 3-4-5 right triangle: diff = (3, 4) -> EPE = 5.0
        h, w = 10, 15
        gt = np.zeros((h, w, 2), dtype=np.float32)
        pred = np.zeros((h, w, 2), dtype=np.float32)
        pred[..., 0] = 3.0
        pred[..., 1] = 4.0

        res = compute_epe(pred, gt)
        self.assertIsInstance(res, EPEResult)
        self.assertEqual(res.epe_map.shape, (h, w))
        self.assertAlmostEqual(res.mean_epe, 5.0, places=5)
        np.testing.assert_allclose(res.epe_map, 5.0, rtol=1e-5)

        # Tuple unpacking test
        epe_map, mean_epe = compute_epe(pred, gt)
        self.assertAlmostEqual(mean_epe, 5.0, places=5)

    def test_channels_first_and_torch(self):
        # Shape [2, H, W] as PyTorch tensor
        gt = torch.zeros(2, 20, 20)
        pred = torch.zeros(2, 20, 20)
        pred[0] = 6.0
        pred[1] = 8.0  # EPE = 10.0

        res = compute_epe(pred, gt)
        self.assertEqual(res.epe_map.shape, (20, 20))
        self.assertAlmostEqual(res.mean_epe, 10.0, places=5)

    def test_batched_channels_first(self):
        # Shape [B, 2, H, W]
        b, h, w = 3, 8, 8
        gt = torch.zeros(b, 2, h, w)
        pred = torch.ones(b, 2, h, w) * 1.0  # diff = (1, 1) -> EPE = sqrt(2)
        res = compute_epe(pred, gt)
        self.assertEqual(res.epe_map.shape, (b, h, w))
        self.assertAlmostEqual(res.mean_epe, math.sqrt(2.0), places=5)

    def test_valid_mask(self):
        gt = np.zeros((10, 10, 2), dtype=np.float32)
        pred = np.zeros((10, 10, 2), dtype=np.float32)
        # Top half error = 2.0, bottom half error = 10.0
        pred[:5, :, 0] = 2.0
        pred[5:, :, 0] = 10.0

        # Mask only top half
        valid_mask = np.zeros((10, 10), dtype=bool)
        valid_mask[:5, :] = True

        res = compute_epe(pred, gt, valid_mask=valid_mask)
        self.assertAlmostEqual(res.mean_epe, 2.0, places=5)

    def test_nan_handling_and_empty_valid(self):
        gt = np.full((5, 5, 2), np.nan, dtype=np.float32)
        pred = np.zeros((5, 5, 2), dtype=np.float32)
        res = compute_epe(pred, gt)
        self.assertTrue(math.isnan(res.mean_epe))


class TestOutlierRates(unittest.TestCase):
    """Test PX-1, PX-3, PX-5 outlier percentage calculations."""

    def test_exact_outlier_distribution(self):
        # 100 pixels with exact errors:
        # 25 pixels with error 0.5 (no outliers)
        # 25 pixels with error 2.0 (outlier for 1.0)
        # 25 pixels with error 4.0 (outlier for 1.0 and 3.0)
        # 25 pixels with error 6.0 (outlier for 1.0, 3.0, and 5.0)
        gt = np.zeros((100, 1, 2), dtype=np.float32)
        pred = np.zeros((100, 1, 2), dtype=np.float32)

        pred[0:25, 0, 0] = 0.5
        pred[25:50, 0, 0] = 2.0
        pred[50:75, 0, 0] = 4.0
        pred[75:100, 0, 0] = 6.0

        res = compute_outlier_rates(pred, gt, thresholds=[1.0, 3.0, 5.0])
        # Expected:
        # > 1.0: 75 pixels = 75.0%
        # > 3.0: 50 pixels = 50.0%
        # > 5.0: 25 pixels = 25.0%
        self.assertAlmostEqual(res["PX-1"], 75.0, places=4)
        self.assertAlmostEqual(res["PX-3"], 50.0, places=4)
        self.assertAlmostEqual(res["PX-5"], 25.0, places=4)
        # Check alias keys
        self.assertEqual(res["px1"], res["PX-1"])
        self.assertEqual(res["px3"], res["PX-3"])
        self.assertEqual(res["px5"], res["PX-5"])

    def test_zero_errors(self):
        gt = np.ones((10, 10, 2), dtype=np.float32)
        pred = gt.copy()
        res = compute_outlier_rates(pred, gt)
        self.assertEqual(res["PX-1"], 0.0)
        self.assertEqual(res["PX-3"], 0.0)
        self.assertEqual(res["PX-5"], 0.0)


class TestKITTIOutlier(unittest.TestCase):
    """Test KITTI Fl-all outlier metric including static pixel robustness."""

    def test_static_pixel_division_by_zero_safety(self):
        # Pixel with gt = (0, 0)
        # If error = 2.0 (<= 3.0): not an outlier
        # If error = 4.0 (> 3.0 and > 0.05 * 0): IS an outlier
        gt = np.zeros((2, 1, 2), dtype=np.float32)
        pred = np.zeros((2, 1, 2), dtype=np.float32)
        pred[0, 0, 0] = 2.0  # Not outlier
        pred[1, 0, 0] = 4.0  # Outlier

        fl = compute_kitti_fl_all(pred, gt)
        # 1 outlier out of 2 = 50.0%
        self.assertAlmostEqual(fl, 50.0, places=4)

    def test_relative_threshold(self):
        # For large GT flow = (100, 0), gt_norm = 100.
        # 5% of 100 = 5.0 px.
        # If error = 4.0: EPE > 3.0 BUT EPE <= 0.05 * 100 -> NOT outlier.
        # If error = 6.0: EPE > 3.0 AND EPE > 0.05 * 100 -> IS outlier.
        gt = np.zeros((2, 1, 2), dtype=np.float32)
        gt[:, 0, 0] = 100.0

        pred = np.zeros((2, 1, 2), dtype=np.float32)
        pred[0, 0, 0] = 104.0  # error 4.0
        pred[1, 0, 0] = 106.0  # error 6.0

        fl = compute_kitti_fl_all(pred, gt)
        self.assertAlmostEqual(fl, 50.0, places=4)


class TestRegionalEPE(unittest.TestCase):
    """Test Regional EPE and observability error gap ratio."""

    def test_regional_gap_calculation(self):
        h, w = 10, 10
        gt = np.zeros((h, w, 2), dtype=np.float32)
        pred = np.zeros((h, w, 2), dtype=np.float32)

        # Region 0: top half, error = 6.0
        pred[:5, :, 0] = 6.0
        # Region 1: bottom half, error = 2.0
        pred[5:, :, 0] = 2.0

        # low_obs_mask: True on top half
        low_obs_mask = np.zeros((h, w), dtype=bool)
        low_obs_mask[:5, :] = True

        res = compute_regional_epe(pred, gt, low_obs_mask=low_obs_mask)
        self.assertAlmostEqual(res["epe_low_obs"], 6.0, places=4)
        self.assertAlmostEqual(res["epe_obs"], 2.0, places=4)
        self.assertAlmostEqual(res["rho_obs_gap"], 3.0, places=4)
        self.assertEqual(res["num_low_obs_pixels"], 50)
        self.assertEqual(res["num_obs_pixels"], 50)

    def test_continuous_mask_thresholding(self):
        # Continuous M_obs in [0, 1]: values < 0.5 are low-obs
        m_obs = np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float32)
        gt = np.zeros((2, 2, 2), dtype=np.float32)
        pred = np.zeros((2, 2, 2), dtype=np.float32)
        pred[0, 0, 0] = 4.0
        pred[0, 1, 0] = 4.0
        pred[1, 0, 0] = 1.0
        pred[1, 1, 0] = 1.0

        res = compute_regional_epe(pred, gt, low_obs_mask=m_obs, low_obs_threshold=0.5)
        self.assertAlmostEqual(res["epe_low_obs"], 4.0, places=4)
        self.assertAlmostEqual(res["epe_obs"], 1.0, places=4)
        self.assertAlmostEqual(res["rho_obs_gap"], 4.0, places=4)

    def test_zero_low_obs_pixels_edge_case(self):
        gt = np.zeros((4, 4, 2), dtype=np.float32)
        pred = np.ones((4, 4, 2), dtype=np.float32)
        # All pixels observable (low_obs = False everywhere)
        low_obs_mask = np.zeros((4, 4), dtype=bool)

        res = compute_regional_epe(pred, gt, low_obs_mask=low_obs_mask)
        self.assertTrue(math.isnan(res["epe_low_obs"]))
        self.assertFalse(math.isnan(res["epe_obs"]))
        self.assertTrue(math.isnan(res["rho_obs_gap"]))


class TestObservabilityMetrics(unittest.TestCase):
    """Test ROC-AUC, PR-AUC, F1, MSE, and correlations."""

    def test_perfect_observability_prediction(self):
        # Perfectly separable ground truth: 50 ones and 50 zeros
        gt = np.array([0.1] * 50 + [0.9] * 50, dtype=np.float32)
        pred = gt.copy()

        metrics = compute_observability_metrics(pred, gt, low_obs_threshold=0.5)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0, places=4)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0, places=4)
        self.assertAlmostEqual(metrics["optimal_f1"], 1.0, places=4)
        self.assertAlmostEqual(metrics["mse"], 0.0, places=5)
        self.assertAlmostEqual(metrics["pearson_corr"], 1.0, places=4)
        self.assertAlmostEqual(metrics["spearman_corr"], 1.0, places=4)

    def test_inverted_prediction(self):
        gt = np.array([0.1] * 50 + [0.9] * 50, dtype=np.float32)
        pred = 1.0 - gt  # Exactly wrong

        metrics = compute_observability_metrics(pred, gt, low_obs_threshold=0.5)
        self.assertAlmostEqual(metrics["roc_auc"], 0.0, places=4)
        self.assertAlmostEqual(metrics["pearson_corr"], -1.0, places=4)

    def test_single_class_edge_case(self):
        # All observable (no low-obs pixels)
        gt = np.ones(50, dtype=np.float32)
        pred = np.random.uniform(0.5, 1.0, size=50).astype(np.float32)

        # Must not raise an exception
        metrics = compute_observability_metrics(pred, gt, low_obs_threshold=0.5)
        self.assertTrue(math.isnan(metrics["roc_auc"]))
        self.assertTrue(math.isnan(metrics["pr_auc"]))
        self.assertTrue(math.isnan(metrics["optimal_f1"]))
        self.assertFalse(math.isnan(metrics["mse"]))

    def test_tied_scores_tie_invariance(self):
        # 10 positives and 10 negatives with the exact same score
        gt = np.array([0.1] * 10 + [0.9] * 10, dtype=np.float32)
        # All predict 0.5 (random guess with exact ties)
        pred = np.full(20, 0.5, dtype=np.float32)

        metrics = compute_observability_metrics(pred, gt, low_obs_threshold=0.5)
        # ROC-AUC for uninformative tied predictions is 0.5
        self.assertAlmostEqual(metrics["roc_auc"], 0.5, places=3)
        # PR-AUC for baseline random prevalence (10/20) is 0.5
        self.assertAlmostEqual(metrics["pr_auc"], 0.5, places=3)


class TestAUSE(unittest.TestCase):
    """Test Sparsification Error curve and Oracle lower bound."""

    def test_perfect_uncertainty_matches_oracle(self):
        # When uncertainty perfectly ranks true errors, model curve = oracle curve
        np.random.seed(42)
        h, w = 30, 30
        gt = np.zeros((h, w, 2), dtype=np.float32)
        pred = np.zeros((h, w, 2), dtype=np.float32)

        # Error uniformly distributed from 0 to 10
        errors = np.linspace(0.0, 10.0, h * w, dtype=np.float32).reshape(h, w)
        pred[..., 0] = errors

        # Perfectly calibrated uncertainty: uncertainty == error
        uncertainty = errors.copy()

        res = compute_ause(pred, gt, uncertainty, p_max=0.95, num_bins=20)
        self.assertIsInstance(res, AUSEResult)
        # AUSE should be approximately 0.0
        self.assertAlmostEqual(res.ause, 0.0, places=3)
        np.testing.assert_allclose(res.model_curve, res.oracle_curve, atol=1e-3)

    def test_oracle_optimality_property(self):
        # Model curve should always be >= oracle curve for any random uncertainty
        np.random.seed(123)
        h, w = 20, 20
        gt = np.zeros((h, w, 2), dtype=np.float32)
        pred = np.random.uniform(0.0, 5.0, size=(h, w, 2)).astype(np.float32)
        random_uncertainty = np.random.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)

        res = compute_ause(pred, gt, random_uncertainty, p_max=0.9, num_bins=15)
        self.assertGreaterEqual(res.ause, -1e-6)
        # Pointwise model_curve >= oracle_curve (within floating precision)
        self.assertTrue(np.all(res.model_curve >= res.oracle_curve - 1e-5))

    def test_zero_errors_calibrated_norm(self):
        # When pred == gt (zero error everywhere), AUSE = 0.0 and ause_norm = 0.0
        gt = np.zeros((10, 10, 2), dtype=np.float32)
        pred = np.zeros((10, 10, 2), dtype=np.float32)
        unc = np.zeros((10, 10), dtype=np.float32)

        res = compute_ause(pred, gt, unc)
        self.assertEqual(res.ause, 0.0)
        self.assertEqual(res.ause_norm, 0.0)


class TestUncertaintyContrast(unittest.TestCase):
    """Test uncertainty contrast ratio."""

    def test_known_contrast(self):
        u = np.array([[0.8, 0.8], [0.2, 0.2]], dtype=np.float32)
        low_obs_mask = np.array([[True, True], [False, False]])

        res = compute_uncertainty_contrast(u, low_obs_mask)
        self.assertAlmostEqual(res["u_low_obs"], 0.8, places=4)
        self.assertAlmostEqual(res["u_obs"], 0.2, places=4)
        self.assertAlmostEqual(res["rho_sigma"], 4.0, places=4)

    def test_zero_low_obs_edge_case(self):
        u = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
        low_obs_mask = np.zeros((2, 2), dtype=bool)  # No low-obs pixels
        res = compute_uncertainty_contrast(u, low_obs_mask)
        self.assertTrue(math.isnan(res["u_low_obs"]))
        self.assertFalse(math.isnan(res["u_obs"]))
        self.assertTrue(math.isnan(res["rho_sigma"]))


class TestBootstrapCI(unittest.TestCase):
    """Test paired bootstrap confidence intervals."""

    def test_zero_difference(self):
        # Identical models: diff = 0 everywhere
        model_errors = np.array([2.5] * 20)
        base_errors = np.array([2.5] * 20)

        res = paired_bootstrap_ci(model_errors, base_errors, num_samples=1000)
        self.assertAlmostEqual(res["mean_diff"], 0.0, places=5)
        self.assertAlmostEqual(res["ci_lower"], 0.0, places=5)
        self.assertAlmostEqual(res["ci_upper"], 0.0, places=5)
        self.assertAlmostEqual(res["std_err"], 0.0, places=5)
        self.assertAlmostEqual(res["p_value"], 1.0, places=5)

    def test_significant_improvement(self):
        # Proposed model improves EPE by ~1.0 px consistently
        np.random.seed(42)
        base = np.random.normal(5.0, 0.5, size=50)
        model = base - 1.0 + np.random.normal(0.0, 0.1, size=50)

        res = paired_bootstrap_ci(model, base, num_samples=2000, alpha=0.05)
        self.assertAlmostEqual(res["mean_diff"], -1.0, delta=0.1)
        self.assertLess(res["ci_lower"], -0.8)
        self.assertLess(res["ci_upper"], -0.8)  # Entire CI strictly negative
        self.assertLess(res["p_value"], 0.01)   # Statistically significant

    def test_empty_and_single_sample(self):
        # Empty array
        res_empty = paired_bootstrap_ci([], [])
        self.assertTrue(math.isnan(res_empty["mean_diff"]))
        self.assertTrue(math.isnan(res_empty["ci_lower"]))

        # Single sample
        res_single = paired_bootstrap_ci([3.0], [5.0])
        self.assertAlmostEqual(res_single["mean_diff"], -2.0)
        self.assertAlmostEqual(res_single["ci_lower"], -2.0)
        self.assertAlmostEqual(res_single["ci_upper"], -2.0)
        self.assertEqual(res_single["p_value"], 1.0)

    def test_large_array_chunked_bootstrap(self):
        # Test memory-bounded chunked resampling on 10,000 items
        rng = np.random.default_rng(123)
        base = rng.normal(3.0, 1.0, size=10000).astype(np.float32)
        model = base - 0.5 + rng.normal(0.0, 0.1, size=10000).astype(np.float32)

        res = paired_bootstrap_ci(model, base, num_samples=1000, alpha=0.05, seed=42)
        self.assertAlmostEqual(res["mean_diff"], -0.5, delta=0.05)
        self.assertLess(res["ci_upper"], -0.45)
        self.assertLess(res["p_value"], 0.01)


class TestNormalization(unittest.TestCase):
    """Test map and flow shape normalization routines."""

    def test_singleton_spatial_dimensions(self):
        # 1x1 spatial shape
        m = np.ones((1, 1, 1), dtype=np.float32)
        res = normalize_map_shape(m, (1, 1))
        self.assertEqual(res.shape, (1, 1))

        # 4x1x10 spatial shape with channel at axis 1
        m4 = np.ones((4, 1, 1, 10), dtype=np.float32)
        res4 = normalize_map_shape(m4, (4, 1, 10))
        self.assertEqual(res4.shape, (4, 1, 10))

        # Trailing channel [H, W, 1]
        m_trail = np.ones((15, 20, 1), dtype=np.float32)
        res_trail = normalize_map_shape(m_trail, (15, 20))
        self.assertEqual(res_trail.shape, (15, 20))


class TestEvaluationPipeline(unittest.TestCase):
    """Test evaluate.py aggregation, table formatting, and json sanitization."""

    def test_sanitize_for_json(self):
        raw = {
            "nan": float("nan"),
            "inf": float("inf"),
            "neg_inf": float("-inf"),
            "array": np.array([1.0, 2.0]),
            "np_float": np.float32(3.14),
            "np_int": np.int64(42),
            "np_bool": np.bool_(True),
        }
        clean = sanitize_for_json(raw)
        self.assertIsNone(clean["nan"])
        self.assertEqual(clean["inf"], "Infinity")
        self.assertEqual(clean["neg_inf"], "-Infinity")
        self.assertEqual(clean["array"], [1.0, 2.0])
        self.assertIsInstance(clean["np_float"], float)
        self.assertIsInstance(clean["np_int"], int)
        self.assertIsInstance(clean["np_bool"], bool)

    def test_aggregate_and_format_table(self):
        records = [
            {
                "severity": "S1",
                "scene": "alley_2",
                "pair": "0001",
                "model": {
                    "mean_epe": 1.5,
                    "fl_all": 5.0,
                    "outliers": {"PX-1": 10.0, "PX-3": 5.0, "PX-5": 2.0},
                    "regional": {"epe_low_obs": 2.0, "epe_obs": 1.0, "rho_obs_gap": 2.0},
                    "observability": {
                        "roc_auc": 0.85, "pr_auc": 0.80, "optimal_f1": 0.78,
                        "mse": 0.05, "pearson_corr": 0.70, "spearman_corr": 0.68,
                    },
                    "ause": {"ause": 0.02, "ause_norm": 0.1, "aue_model": 0.22, "aue_oracle": 0.20},
                    "uncertainty_contrast": {"rho_sigma": 2.5},
                },
                "baseline": {
                    "mean_epe": 2.5,
                    "fl_all": 12.0,
                    "outliers": {"PX-1": 25.0, "PX-3": 12.0, "PX-5": 6.0},
                    "regional": {"epe_low_obs": 4.0, "epe_obs": 1.8, "rho_obs_gap": 2.22},
                },
            }
        ]

        summary = aggregate_scalar_metrics(records, evaluated_model=True, evaluated_baseline=True)
        self.assertAlmostEqual(summary["model"]["mean_epe"], 1.5)
        self.assertAlmostEqual(summary["baseline"]["mean_epe"], 2.5)
        self.assertAlmostEqual(summary["comparison"]["delta_epe"], -1.0)
        self.assertAlmostEqual(summary["comparison"]["pct_improvement_epe"], 40.0)

        table = format_summary_table(
            overall=summary,
            by_severity={"S1": summary},
            by_scene={"alley_2": summary},
            evaluated_model=True,
            evaluated_baseline=True,
        )
        self.assertIn("DarkFlow-X Evaluation Report", table)
        self.assertIn("Mean EPE", table)
        self.assertIn("-1.000 px", table)
        self.assertIn("**+40.00%**", table)

    def test_load_checkpoint_module_prefix(self):
        # Create a mock state dict with DataParallel 'module.' prefix
        from darkflow.models.observability_net import ObservabilityNet
        from darkflow.models.flow_refinement_net import FlowRefinementNet
        import tempfile

        obs = ObservabilityNet(in_channels=2)
        flow = FlowRefinementNet(in_channels=5, out_channels=2)

        obs_sd = {f"module.{k}": v for k, v in obs.state_dict().items()}
        flow_sd = {f"module.{k}": v for k, v in flow.state_dict().items()}

        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save({
                "observability_net": obs_sd,
                "flow_refinement_net": flow_sd,
            }, tmp.name)

            loaded_obs, loaded_flow, _ = load_checkpoint_models(tmp.name, torch.device("cpu"))
            self.assertIsInstance(loaded_obs, ObservabilityNet)
            self.assertIsInstance(loaded_flow, FlowRefinementNet)


if __name__ == "__main__":
    unittest.main()
