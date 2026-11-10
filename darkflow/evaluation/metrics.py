"""
DarkFlow-X Evaluation Metrics
=============================

Research-grade, pure, decoupled optical-flow and observability evaluation
metrics supporting both PyTorch tensors and NumPy arrays.

Metrics:
    - compute_epe: Endpoint error map and mean EPE.
    - compute_outlier_rates: Outlier percentages (PX-1, PX-3, PX-5).
    - compute_kitti_fl_all: Robust KITTI Fl-all outlier percentage.
    - compute_regional_epe: Regional EPE (low-obs vs obs) and error gap ratio.
    - compute_observability_metrics: ROC-AUC, PR-AUC, optimal F1, MSE, Pearson, Spearman.
    - compute_ause: Area Under Sparsification Error curve and Oracle curve.
    - compute_uncertainty_contrast: Mean uncertainty contrast ratio rho_sigma.
    - paired_bootstrap_ci: Paired bootstrap confidence interval for model differences.
"""

from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np

# Compatibility patch for scipy with certain numpy builds
if not hasattr(np, "long"):
    np.long = int
if not hasattr(np, "ulong"):
    np.ulong = int

import scipy.integrate
import scipy.stats
import torch

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


def trapezoid_integral(y: np.ndarray, x: np.ndarray) -> float:
    """Compute definite integral using trapezoidal rule across SciPy/NumPy versions."""
    if hasattr(scipy.integrate, "trapezoid"):
        return float(scipy.integrate.trapezoid(y, x))
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    if hasattr(scipy.integrate, "trapz"):
        return float(scipy.integrate.trapz(y, x))
    return float(np.trapz(y, x))



# =====================================================================
# Result Containers
# =====================================================================

class EPEResult(NamedTuple):
    """Container for EPE results allowing tuple unpacking and attribute access."""
    epe_map: np.ndarray
    mean_epe: float

    def __repr__(self) -> str:
        return f"EPEResult(mean_epe={self.mean_epe:.4f})"

    def torch(self, device: Optional[Union[str, torch.device]] = None) -> Tuple[torch.Tensor, float]:
        """Convert epe_map to a PyTorch tensor on the requested device."""
        t = torch.from_numpy(self.epe_map)
        if device is not None:
            t = t.to(device)
        return t, self.mean_epe


class AUSEResult(dict):
    """Dictionary container for AUSE metrics with convenient attribute access."""

    @property
    def ause(self) -> float:
        return self["ause"]

    @property
    def aue_model(self) -> float:
        return self["aue_model"]

    @property
    def aue_oracle(self) -> float:
        return self["aue_oracle"]

    @property
    def ause_norm(self) -> float:
        return self["ause_norm"]

    @property
    def fractions(self) -> np.ndarray:
        return np.asarray(self["fractions"])

    @property
    def model_curve(self) -> np.ndarray:
        return np.asarray(self["model_curve"])

    @property
    def oracle_curve(self) -> np.ndarray:
        return np.asarray(self["oracle_curve"])


# =====================================================================
# Tensor / Array Conversion and Normalization Helpers
# =====================================================================

def to_numpy(x: Union[torch.Tensor, np.ndarray, float, int]) -> np.ndarray:
    """Convert PyTorch Tensor or numeric input to a NumPy array (preserving bool dtype)."""
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
        if arr.dtype == bool:
            return arr
        return arr.astype(np.float32)
    arr = np.asarray(x)
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32)
    return arr


def normalize_flow_shape(flow: np.ndarray) -> np.ndarray:
    """
    Ensure optical flow has the 2 motion components in the final axis:
    Shape [..., 2] e.g. [H, W, 2] or [B, H, W, 2].

    Accepts:
        - [2, H, W] -> transposes to [H, W, 2]
        - [B, 2, H, W] -> transposes to [B, H, W, 2]
        - [H, W, 2] -> preserved
        - [B, H, W, 2] -> preserved
    """
    if flow.ndim == 3:
        if flow.shape[0] == 2 and flow.shape[-1] != 2:
            return np.transpose(flow, (1, 2, 0))
        if flow.shape[-1] == 2:
            return flow
        raise ValueError(f"Expected flow with 2 channels, got shape {flow.shape}")

    if flow.ndim == 4:
        if flow.shape[1] == 2 and flow.shape[-1] != 2:
            return np.transpose(flow, (0, 2, 3, 1))
        if flow.shape[-1] == 2:
            return flow
        raise ValueError(f"Expected 4D flow with 2 channels, got shape {flow.shape}")

    raise ValueError(f"Expected 3D or 4D flow array, got {flow.ndim}D with shape {flow.shape}")


def normalize_map_shape(
    m: np.ndarray,
    target_spatial_shape: Tuple[int, ...]
) -> np.ndarray:
    """
    Squeeze singleton channel dimensions to match target spatial shape [H, W] or [B, H, W].
    Protects valid spatial or batch singleton dimensions from unintended stripping.
    """
    if m.shape == target_spatial_shape:
        return m

    # If m has 1 extra dimension of size 1 (e.g. channel dim), squeeze that specific dim
    if m.ndim == len(target_spatial_shape) + 1:
        # Check channel at front [1, H, W] -> [H, W] or [1, B, H, W]
        if m.shape[0] == 1 and m.shape[1:] == target_spatial_shape:
            return m[0]
        # Check channel at dim 1 [B, 1, H, W] -> [B, H, W]
        if len(target_spatial_shape) >= 2 and m.shape[1] == 1:
            candidate = np.squeeze(m, axis=1)
            if candidate.shape == target_spatial_shape:
                return candidate
        # Check channel at trailing dim [H, W, 1] or [B, H, W, 1]
        if m.shape[-1] == 1 and m.shape[:-1] == target_spatial_shape:
            return m[..., 0]

    # Handle target [B, H, W] when B == 1 and m is [H, W]
    if len(target_spatial_shape) == 3 and target_spatial_shape[0] == 1:
        if m.shape == target_spatial_shape[1:]:
            return m[np.newaxis, ...]
        if m.ndim == 3 and m.shape[1:] == target_spatial_shape[1:] and m.shape[0] == 1:
            return m

    # Handle 1D target [N] matched against [N, 1] or [1, N]
    if len(target_spatial_shape) == 1:
        squeezed = np.squeeze(m)
        if squeezed.shape == target_spatial_shape:
            return squeezed

    # General fallback if safe squeezing matches without collapsing target dimensions
    squeezed = np.squeeze(m)
    if squeezed.shape == target_spatial_shape:
        return squeezed

    raise ValueError(
        f"Cannot match map shape {m.shape} to target spatial shape {target_spatial_shape}"
    )


# =====================================================================
# 1. Endpoint Error (EPE)
# =====================================================================

def compute_epe(
    pred_flow: Union[torch.Tensor, np.ndarray],
    gt_flow: Union[torch.Tensor, np.ndarray],
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> EPEResult:
    """
    Compute per-pixel Endpoint Error (EPE) and mean EPE over valid pixels.

    Args:
        pred_flow: Predicted flow, [2, H, W], [H, W, 2], [B, 2, H, W], or [B, H, W, 2].
        gt_flow: Ground truth flow, same format as pred_flow.
        valid_mask: Optional boolean mask [H, W] or [B, H, W].

    Returns:
        EPEResult namedtuple with:
            epe_map: [H, W] or [B, H, W] per-pixel L2 error array.
            mean_epe: float mean EPE over valid pixels (nan if 0 valid pixels).
    """
    pred = normalize_flow_shape(to_numpy(pred_flow))
    gt = normalize_flow_shape(to_numpy(gt_flow))

    if pred.shape != gt.shape:
        raise ValueError(f"Flow shape mismatch: pred={pred.shape}, gt={gt.shape}")

    diff = pred - gt
    epe_map = np.sqrt(np.sum(diff ** 2, axis=-1)).astype(np.float32)

    valid = np.isfinite(epe_map) & np.all(np.isfinite(gt), axis=-1)
    if valid_mask is not None:
        v_mask = normalize_map_shape(
            to_numpy(valid_mask).astype(bool),
            epe_map.shape
        )
        valid = valid & v_mask

    if np.any(valid):
        mean_epe = float(np.mean(epe_map[valid]))
    else:
        mean_epe = float("nan")

    return EPEResult(epe_map=epe_map, mean_epe=mean_epe)


# =====================================================================
# 2. Outlier Rates (PX-1, PX-3, PX-5)
# =====================================================================

def compute_outlier_rates(
    pred_flow: Union[torch.Tensor, np.ndarray],
    gt_flow: Union[torch.Tensor, np.ndarray],
    thresholds: List[float] = [1.0, 3.0, 5.0],
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Compute optical-flow outlier rates (percentages of valid pixels with EPE > threshold).

    Args:
        pred_flow: Predicted flow.
        gt_flow: Ground-truth flow.
        thresholds: List of pixel error thresholds (default [1.0, 3.0, 5.0]).
        valid_mask: Optional valid pixel mask.

    Returns:
        Dict mapping threshold labels (e.g. 'PX-1', 'PX-3', 'PX-5' and 'px1', 'px3', 'px5')
        to outlier percentages in [0.0, 100.0].
    """
    pred = normalize_flow_shape(to_numpy(pred_flow))
    gt = normalize_flow_shape(to_numpy(gt_flow))

    if pred.shape != gt.shape:
        raise ValueError(f"Flow shape mismatch: pred={pred.shape}, gt={gt.shape}")

    diff = pred - gt
    epe = np.sqrt(np.sum(diff ** 2, axis=-1))

    valid = np.isfinite(epe) & np.all(np.isfinite(gt), axis=-1)
    if valid_mask is not None:
        v_mask = normalize_map_shape(to_numpy(valid_mask).astype(bool), epe.shape)
        valid = valid & v_mask

    valid_epe = epe[valid]
    outcomes: Dict[str, float] = {}

    if len(valid_epe) == 0:
        for th in thresholds:
            lbl = f"PX-{int(th) if float(th).is_integer() else th}"
            outcomes[lbl] = float("nan")
            outcomes[lbl.lower().replace("-", "")] = float("nan")
        return outcomes

    for th in thresholds:
        rate_pct = float(np.mean(valid_epe > th) * 100.0)
        lbl = f"PX-{int(th) if float(th).is_integer() else th}"
        outcomes[lbl] = rate_pct
        outcomes[lbl.lower().replace("-", "")] = rate_pct

    return outcomes


# =====================================================================
# 3. KITTI Fl-all Metric
# =====================================================================

def compute_kitti_fl_all(
    pred_flow: Union[torch.Tensor, np.ndarray],
    gt_flow: Union[torch.Tensor, np.ndarray],
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> float:
    """
    Compute the KITTI optical flow outlier percentage (Fl-all).

    An optical flow estimate is an outlier if:
        EPE > 3.0 px AND EPE > 0.05 * ||gt_flow||_2.

    This formulation avoids division by zero on static pixels (||gt|| == 0).

    Args:
        pred_flow: Predicted flow.
        gt_flow: Ground truth flow.
        valid_mask: Optional valid pixel mask.

    Returns:
        Fl-all outlier percentage in [0.0, 100.0].
    """
    pred = normalize_flow_shape(to_numpy(pred_flow))
    gt = normalize_flow_shape(to_numpy(gt_flow))

    if pred.shape != gt.shape:
        raise ValueError(f"Flow shape mismatch: pred={pred.shape}, gt={gt.shape}")

    diff = pred - gt
    epe = np.sqrt(np.sum(diff ** 2, axis=-1))
    gt_norm = np.sqrt(np.sum(gt ** 2, axis=-1))

    valid = np.isfinite(epe) & np.all(np.isfinite(gt), axis=-1)
    if valid_mask is not None:
        v_mask = normalize_map_shape(to_numpy(valid_mask).astype(bool), epe.shape)
        valid = valid & v_mask

    if not np.any(valid):
        return float("nan")

    outlier_condition = (epe > 3.0) & (epe > 0.05 * gt_norm)
    fl_all = float(np.mean(outlier_condition[valid]) * 100.0)
    return fl_all


# =====================================================================
# 4. Regional EPE & Observability Error Gap
# =====================================================================

def compute_regional_epe(
    pred_flow: Union[torch.Tensor, np.ndarray],
    gt_flow: Union[torch.Tensor, np.ndarray],
    low_obs_mask: Union[torch.Tensor, np.ndarray],
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    low_obs_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute EPE conditioned on observability:
        - EPE_low_obs: Mean EPE in low-observability regions.
        - EPE_obs: Mean EPE in observable regions.
        - rho_obs_gap: Observability error gap ratio = EPE_low_obs / EPE_obs.

    Args:
        pred_flow: Predicted optical flow.
        gt_flow: Ground truth optical flow.
        low_obs_mask: Boolean mask (True = low-obs) or continuous M_obs map in [0, 1].
                      If continuous or float, pixels with M_obs < low_obs_threshold
                      are considered low-observability.
        valid_mask: Optional valid pixel mask.
        low_obs_threshold: Threshold to binarize continuous observability maps.

    Returns:
        Dict with keys:
            'epe_low_obs': Mean EPE in low-obs region.
            'epe_obs': Mean EPE in observable region.
            'rho_obs_gap': Error gap ratio (epe_low_obs / epe_obs).
            'num_low_obs_pixels': Count of valid low-obs pixels.
            'num_obs_pixels': Count of valid observable pixels.
    """
    pred = normalize_flow_shape(to_numpy(pred_flow))
    gt = normalize_flow_shape(to_numpy(gt_flow))

    diff = pred - gt
    epe = np.sqrt(np.sum(diff ** 2, axis=-1))

    valid = np.isfinite(epe) & np.all(np.isfinite(gt), axis=-1)
    if valid_mask is not None:
        v_mask = normalize_map_shape(to_numpy(valid_mask).astype(bool), epe.shape)
        valid = valid & v_mask

    raw_mask = to_numpy(low_obs_mask)
    if isinstance(low_obs_mask, torch.Tensor) and low_obs_mask.dtype == torch.bool:
        is_low = raw_mask.astype(bool)
    elif raw_mask.dtype == bool:
        is_low = raw_mask
    elif np.issubdtype(raw_mask.dtype, np.floating):
        is_low = raw_mask < low_obs_threshold
    else:
        is_low = raw_mask > 0

    is_low = normalize_map_shape(is_low, epe.shape)

    valid_low = valid & is_low
    valid_obs = valid & (~is_low)

    n_low = int(np.sum(valid_low))
    n_obs = int(np.sum(valid_obs))

    epe_low_obs = float(np.mean(epe[valid_low])) if n_low > 0 else float("nan")
    epe_obs = float(np.mean(epe[valid_obs])) if n_obs > 0 else float("nan")

    if np.isnan(epe_low_obs) or np.isnan(epe_obs):
        rho_obs_gap = float("nan")
    elif epe_obs == 0.0:
        rho_obs_gap = float("inf") if epe_low_obs > 0.0 else 1.0
    else:
        rho_obs_gap = float(epe_low_obs / epe_obs)

    return {
        "epe_low_obs": epe_low_obs,
        "epe_obs": epe_obs,
        "rho_obs_gap": rho_obs_gap,
        "num_low_obs_pixels": n_low,
        "num_obs_pixels": n_obs,
        # Uppercase aliases matching mathematical specification
        "EPE_low_obs": epe_low_obs,
        "EPE_obs": epe_obs,
    }


# =====================================================================
# 5. Observability Map Verification Metrics
# =====================================================================

def compute_observability_metrics(
    pred_m_obs: Union[torch.Tensor, np.ndarray],
    gt_m_obs: Union[torch.Tensor, np.ndarray],
    low_obs_threshold: float = 0.5,
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Compute calibration and alignment metrics between predicted M_obs and target M_obs_gt:
        - PR-AUC: Area under Precision-Recall curve for detecting low-observability.
        - ROC-AUC: Receiver Operating Characteristic AUC for low-observability detection.
        - optimal_f1: Maximum achievable F1 score across all prediction thresholds.
        - optimal_threshold: Score threshold yielding optimal F1.
        - mse: Continuous Mean Squared Error between pred_m_obs and gt_m_obs.
        - pearson_corr: Pearson correlation coefficient.
        - spearman_corr: Spearman rank correlation coefficient.

    Low observability corresponds to M_obs < low_obs_threshold.
    The predicted low-observability score is (1.0 - pred_m_obs).

    Args:
        pred_m_obs: Predicted continuous observability map in [0, 1].
        gt_m_obs: Ground truth continuous observability map in [0, 1].
        low_obs_threshold: Threshold defining low-observability event.
        valid_mask: Optional valid pixel mask.

    Returns:
        Dict with metrics: 'roc_auc', 'pr_auc', 'optimal_f1', 'optimal_threshold',
                           'mse', 'pearson_corr', 'spearman_corr'.
    """
    pred_raw = to_numpy(pred_m_obs)
    gt_raw = to_numpy(gt_m_obs)

    if pred_raw.shape != gt_raw.shape:
        # Try squeezing matching shapes
        pred_raw = np.squeeze(pred_raw)
        gt_raw = np.squeeze(gt_raw)

    if pred_raw.shape != gt_raw.shape:
        raise ValueError(f"Observability shape mismatch: pred={pred_raw.shape}, gt={gt_raw.shape}")

    valid = np.isfinite(pred_raw) & np.isfinite(gt_raw)
    if valid_mask is not None:
        v_mask = normalize_map_shape(to_numpy(valid_mask).astype(bool), pred_raw.shape)
        valid = valid & v_mask

    y_pred = pred_raw[valid].ravel()
    y_true = gt_raw[valid].ravel()

    if len(y_true) == 0:
        return {
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "optimal_f1": float("nan"),
            "optimal_threshold": float("nan"),
            "mse": float("nan"),
            "pearson_corr": float("nan"),
            "spearman_corr": float("nan"),
        }

    # Continuous MSE
    mse = float(np.mean((y_pred - y_true) ** 2))

    # Pearson correlation
    std_p = np.std(y_pred)
    std_t = np.std(y_true)
    if std_p > 1e-8 and std_t > 1e-8:
        pearson_val = float(np.corrcoef(y_pred, y_true)[0, 1])
        if np.isnan(pearson_val):
            pearson_corr = float("nan")
        else:
            pearson_corr = pearson_val
    else:
        pearson_corr = float("nan")

    # Spearman rank correlation
    if std_p > 1e-8 and std_t > 1e-8:
        try:
            sp_res = scipy.stats.spearmanr(y_pred, y_true)
            spearman_val = getattr(sp_res, "statistic", sp_res[0])
            spearman_corr = float(spearman_val) if not np.isnan(spearman_val) else float("nan")
        except Exception:
            spearman_corr = float("nan")
    else:
        spearman_corr = float("nan")

    # Binary targets for low observability (where M_obs < threshold)
    binary_gt = (y_true < low_obs_threshold).astype(int)
    low_obs_score = (1.0 - y_pred).astype(np.float64)

    n_pos = int(np.sum(binary_gt))
    n_neg = int(len(binary_gt) - n_pos)

    # Edge case: single class present
    if n_pos == 0 or n_neg == 0:
        return {
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "optimal_f1": float("nan"),
            "optimal_threshold": float("nan"),
            "mse": mse,
            "pearson_corr": pearson_corr,
            "spearman_corr": spearman_corr,
            "ROC-AUC": float("nan"),
            "PR-AUC": float("nan"),
            "optimal_F1": float("nan"),
        }

    # 1. ROC-AUC
    if _HAS_SKLEARN:
        try:
            roc_auc = float(roc_auc_score(binary_gt, low_obs_score))
        except Exception:
            ranks = scipy.stats.rankdata(low_obs_score)
            sum_ranks_pos = float(np.sum(ranks[binary_gt == 1]))
            u_stat = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
            roc_auc = float(u_stat / (n_pos * n_neg))
    else:
        # Exact Mann-Whitney U statistic with average tie ranks (O(N log N))
        ranks = scipy.stats.rankdata(low_obs_score)
        sum_ranks_pos = float(np.sum(ranks[binary_gt == 1]))
        u_stat = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
        roc_auc = float(u_stat / (n_pos * n_neg))

    # 2. PR-AUC and Optimal F1
    # Sort descending
    desc_order = np.argsort(low_obs_score)[::-1]
    y_sorted = binary_gt[desc_order]
    scores_sorted = low_obs_score[desc_order]

    # Group duplicate thresholds to avoid arbitrary ordering of ties
    distinct_mask = np.empty(len(scores_sorted), dtype=bool)
    distinct_mask[:-1] = scores_sorted[1:] != scores_sorted[:-1]
    distinct_mask[-1] = True
    distinct_indices = np.where(distinct_mask)[0]

    # Cumulative true positives and false positives
    tp_all = np.cumsum(y_sorted)
    fp_all = np.cumsum(1 - y_sorted)

    tp_distinct = tp_all[distinct_indices]
    fp_distinct = fp_all[distinct_indices]
    scores_distinct = scores_sorted[distinct_indices]

    precision = tp_distinct / (tp_distinct + fp_distinct)
    recall = tp_distinct / n_pos

    if _HAS_SKLEARN:
        try:
            pr_auc = float(average_precision_score(binary_gt, low_obs_score))
        except Exception:
            recall_prev = np.r_[0.0, recall[:-1]]
            pr_auc = float(np.sum((recall - recall_prev) * precision))
    else:
        recall_prev = np.r_[0.0, recall[:-1]]
        pr_auc = float(np.sum((recall - recall_prev) * precision))

    # Optimal F1 search over distinct valid thresholds
    denom = precision + recall
    f1_scores = np.where(denom > 0, (2.0 * precision * recall) / np.maximum(denom, 1e-12), 0.0)
    best_idx = int(np.argmax(f1_scores))
    optimal_f1 = float(f1_scores[best_idx])
    optimal_threshold = float(scores_distinct[best_idx])

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "optimal_f1": optimal_f1,
        "optimal_threshold": optimal_threshold,
        "mse": mse,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr,
        # Standard notation aliases
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "optimal_F1": optimal_f1,
    }


# =====================================================================
# 6. Area Under Sparsification Error (AUSE)
# =====================================================================

def compute_ause(
    pred_flow: Union[torch.Tensor, np.ndarray],
    gt_flow: Union[torch.Tensor, np.ndarray],
    uncertainty: Union[torch.Tensor, np.ndarray],
    p_max: float = 0.95,
    num_bins: int = 20,
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> AUSEResult:
    """
    Compute the Area Under Sparsification Error (AUSE) and Oracle curve.

    Sparsification removes fractions p in [0, p_max] of pixels with the highest
    uncertainty, measuring the mean EPE of the remaining pixels. A well-calibrated
    uncertainty measure will monotonically reduce EPE as uncertain pixels are removed.

    Args:
        pred_flow: Predicted flow.
        gt_flow: Ground-truth flow.
        uncertainty: Per-pixel uncertainty map (higher = more uncertain).
        p_max: Maximum removal fraction (default 0.95).
        num_bins: Number of evaluation points along the curve (default 20).
        valid_mask: Optional valid pixel mask.

    Returns:
        AUSEResult dict with keys:
            'ause': Area under (model - oracle) sparsification curve.
            'ause_norm': AUSE normalized by oracle area.
            'aue_model': Area under model sparsification curve.
            'aue_oracle': Area under oracle sparsification curve.
            'fractions': Evaluated removal fractions.
            'model_curve': Mean EPE at each removal fraction for model.
            'oracle_curve': Mean EPE at each removal fraction for oracle.
    """
    pred = normalize_flow_shape(to_numpy(pred_flow))
    gt = normalize_flow_shape(to_numpy(gt_flow))

    diff = pred - gt
    epe = np.sqrt(np.sum(diff ** 2, axis=-1))

    unc = to_numpy(uncertainty)
    unc = normalize_map_shape(unc, epe.shape)

    valid = np.isfinite(epe) & np.isfinite(unc) & np.all(np.isfinite(gt), axis=-1)
    if valid_mask is not None:
        v_mask = normalize_map_shape(to_numpy(valid_mask).astype(bool), epe.shape)
        valid = valid & v_mask

    fractions = np.linspace(0.0, p_max, num_bins, dtype=np.float32)

    if not np.any(valid):
        nan_curve = np.full(num_bins, np.nan, dtype=np.float32)
        return AUSEResult({
            "ause": float("nan"),
            "ause_norm": float("nan"),
            "aue_model": float("nan"),
            "aue_oracle": float("nan"),
            "fractions": fractions,
            "model_curve": nan_curve,
            "oracle_curve": nan_curve,
        })

    epe_vals = epe[valid].ravel().astype(np.float64)
    unc_vals = unc[valid].ravel().astype(np.float64)
    n_pixels = len(epe_vals)

    # Sort pixels descending
    model_order = np.argsort(unc_vals)[::-1]
    oracle_order = np.argsort(epe_vals)[::-1]

    epe_by_model = epe_vals[model_order]
    epe_by_oracle = epe_vals[oracle_order]

    # Use float64 cumulative sums for O(1) interval queries with high numerical precision
    total_model_sum = float(np.sum(epe_by_model))
    total_oracle_sum = float(np.sum(epe_by_oracle))
    cumsum_model = np.cumsum(epe_by_model, dtype=np.float64)
    cumsum_oracle = np.cumsum(epe_by_oracle, dtype=np.float64)

    model_curve = np.zeros(num_bins, dtype=np.float32)
    oracle_curve = np.zeros(num_bins, dtype=np.float32)

    for i, p in enumerate(fractions):
        k = int(np.floor(p * n_pixels))
        rem = n_pixels - k
        if rem <= 0:
            model_curve[i] = 0.0
            oracle_curve[i] = 0.0
        elif k == 0:
            model_curve[i] = float(total_model_sum / n_pixels)
            oracle_curve[i] = float(total_oracle_sum / n_pixels)
        else:
            model_curve[i] = float(max(0.0, total_model_sum - cumsum_model[k - 1]) / rem)
            oracle_curve[i] = float(max(0.0, total_oracle_sum - cumsum_oracle[k - 1]) / rem)

    # Integration via trapezoidal rule
    aue_model = trapezoid_integral(model_curve, fractions)
    aue_oracle = trapezoid_integral(oracle_curve, fractions)
    ause = float(aue_model - aue_oracle)

    if aue_oracle > 1e-8:
        ause_norm = float(ause / aue_oracle)
    elif abs(ause) <= 1e-8:
        ause_norm = 0.0
    else:
        ause_norm = float("nan")

    return AUSEResult({
        "ause": ause,
        "ause_norm": ause_norm,
        "aue_model": aue_model,
        "aue_oracle": aue_oracle,
        "fractions": fractions,
        "model_curve": model_curve,
        "oracle_curve": oracle_curve,
    })


# =====================================================================
# 7. Uncertainty Contrast Ratio (rho_sigma)
# =====================================================================

def compute_uncertainty_contrast(
    uncertainty: Union[torch.Tensor, np.ndarray],
    low_obs_mask: Union[torch.Tensor, np.ndarray],
    valid_mask: Optional[Union[torch.Tensor, np.ndarray]] = None,
    low_obs_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute mean uncertainty in low-observability vs observable regions and the contrast ratio:
        rho_sigma = u_low_obs / u_obs.

    A ratio rho_sigma > 1 indicates that the network assigns higher uncertainty
    to poorly observable regions, confirming proper calibration under darkness.

    Args:
        uncertainty: Per-pixel uncertainty map.
        low_obs_mask: Boolean mask or continuous M_obs map.
        valid_mask: Optional valid pixel mask.
        low_obs_threshold: Threshold to binarize continuous maps.

    Returns:
        Dict with keys:
            'u_low_obs': Mean uncertainty in low-obs region.
            'u_obs': Mean uncertainty in observable region.
            'rho_sigma': Contrast ratio (u_low_obs / u_obs).
    """
    unc = to_numpy(uncertainty)
    valid = np.isfinite(unc)

    if valid_mask is not None:
        v_mask = normalize_map_shape(to_numpy(valid_mask).astype(bool), unc.shape)
        valid = valid & v_mask

    raw_mask = to_numpy(low_obs_mask)
    if isinstance(low_obs_mask, torch.Tensor) and low_obs_mask.dtype == torch.bool:
        is_low = raw_mask.astype(bool)
    elif raw_mask.dtype == bool:
        is_low = raw_mask
    elif np.issubdtype(raw_mask.dtype, np.floating):
        is_low = raw_mask < low_obs_threshold
    else:
        is_low = raw_mask > 0

    is_low = normalize_map_shape(is_low, unc.shape)

    valid_low = valid & is_low
    valid_obs = valid & (~is_low)

    n_low = np.sum(valid_low)
    n_obs = np.sum(valid_obs)

    u_low_obs = float(np.mean(unc[valid_low])) if n_low > 0 else float("nan")
    u_obs = float(np.mean(unc[valid_obs])) if n_obs > 0 else float("nan")

    if np.isnan(u_low_obs) or np.isnan(u_obs):
        rho_sigma = float("nan")
    elif u_obs == 0.0:
        rho_sigma = float("inf") if u_low_obs > 0.0 else 1.0
    else:
        rho_sigma = float(u_low_obs / u_obs)

    return {
        "u_low_obs": u_low_obs,
        "u_obs": u_obs,
        "rho_sigma": rho_sigma,
        "contrast_ratio": rho_sigma,
    }


# =====================================================================
# 8. Paired Bootstrap Confidence Interval
# =====================================================================

def paired_bootstrap_ci(
    errors_model: Union[torch.Tensor, np.ndarray, List[float]],
    errors_baseline: Union[torch.Tensor, np.ndarray, List[float]],
    num_samples: int = 10000,
    alpha: float = 0.05,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Compute the paired difference bootstrap confidence interval:
        diff = errors_model - errors_baseline.

    Negative mean_diff indicates that the proposed model achieved lower error.

    Args:
        errors_model: Errors (e.g. sample EPEs) from the proposed model.
        errors_baseline: Corresponding paired errors from the baseline model.
        num_samples: Number of bootstrap iterations (default 10,000).
        alpha: Significance level (default 0.05 for 95% CI).
        seed: Random seed for reproducibility.

    Returns:
        Dict with keys:
            'mean_diff': Empirical mean paired difference.
            'ci_lower': Lower bound of (1 - alpha) bootstrap confidence interval.
            'ci_upper': Upper bound of (1 - alpha) bootstrap confidence interval.
            'std_err': Bootstrap standard error.
            'p_value': Two-sided bootstrap p-value testing H0: mean_diff == 0.
            'alpha': alpha level used.
            'num_samples': number of bootstrap samples.
    """
    em = to_numpy(errors_model).ravel()
    eb = to_numpy(errors_baseline).ravel()

    if len(em) != len(eb):
        raise ValueError(f"Paired error length mismatch: {len(em)} vs {len(eb)}")

    finite_mask = np.isfinite(em) & np.isfinite(eb)
    d = em[finite_mask] - eb[finite_mask]
    n = len(d)

    if n == 0:
        return {
            "mean_diff": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
            "std_err": float("nan"),
            "p_value": float("nan"),
            "alpha": alpha,
            "num_samples": num_samples,
        }

    mean_diff = float(np.mean(d))

    if n == 1:
        return {
            "mean_diff": mean_diff,
            "ci_lower": mean_diff,
            "ci_upper": mean_diff,
            "std_err": 0.0,
            "p_value": 1.0,
            "alpha": alpha,
            "num_samples": num_samples,
        }

    rng = np.random.default_rng(seed)

    # Chunked resampling to avoid OOM when n is large
    # Target max memory per chunk: ~16MB (2 million int64 elements)
    max_chunk_elements = 2_000_000
    chunk_size = max(1, min(num_samples, max_chunk_elements // max(n, 1)))

    boot_means = np.empty(num_samples, dtype=np.float64)
    samples_done = 0

    while samples_done < num_samples:
        current_chunk = min(chunk_size, num_samples - samples_done)
        idx = rng.integers(0, n, size=(current_chunk, n))
        boot_means[samples_done : samples_done + current_chunk] = np.mean(d[idx], axis=1)
        samples_done += current_chunk

    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    ci_lower = float(np.percentile(boot_means, lower_pct))
    ci_upper = float(np.percentile(boot_means, upper_pct))
    std_err = float(np.std(boot_means))

    # Two-sided empirical p-value testing H0: diff == 0
    p_less = float(np.mean(boot_means <= 0))
    p_greater = float(np.mean(boot_means >= 0))
    p_value = float(2.0 * min(p_less, p_greater))
    p_value = min(1.0, max(0.0, p_value))

    return {
        "mean_diff": mean_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "std_err": std_err,
        "p_value": p_value,
        "alpha": alpha,
        "num_samples": num_samples,
    }
