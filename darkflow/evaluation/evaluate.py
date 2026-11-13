"""
DarkFlow-X Model & Baseline Evaluation Suite
===========================================

Command-line interface and evaluation engine for benchmarking DarkFlow-X
and baseline SEA-RAFT across adverse illumination splits and scenes.

Features:
    - Evaluates optical flow (EPE, KITTI Fl-all, PX-1/3/5 outlier rates).
    - Regional analysis (EPE in low-observability vs observable regions).
    - Observability map verification (ROC-AUC, PR-AUC, optimal F1, MSE, Pearson).
    - Uncertainty calibration (AUSE sparsification curve and contrast ratio).
    - Statistical testing: Paired bootstrap confidence interval of model differences.
    - Aggregation overall, per-severity, and per-scene.
    - Publication-ready ASCII / Markdown summary comparison tables.
    - Structured JSON output for downstream logging and plotting.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from darkflow.evaluation.metrics import (
    compute_ause,
    compute_epe,
    compute_kitti_fl_all,
    compute_observability_metrics,
    compute_outlier_rates,
    compute_regional_epe,
    compute_uncertainty_contrast,
    paired_bootstrap_ci,
)
from darkflow.models.flow_refinement_net import FlowRefinementNet
from darkflow.models.observability_net import ObservabilityNet
from darkflow.training.dataset import DarkFlowTrainingDataset


# =====================================================================
# Device & Config Helpers
# =====================================================================

def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r") as f:
        return yaml.safe_load(f)


def choose_device(requested_device: Optional[str] = None, config: Optional[Dict] = None) -> torch.device:
    """Select device safely with fallback to CPU. Accepts any torch device string."""
    if requested_device is not None:
        target = requested_device
    elif config is not None and "training" in config:
        target = str(config["training"].get("device", "cpu"))
    else:
        target = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        dev = torch.device(target)
        if dev.type == "cuda" and not torch.cuda.is_available():
            print(f"WARNING: CUDA device '{target}' requested but CUDA unavailable. Falling back to CPU.", file=sys.stderr)
            return torch.device("cpu")
        if dev.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            print(f"WARNING: MPS device '{target}' requested but MPS unavailable. Falling back to CPU.", file=sys.stderr)
            return torch.device("cpu")
        return dev
    except Exception:
        print(f"WARNING: Invalid device specification '{target}'. Falling back to CPU.", file=sys.stderr)
        return torch.device("cpu")


def load_checkpoint_models(
    checkpoint_path: str | Path,
    device: torch.device,
    gate_power: Optional[float] = None,
) -> Tuple[ObservabilityNet, FlowRefinementNet, Dict[str, Any]]:
    """
    Load ObservabilityNet and FlowRefinementNet from checkpoint file.
    Supports checkpoints saved directly or via DataParallel (strips 'module.' prefix).
    """
    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device)

    def _extract_state_dict(sd_candidate: Any) -> Dict[str, Any]:
        if isinstance(sd_candidate, dict):
            # Strip potential DataParallel 'module.' prefixes
            return {(k[7:] if k.startswith("module.") else k): v for k, v in sd_candidate.items()}
        return sd_candidate

    effective_gate_power = gate_power
    if effective_gate_power is None:
        effective_gate_power = checkpoint.get("gate_power")
    if effective_gate_power is None and "config" in checkpoint and isinstance(checkpoint["config"], dict):
        effective_gate_power = checkpoint["config"].get("training", {}).get("gate_power")
    if effective_gate_power is None:
        effective_gate_power = 1.0

    obs_net = ObservabilityNet(in_channels=2).to(device)
    flow_net = FlowRefinementNet(
        in_channels=5,
        out_channels=2,
        gate_power=float(effective_gate_power),
    ).to(device)

    obs_sd = checkpoint.get("observability_net") or checkpoint.get("obs_net")
    if obs_sd is not None:
        obs_net.load_state_dict(_extract_state_dict(obs_sd))
    else:
        raise KeyError(f"Checkpoint at {path} is missing 'observability_net' state dict.")

    flow_sd = checkpoint.get("flow_refinement_net") or checkpoint.get("flow_net")
    if flow_sd is not None:
        flow_net.load_state_dict(_extract_state_dict(flow_sd))
    else:
        raise KeyError(f"Checkpoint at {path} is missing 'flow_refinement_net' state dict.")

    obs_net.eval()
    flow_net.eval()

    return obs_net, flow_net, checkpoint


# =====================================================================
# Aggregation Helpers
# =====================================================================

def aggregate_scalar_metrics(records: List[Dict[str, Any]], evaluated_model: bool, evaluated_baseline: bool) -> Dict[str, Any]:
    """Compute mean metrics over a list of per-sample records."""
    if not records:
        return {}

    summary: Dict[str, Any] = {"count": len(records)}

    if evaluated_model:
        model_epes = [r["model"]["mean_epe"] for r in records if not np.isnan(r["model"]["mean_epe"])]
        model_fls = [r["model"]["fl_all"] for r in records if not np.isnan(r["model"]["fl_all"])]
        model_px1 = [r["model"]["outliers"]["PX-1"] for r in records if not np.isnan(r["model"]["outliers"]["PX-1"])]
        model_px3 = [r["model"]["outliers"]["PX-3"] for r in records if not np.isnan(r["model"]["outliers"]["PX-3"])]
        model_px5 = [r["model"]["outliers"]["PX-5"] for r in records if not np.isnan(r["model"]["outliers"]["PX-5"])]
        model_low_obs = [r["model"]["regional"]["epe_low_obs"] for r in records if not np.isnan(r["model"]["regional"]["epe_low_obs"])]
        model_obs = [r["model"]["regional"]["epe_obs"] for r in records if not np.isnan(r["model"]["regional"]["epe_obs"])]
        model_gap = [r["model"]["regional"]["rho_obs_gap"] for r in records if np.isfinite(r["model"]["regional"]["rho_obs_gap"])]

        # Observability metrics
        roc_aucs = [r["model"]["observability"]["roc_auc"] for r in records if not np.isnan(r["model"]["observability"]["roc_auc"])]
        pr_aucs = [r["model"]["observability"]["pr_auc"] for r in records if not np.isnan(r["model"]["observability"]["pr_auc"])]
        f1s = [r["model"]["observability"]["optimal_f1"] for r in records if not np.isnan(r["model"]["observability"]["optimal_f1"])]
        mses = [r["model"]["observability"]["mse"] for r in records if not np.isnan(r["model"]["observability"]["mse"])]
        pearsons = [r["model"]["observability"]["pearson_corr"] for r in records if not np.isnan(r["model"]["observability"]["pearson_corr"])]
        spearmans = [r["model"]["observability"]["spearman_corr"] for r in records if not np.isnan(r["model"]["observability"]["spearman_corr"])]

        # Uncertainty metrics
        auses = [r["model"]["ause"]["ause"] for r in records if not np.isnan(r["model"]["ause"]["ause"])]
        ause_norms = [r["model"]["ause"]["ause_norm"] for r in records if not np.isnan(r["model"]["ause"]["ause_norm"])]
        rho_sigmas = [r["model"]["uncertainty_contrast"]["rho_sigma"] for r in records if np.isfinite(r["model"]["uncertainty_contrast"]["rho_sigma"])]

        summary["model"] = {
            "mean_epe": float(np.mean(model_epes)) if model_epes else float("nan"),
            "fl_all": float(np.mean(model_fls)) if model_fls else float("nan"),
            "px1": float(np.mean(model_px1)) if model_px1 else float("nan"),
            "px3": float(np.mean(model_px3)) if model_px3 else float("nan"),
            "px5": float(np.mean(model_px5)) if model_px5 else float("nan"),
            "epe_low_obs": float(np.mean(model_low_obs)) if model_low_obs else float("nan"),
            "epe_obs": float(np.mean(model_obs)) if model_obs else float("nan"),
            "rho_obs_gap": float(np.mean(model_gap)) if model_gap else float("nan"),
            "roc_auc": float(np.mean(roc_aucs)) if roc_aucs else float("nan"),
            "pr_auc": float(np.mean(pr_aucs)) if pr_aucs else float("nan"),
            "optimal_f1": float(np.mean(f1s)) if f1s else float("nan"),
            "mse": float(np.mean(mses)) if mses else float("nan"),
            "pearson_corr": float(np.mean(pearsons)) if pearsons else float("nan"),
            "spearman_corr": float(np.mean(spearmans)) if spearmans else float("nan"),
            "ause": float(np.mean(auses)) if auses else float("nan"),
            "ause_norm": float(np.mean(ause_norms)) if ause_norms else float("nan"),
            "rho_sigma": float(np.mean(rho_sigmas)) if rho_sigmas else float("nan"),
        }

    if evaluated_baseline:
        base_epes = [r["baseline"]["mean_epe"] for r in records if not np.isnan(r["baseline"]["mean_epe"])]
        base_fls = [r["baseline"]["fl_all"] for r in records if not np.isnan(r["baseline"]["fl_all"])]
        base_px1 = [r["baseline"]["outliers"]["PX-1"] for r in records if not np.isnan(r["baseline"]["outliers"]["PX-1"])]
        base_px3 = [r["baseline"]["outliers"]["PX-3"] for r in records if not np.isnan(r["baseline"]["outliers"]["PX-3"])]
        base_px5 = [r["baseline"]["outliers"]["PX-5"] for r in records if not np.isnan(r["baseline"]["outliers"]["PX-5"])]
        base_low_obs = [r["baseline"]["regional"]["epe_low_obs"] for r in records if not np.isnan(r["baseline"]["regional"]["epe_low_obs"])]
        base_obs = [r["baseline"]["regional"]["epe_obs"] for r in records if not np.isnan(r["baseline"]["regional"]["epe_obs"])]
        base_gap = [r["baseline"]["regional"]["rho_obs_gap"] for r in records if np.isfinite(r["baseline"]["regional"]["rho_obs_gap"])]

        summary["baseline"] = {
            "mean_epe": float(np.mean(base_epes)) if base_epes else float("nan"),
            "fl_all": float(np.mean(base_fls)) if base_fls else float("nan"),
            "px1": float(np.mean(base_px1)) if base_px1 else float("nan"),
            "px3": float(np.mean(base_px3)) if base_px3 else float("nan"),
            "px5": float(np.mean(base_px5)) if base_px5 else float("nan"),
            "epe_low_obs": float(np.mean(base_low_obs)) if base_low_obs else float("nan"),
            "epe_obs": float(np.mean(base_obs)) if base_obs else float("nan"),
            "rho_obs_gap": float(np.mean(base_gap)) if base_gap else float("nan"),
        }

    if evaluated_model and evaluated_baseline:
        m_epe = summary["model"]["mean_epe"]
        b_epe = summary["baseline"]["mean_epe"]
        delta_epe = m_epe - b_epe if (not np.isnan(m_epe) and not np.isnan(b_epe)) else float("nan")
        pct_imp_epe = ((b_epe - m_epe) / b_epe * 100.0) if (b_epe > 0 and not np.isnan(b_epe)) else float("nan")

        m_fl = summary["model"]["fl_all"]
        b_fl = summary["baseline"]["fl_all"]
        delta_fl = m_fl - b_fl if (not np.isnan(m_fl) and not np.isnan(b_fl)) else float("nan")

        m_low = summary["model"]["epe_low_obs"]
        b_low = summary["baseline"]["epe_low_obs"]
        delta_low = m_low - b_low if (not np.isnan(m_low) and not np.isnan(b_low)) else float("nan")
        pct_imp_low = ((b_low - m_low) / b_low * 100.0) if (b_low > 0 and not np.isnan(b_low)) else float("nan")

        # Bootstrap confidence interval on paired EPE
        model_sample_epes = [r["model"]["mean_epe"] for r in records]
        base_sample_epes = [r["baseline"]["mean_epe"] for r in records]
        boot_ci = paired_bootstrap_ci(model_sample_epes, base_sample_epes, num_samples=5000)

        summary["comparison"] = {
            "delta_epe": delta_epe,
            "pct_improvement_epe": pct_imp_epe,
            "delta_fl_all": delta_fl,
            "delta_epe_low_obs": delta_low,
            "pct_improvement_low_obs": pct_imp_low,
            "bootstrap_ci": boot_ci,
        }

    return summary


# =====================================================================
# Markdown Summary Table Formatting
# =====================================================================

def fmt_f(val: Optional[float], decimals: int = 3, unit: str = "", sign: bool = False) -> str:
    """Format float cleanly, handling NaN, inf, and sign."""
    if val is None or np.isnan(val):
        return "N/A"
    if np.isinf(val):
        return "∞" if val > 0 else "-∞"
    prefix = "+" if sign and val > 0 else ""
    return f"{prefix}{val:.{decimals}f}{unit}"


def format_summary_table(
    overall: Dict[str, Any],
    by_severity: Dict[str, Dict[str, Any]],
    by_scene: Dict[str, Dict[str, Any]],
    evaluated_model: bool,
    evaluated_baseline: bool,
) -> str:
    """Format evaluation results as a clean Markdown table."""
    lines: List[str] = []

    lines.append("# DarkFlow-X Evaluation Report\n")

    # Table 1: Overall Summary
    lines.append("## Overall Metrics")
    if evaluated_model and evaluated_baseline:
        lines.append("| Metric | Baseline (SEA-RAFT) | DarkFlow-X | Delta (Δ) | % Improvement |")
        lines.append("|:---|:---:|:---:|:---:|:---:|")

        b = overall["baseline"]
        m = overall["model"]
        c = overall["comparison"]

        def fmt_row(name: str, b_val: float, m_val: float, unit: str = ""):
            d = m_val - b_val if not np.isnan(m_val) and not np.isnan(b_val) else float("nan")
            imp = ((b_val - m_val) / b_val * 100.0) if (b_val > 0 and not np.isnan(b_val)) else float("nan")
            b_str = fmt_f(b_val, 3, unit)
            m_str = fmt_f(m_val, 3, unit)
            d_str = fmt_f(d, 3, unit, sign=True)
            imp_str = fmt_f(imp, 2, "%", sign=True)
            return f"| {name} | {b_str} | {m_str} | {d_str} | **{imp_str}** |"

        lines.append(fmt_row("Mean EPE", b["mean_epe"], m["mean_epe"], " px"))
        lines.append(fmt_row("KITTI Fl-all", b["fl_all"], m["fl_all"], "%"))
        lines.append(fmt_row("Outlier PX-1", b["px1"], m["px1"], "%"))
        lines.append(fmt_row("Outlier PX-3", b["px3"], m["px3"], "%"))
        lines.append(fmt_row("Outlier PX-5", b["px5"], m["px5"], "%"))
        lines.append(fmt_row("EPE (Low Observability)", b["epe_low_obs"], m["epe_low_obs"], " px"))
        lines.append(fmt_row("EPE (Observable)", b["epe_obs"], m["epe_obs"], " px"))

        d_gap = m["rho_obs_gap"] - b["rho_obs_gap"] if not np.isnan(m["rho_obs_gap"]) and not np.isnan(b["rho_obs_gap"]) else float("nan")
        lines.append(f"| Observability Error Gap (ρ_gap) | {fmt_f(b['rho_obs_gap'], 3)} | {fmt_f(m['rho_obs_gap'], 3)} | {fmt_f(d_gap, 3, sign=True)} | N/A |")

        # Bootstrap CI row
        ci = c["bootstrap_ci"]
        ci_str = f"[{fmt_f(ci['ci_lower'], 3)}, {fmt_f(ci['ci_upper'], 3)}]" if not np.isnan(ci['ci_lower']) else "N/A"
        p_str = fmt_f(ci['p_value'], 4)
        mean_d_str = fmt_f(ci['mean_diff'], 3, sign=True)
        lines.append(f"| **Paired 95% Bootstrap CI (Δ EPE)** | — | — | **{mean_d_str}** | **{ci_str} (p={p_str})** |")

    elif evaluated_model:
        lines.append("| Metric | DarkFlow-X Value |")
        lines.append("|:---|:---:|")
        m = overall["model"]
        lines.append(f"| Mean EPE | {fmt_f(m['mean_epe'], 3, ' px')} |")
        lines.append(f"| KITTI Fl-all | {fmt_f(m['fl_all'], 2, '%')} |")
        lines.append(f"| Outlier PX-1 | {fmt_f(m['px1'], 2, '%')} |")
        lines.append(f"| Outlier PX-3 | {fmt_f(m['px3'], 2, '%')} |")
        lines.append(f"| Outlier PX-5 | {fmt_f(m['px5'], 2, '%')} |")
        lines.append(f"| EPE (Low Observability) | {fmt_f(m['epe_low_obs'], 3, ' px')} |")
        lines.append(f"| EPE (Observable) | {fmt_f(m['epe_obs'], 3, ' px')} |")
        lines.append(f"| Observability Error Gap (ρ_gap) | {fmt_f(m['rho_obs_gap'], 3)} |")
    else:
        lines.append("| Metric | Baseline SEA-RAFT Value |")
        lines.append("|:---|:---:|")
        b = overall["baseline"]
        lines.append(f"| Mean EPE | {fmt_f(b['mean_epe'], 3, ' px')} |")
        lines.append(f"| KITTI Fl-all | {fmt_f(b['fl_all'], 2, '%')} |")
        lines.append(f"| Outlier PX-1 | {fmt_f(b['px1'], 2, '%')} |")
        lines.append(f"| Outlier PX-3 | {fmt_f(b['px3'], 2, '%')} |")
        lines.append(f"| Outlier PX-5 | {fmt_f(b['px5'], 2, '%')} |")
        lines.append(f"| EPE (Low Observability) | {fmt_f(b['epe_low_obs'], 3, ' px')} |")
        lines.append(f"| EPE (Observable) | {fmt_f(b['epe_obs'], 3, ' px')} |")

    # Observability & Calibration Table (Model only)
    if evaluated_model:
        lines.append("\n## Observability Map & Uncertainty Calibration")
        lines.append("| Metric | Value | Description |")
        lines.append("|:---|:---:|:---|")
        m = overall["model"]
        lines.append(f"| ROC-AUC | {fmt_f(m['roc_auc'], 4)} | Low-observability discrimination (higher = better) |")
        lines.append(f"| PR-AUC | {fmt_f(m['pr_auc'], 4)} | Precision-Recall AUC for lost evidence detection |")
        lines.append(f"| Optimal F1 | {fmt_f(m['optimal_f1'], 4)} | Peak classification F1 on observability target |")
        lines.append(f"| Continuous MSE | {fmt_f(m['mse'], 4)} | M_obs prediction mean squared error |")
        lines.append(f"| Pearson Correlation | {fmt_f(m['pearson_corr'], 4)} | Linear correlation with target observability |")
        lines.append(f"| Spearman Rank Corr | {fmt_f(m['spearman_corr'], 4)} | Monotonic rank correlation |")
        lines.append(f"| AUSE | {fmt_f(m['ause'], 4)} | Area Under Sparsification Error (lower = better) |")
        lines.append(f"| AUSE (Normalized) | {fmt_f(m['ause_norm'], 4)} | Sparsification area normalized by oracle |")
        lines.append(f"| Uncertainty Contrast (ρ_σ) | {fmt_f(m['rho_sigma'], 3)} | Contrast ratio u_low_obs / u_obs (>1 = calibrated) |")

    # Table 2: Severity Breakdown
    if by_severity:
        lines.append("\n## Severity Breakdown")
        if evaluated_model and evaluated_baseline:
            lines.append("| Severity | Baseline EPE | DarkFlow-X EPE | Δ EPE | % Imp EPE | Baseline Fl-all | DarkFlow-X Fl-all | Base Low-Obs | DFX Low-Obs |")
            lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            for sev, stats in sorted(by_severity.items()):
                b = stats["baseline"]
                m = stats["model"]
                c = stats.get("comparison", {})
                d_epe = c.get("delta_epe", float("nan"))
                imp_epe = c.get("pct_improvement_epe", float("nan"))
                lines.append(
                    f"| {sev} | {fmt_f(b['mean_epe'], 3)} | {fmt_f(m['mean_epe'], 3)} | {fmt_f(d_epe, 3, sign=True)} | **{fmt_f(imp_epe, 1, '%', sign=True)}** | "
                    f"{fmt_f(b['fl_all'], 1, '%')} | {fmt_f(m['fl_all'], 1, '%')} | {fmt_f(b['epe_low_obs'], 3)} | {fmt_f(m['epe_low_obs'], 3)} |"
                )
        elif evaluated_model:
            lines.append("| Severity | Mean EPE | Fl-all | PX-3 | Low-Obs EPE | ρ_gap | AUSE | ρ_σ |")
            lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|")
            for sev, stats in sorted(by_severity.items()):
                m = stats["model"]
                lines.append(
                    f"| {sev} | {fmt_f(m['mean_epe'], 3)} | {fmt_f(m['fl_all'], 1, '%')} | {fmt_f(m['px3'], 1, '%')} | "
                    f"{fmt_f(m['epe_low_obs'], 3)} | {fmt_f(m['rho_obs_gap'], 2)} | {fmt_f(m['ause'], 4)} | {fmt_f(m['rho_sigma'], 2)} |"
                )
        else:
            lines.append("| Severity | Baseline EPE | Baseline Fl-all | PX-1 | PX-3 | Low-Obs EPE |")
            lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|")
            for sev, stats in sorted(by_severity.items()):
                b = stats["baseline"]
                lines.append(
                    f"| {sev} | {fmt_f(b['mean_epe'], 3)} | {fmt_f(b['fl_all'], 1, '%')} | {fmt_f(b['px1'], 1, '%')} | {fmt_f(b['px3'], 1, '%')} | {fmt_f(b['epe_low_obs'], 3)} |"
                )

    # Table 3: Scene Breakdown
    if by_scene:
        lines.append("\n## Per-Scene Breakdown")
        if evaluated_model and evaluated_baseline:
            lines.append("| Scene | Samples | Baseline EPE | DarkFlow-X EPE | Δ EPE | % Improvement |")
            lines.append("|:---|:---:|:---:|:---:|:---:|:---:|")
            for sc, stats in sorted(by_scene.items()):
                b = stats["baseline"]
                m = stats["model"]
                c = stats.get("comparison", {})
                d_epe = c.get("delta_epe", float("nan"))
                imp = c.get("pct_improvement_epe", float("nan"))
                lines.append(f"| {sc} | {stats['count']} | {fmt_f(b['mean_epe'], 3)} | {fmt_f(m['mean_epe'], 3)} | {fmt_f(d_epe, 3, sign=True)} | **{fmt_f(imp, 1, '%', sign=True)}** |")
        elif evaluated_model:
            lines.append("| Scene | Samples | Mean EPE | Fl-all | Low-Obs EPE |")
            lines.append("|:---|:---:|:---:|:---:|:---:|")
            for sc, stats in sorted(by_scene.items()):
                m = stats["model"]
                lines.append(f"| {sc} | {stats['count']} | {fmt_f(m['mean_epe'], 3)} | {fmt_f(m['fl_all'], 1, '%')} | {fmt_f(m['epe_low_obs'], 3)} |")
        else:
            lines.append("| Scene | Samples | Baseline EPE | Baseline Fl-all |")
            lines.append("|:---|:---:|:---:|:---:|")
            for sc, stats in sorted(by_scene.items()):
                b = stats["baseline"]
                lines.append(f"| {sc} | {stats['count']} | {fmt_f(b['mean_epe'], 3)} | {fmt_f(b['fl_all'], 1, '%')} |")

    return "\n".join(lines)


# =====================================================================
# JSON Serialization
# =====================================================================

def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert NumPy objects and NaNs for JSON compliance."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        if np.isnan(obj):
            return None
        if np.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# =====================================================================
# Main Evaluation Function
# =====================================================================

def run_evaluation(
    config_path: str = "darkflow/configs/darkflow.yaml",
    checkpoint_path: Optional[str] = None,
    split: str = "val",
    severities: Optional[List[str]] = None,
    baseline_searaft: bool = False,
    baseline_only: bool = False,
    device_name: Optional[str] = None,
    batch_size: int = 4,
    num_workers: int = 2,
    output_path: Optional[str] = None,
    low_obs_threshold: float = 0.5,
    ause_bins: int = 20,
    bootstrap_samples: int = 5000,
    gate_power: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run evaluation pipeline across the specified split.
    """
    config = load_config(config_path)
    device = choose_device(device_name, config)

    evaluated_model = not baseline_only
    evaluated_baseline = baseline_searaft or baseline_only

    if evaluated_model and checkpoint_path is None:
        raise ValueError("A checkpoint path must be provided when evaluating the model. Use --baseline-only to evaluate only SEA-RAFT.")

    print("=" * 65)
    print("DarkFlow-X Evaluation Engine")
    print("=" * 65)
    print(f"Split              : {split}")
    print(f"Device             : {device}")
    print(f"Batch size         : {batch_size}")
    print(f"Model evaluation   : {evaluated_model}")
    print(f"Baseline (SEA-RAFT): {evaluated_baseline}")
    if evaluated_model:
        print(f"Checkpoint         : {checkpoint_path}")
    print("=" * 65)

    # 1. Models setup
    obs_net: Optional[ObservabilityNet] = None
    flow_net: Optional[FlowRefinementNet] = None
    if evaluated_model:
        assert checkpoint_path is not None
        obs_net, flow_net, _ = load_checkpoint_models(checkpoint_path, device, gate_power=gate_power)
        print(f"Models loaded successfully (Gate Power: {flow_net.gate_power}).")

    # 2. Dataset and loader
    dataset = DarkFlowTrainingDataset(
        config_path=config_path,
        split=split,
        severities=severities,
    )
    print(f"Loaded {len(dataset)} samples for evaluation.")

    if len(dataset) == 0:
        raise RuntimeError(f"No evaluation samples found for split '{split}' with severities {severities}.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # 3. Iteration and metric collection
    sample_records: List[Dict[str, Any]] = []

    print("\nRunning evaluation passes...")
    for batch_idx, batch in enumerate(loader):
        f_sea = batch["f_sea"].to(device)
        gradient = batch["gradient"].to(device)
        localised_norm = batch["localised_norm"].to(device)
        m_obs_gt = batch["m_obs_gt"].to(device)
        flow_gt = batch["flow_gt"].to(device)

        batch_severities = batch["severity"]
        batch_scenes = batch["scene"]
        batch_pairs = batch["pair"]
        current_bs = flow_gt.shape[0]

        m_obs_pred: Optional[torch.Tensor] = None
        f_pred: Optional[torch.Tensor] = None

        if evaluated_model:
            assert obs_net is not None and flow_net is not None
            with torch.no_grad():
                obs_input = torch.cat([gradient, localised_norm], dim=1)
                m_obs_pred = obs_net(obs_input)
                f_pred = flow_net(
                    f_sea=f_sea,
                    gradient=gradient,
                    localised_norm=localised_norm,
                    m_obs_pred=m_obs_pred,
                )

        # Process per sample in batch
        for i in range(current_bs):
            sev = batch_severities[i]
            sc = batch_scenes[i]
            pair_name = batch_pairs[i]

            gt_f = flow_gt[i].cpu().numpy()
            gt_m = m_obs_gt[i, 0].cpu().numpy()
            low_obs_mask = (gt_m < low_obs_threshold)

            record: Dict[str, Any] = {
                "severity": sev,
                "scene": sc,
                "pair": pair_name,
            }

            if evaluated_model:
                assert f_pred is not None and m_obs_pred is not None
                pred_f = f_pred[i].cpu().numpy()
                pred_m = m_obs_pred[i, 0].cpu().numpy()
                uncertainty = 1.0 - pred_m

                epe_res = compute_epe(pred_f, gt_f)
                outliers = compute_outlier_rates(pred_f, gt_f)
                fl_all = compute_kitti_fl_all(pred_f, gt_f)
                regional = compute_regional_epe(pred_f, gt_f, low_obs_mask=low_obs_mask)
                obs_metrics = compute_observability_metrics(
                    pred_m, gt_m, low_obs_threshold=low_obs_threshold
                )
                ause_res = compute_ause(pred_f, gt_f, uncertainty, num_bins=ause_bins)
                u_contrast = compute_uncertainty_contrast(
                    uncertainty, low_obs_mask=low_obs_mask
                )

                record["model"] = {
                    "mean_epe": epe_res.mean_epe,
                    "fl_all": fl_all,
                    "outliers": outliers,
                    "regional": regional,
                    "observability": obs_metrics,
                    "ause": {
                        "ause": ause_res.ause,
                        "ause_norm": ause_res.ause_norm,
                        "aue_model": ause_res.aue_model,
                        "aue_oracle": ause_res.aue_oracle,
                    },
                    "uncertainty_contrast": u_contrast,
                }

            if evaluated_baseline:
                base_f = f_sea[i].cpu().numpy()
                base_epe = compute_epe(base_f, gt_f)
                base_outliers = compute_outlier_rates(base_f, gt_f)
                base_fl = compute_kitti_fl_all(base_f, gt_f)
                base_regional = compute_regional_epe(base_f, gt_f, low_obs_mask=low_obs_mask)

                record["baseline"] = {
                    "mean_epe": base_epe.mean_epe,
                    "fl_all": base_fl,
                    "outliers": base_outliers,
                    "regional": base_regional,
                }

            sample_records.append(record)

    # 4. Aggregations
    overall_summary = aggregate_scalar_metrics(
        sample_records,
        evaluated_model=evaluated_model,
        evaluated_baseline=evaluated_baseline,
    )

    # By severity
    all_severities = sorted(list({r["severity"] for r in sample_records}))
    by_severity: Dict[str, Dict[str, Any]] = {}
    for sev in all_severities:
        sev_records = [r for r in sample_records if r["severity"] == sev]
        by_severity[sev] = aggregate_scalar_metrics(
            sev_records,
            evaluated_model=evaluated_model,
            evaluated_baseline=evaluated_baseline,
        )

    # By scene
    all_scenes = sorted(list({r["scene"] for r in sample_records}))
    by_scene: Dict[str, Dict[str, Any]] = {}
    for sc in all_scenes:
        sc_records = [r for r in sample_records if r["scene"] == sc]
        by_scene[sc] = aggregate_scalar_metrics(
            sc_records,
            evaluated_model=evaluated_model,
            evaluated_baseline=evaluated_baseline,
        )

    # 5. Format & Print Markdown summary table
    table_str = format_summary_table(
        overall=overall_summary,
        by_severity=by_severity,
        by_scene=by_scene,
        evaluated_model=evaluated_model,
        evaluated_baseline=evaluated_baseline,
    )
    print("\n" + table_str + "\n")

    # 6. JSON output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        outputs_root = config.get("outputs", {}).get("root", "results/darkflow")
        out_dir = PROJECT_ROOT / outputs_root / "evaluations"
        out_dir.mkdir(parents=True, exist_ok=True)
        final_output_path = out_dir / f"eval_{split}_{timestamp}.json"
    else:
        final_output_path = Path(output_path)
        if not final_output_path.is_absolute():
            final_output_path = PROJECT_ROOT / final_output_path
        final_output_path.parent.mkdir(parents=True, exist_ok=True)

    results_data = {
        "metadata": {
            "timestamp": timestamp,
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "config": str(config_path),
            "split": split,
            "severities": severities if severities else config["dataset"]["severities"],
            "device": str(device),
            "total_samples": len(sample_records),
            "evaluated_model": evaluated_model,
            "evaluated_baseline": evaluated_baseline,
        },
        "overall": overall_summary,
        "by_severity": by_severity,
        "by_scene": by_scene,
        "per_sample": sample_records,
    }

    sanitized = sanitize_for_json(results_data)
    with open(final_output_path, "w") as f:
        json.dump(sanitized, f, indent=2)

    print(f"Results successfully saved to: {final_output_path}")

    return results_data


# =====================================================================
# CLI Entry Point
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate DarkFlow-X and baseline SEA-RAFT on optical flow and observability metrics."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to DarkFlow-X checkpoint (.pt). Required unless --baseline-only is specified.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="darkflow/configs/darkflow.yaml",
        help="Path to YAML configuration (default darkflow/configs/darkflow.yaml).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "train"],
        help="Dataset split to evaluate (default: val).",
    )
    parser.add_argument(
        "--severity",
        nargs="+",
        default=None,
        help="One or more severities to evaluate (e.g. S1 S2 S3 S4).",
    )
    parser.add_argument(
        "--baseline-searaft",
        action="store_true",
        help="Also evaluate baseline SEA-RAFT from results/darkflow/searaft for side-by-side comparison.",
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Evaluate baseline SEA-RAFT only without requiring a DarkFlow-X checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Computation device (e.g. 'cuda', 'cuda:0', 'cpu', 'mps'; default: config or cuda if available).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Evaluation batch size (default: 4).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="DataLoader worker processes (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Destination path for structured JSON results.",
    )
    parser.add_argument(
        "--threshold-low-obs",
        type=float,
        default=0.5,
        help="Threshold to delineate low observability (default: 0.5).",
    )
    parser.add_argument(
        "--ause-bins",
        type=int,
        default=20,
        help="Number of bins for AUSE curve sparsification (default: 20).",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=5000,
        help="Bootstrap resamples for paired difference confidence intervals (default: 5000).",
    )
    parser.add_argument(
        "--gate-power",
        type=float,
        default=None,
        help="Gate exponent for FlowRefinementNet (defaults to checkpoint value or 1.0).",
    )

    args = parser.parse_args()

    if not args.baseline_only and args.checkpoint is None:
        parser.error("Either --checkpoint <path> or --baseline-only must be specified.")

    severities = None
    if args.severity:
        severities = [s.strip() for item in args.severity for s in item.split(",") if s.strip()]

    run_evaluation(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        split=args.split,
        severities=severities,
        baseline_searaft=args.baseline_searaft,
        baseline_only=args.baseline_only,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        output_path=args.output,
        low_obs_threshold=args.threshold_low_obs,
        ause_bins=args.ause_bins,
        bootstrap_samples=args.bootstrap_samples,
        gate_power=args.gate_power,
    )


if __name__ == "__main__":
    main()
