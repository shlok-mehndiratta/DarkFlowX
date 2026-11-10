"""
DarkFlow-X Evaluation Framework
===============================

Modular, research-grade evaluation and benchmarking suite.
"""

from darkflow.evaluation.evaluate import (
    aggregate_scalar_metrics,
    choose_device,
    format_summary_table,
    run_evaluation,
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
    paired_bootstrap_ci,
)

__all__ = [
    "AUSEResult",
    "EPEResult",
    "aggregate_scalar_metrics",
    "choose_device",
    "compute_ause",
    "compute_epe",
    "compute_kitti_fl_all",
    "compute_observability_metrics",
    "compute_outlier_rates",
    "compute_regional_epe",
    "compute_uncertainty_contrast",
    "format_summary_table",
    "paired_bootstrap_ci",
    "run_evaluation",
]
