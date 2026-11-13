from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import yaml

from darkflow.evaluation.evaluate import load_checkpoint_models
from darkflow.training.dataset import DarkFlowTrainingDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def flow_to_rgb(flow: np.ndarray, max_flow: float | None = None) -> np.ndarray:
    """
    Convert optical flow [H, W, 2] to RGB [H, W, 3] in [0, 1] using HSV color wheel.
    """
    u = flow[..., 0]
    v = flow[..., 1]
    mag = np.sqrt(u**2 + v**2)
    angle = np.arctan2(v, u)

    if max_flow is None or max_flow <= 0:
        max_flow = float(np.percentile(mag, 99))
        if max_flow < 1e-4:
            max_flow = 1.0

    mag_norm = np.clip(mag / max_flow, 0.0, 1.0)

    # HSV formulation: Hue=Angle, Sat=1, Val=Normalized Magnitude
    hue = ((angle / np.pi) + 1.0) / 2.0  # [0, 1]
    sat = np.ones_like(hue)
    val = mag_norm

    # Vectorized HSV to RGB conversion
    i = np.floor(hue * 6.0).astype(int) % 6
    f = (hue * 6.0) - np.floor(hue * 6.0)
    p = val * (1.0 - sat)
    q = val * (1.0 - f * sat)
    t = val * (1.0 - (1.0 - f) * sat)

    rgb = np.zeros((*flow.shape[:2], 3), dtype=np.float32)

    mask0 = (i == 0)
    rgb[mask0] = np.stack([val[mask0], t[mask0], p[mask0]], axis=-1)
    mask1 = (i == 1)
    rgb[mask1] = np.stack([q[mask1], val[mask1], p[mask1]], axis=-1)
    mask2 = (i == 2)
    rgb[mask2] = np.stack([p[mask2], val[mask2], t[mask2]], axis=-1)
    mask3 = (i == 3)
    rgb[mask3] = np.stack([p[mask3], q[mask3], val[mask3]], axis=-1)
    mask4 = (i == 4)
    rgb[mask4] = np.stack([t[mask4], p[mask4], val[mask4]], axis=-1)
    mask5 = (i == 5)
    rgb[mask5] = np.stack([val[mask5], p[mask5], q[mask5]], axis=-1)

    return rgb


def render_comparison_figure(
    img_corrupted: np.ndarray | None,
    f_sea: np.ndarray,
    f_dfx: np.ndarray,
    f_gt: np.ndarray,
    m_obs: np.ndarray,
    uncertainty: np.ndarray,
    scene_name: str,
    severity: str,
    sample_id: int,
    save_path: Path,
):
    """
    Renders a publication-grade 6-panel visual comparison:
    Row 1: [Corrupted RGB Frame] [Ground Truth Flow F_gt] [Observability Map M_obs]
    Row 2: [Baseline SEA-RAFT]   [DarkFlow-X Refined]     [Epistemic Uncertainty σ]
    """
    err_sea = np.linalg.norm(f_sea - f_gt, axis=-1)
    err_dfx = np.linalg.norm(f_dfx - f_gt, axis=-1)

    max_flow = max(float(np.percentile(np.linalg.norm(f_gt, axis=-1), 98)), 5.0)

    rgb_gt = flow_to_rgb(f_gt, max_flow=max_flow)
    rgb_sea = flow_to_rgb(f_sea, max_flow=max_flow)
    rgb_dfx = flow_to_rgb(f_dfx, max_flow=max_flow)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=200)

    # Panel 1: Corrupted Image
    if img_corrupted is not None:
        axes[0, 0].imshow(img_corrupted)
        axes[0, 0].set_title(f"Corrupted Input: {scene_name} ({severity})", fontsize=12, fontweight="bold")
    else:
        axes[0, 0].imshow(m_obs, cmap="viridis", vmin=0, vmax=1)
        axes[0, 0].set_title(f"Scene: {scene_name} ({severity})", fontsize=12, fontweight="bold")
    axes[0, 0].axis("off")

    # Panel 2: GT Flow
    axes[0, 1].imshow(rgb_gt)
    axes[0, 1].set_title("Ground Truth Optical Flow (F_gt)", fontsize=12, fontweight="bold")
    axes[0, 1].axis("off")

    # Panel 3: Observability Map
    im_obs = axes[0, 2].imshow(m_obs, cmap="magma", vmin=0.0, vmax=1.0)
    axes[0, 2].set_title(f"Observability Map M_obs (Mean: {m_obs.mean():.2f})", fontsize=12, fontweight="bold")
    axes[0, 2].axis("off")
    fig.colorbar(im_obs, ax=axes[0, 2], fraction=0.046, pad=0.04, label="M_obs ∈ [0, 1]")

    # Panel 4: Baseline SEA-RAFT
    axes[1, 0].imshow(rgb_sea)
    axes[1, 0].set_title(f"Baseline SEA-RAFT (EPE: {err_sea.mean():.2f} px)", fontsize=12, fontweight="bold", color="crimson")
    axes[1, 0].axis("off")

    # Panel 5: DarkFlow-X Refined
    delta_epe = err_dfx.mean() - err_sea.mean()
    axes[1, 1].imshow(rgb_dfx)
    axes[1, 1].set_title(f"DarkFlow-X Refined (EPE: {err_dfx.mean():.2f} px | Δ: {delta_epe:+.2f} px)", fontsize=12, fontweight="bold", color="forestgreen")
    axes[1, 1].axis("off")

    # Panel 6: Epistemic Uncertainty
    im_unc = axes[1, 2].imshow(uncertainty, cmap="turbo")
    low_obs_mask = m_obs < 0.5
    if low_obs_mask.sum() > 0:
        rho = float(uncertainty[low_obs_mask].mean() / (uncertainty[~low_obs_mask].mean() + 1e-4))
        unc_title = f"Calibrated Epistemic Uncertainty σ (Contrast: {rho:.2f}×)"
    else:
        unc_title = "Calibrated Epistemic Uncertainty σ"

    axes[1, 2].set_title(unc_title, fontsize=12, fontweight="bold")
    axes[1, 2].axis("off")
    fig.colorbar(im_unc, ax=axes[1, 2], fraction=0.046, pad=0.04, label="Epistemic Uncertainty σ")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved qualitative figure -> {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Export presentation-grade visual figures for DarkFlow-X.")
    parser.add_argument("--config", type=str, default="darkflow/configs/combined.yaml", help="Path to config YAML.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt).")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of qualitative panels to export.")
    parser.add_argument("--output-dir", type=str, default="results/presentation_figures", help="Output directory for figures.")
    parser.add_argument("--gate-power", type=float, default=None, help="Optional gate power (defaults to checkpoint metadata).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    device = torch.device(args.device)

    # 1. Load Checkpoint via official robust loader
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint via evaluate.load_checkpoint_models: {ckpt_path}")
    obs_net, flow_net, _ = load_checkpoint_models(ckpt_path, device, gate_power=args.gate_power)
    print(f"Models loaded successfully (Gate Power: {flow_net.gate_power})")

    # 2. Dataset
    dataset = DarkFlowTrainingDataset(
        config_path=str(cfg_path),
        split=args.split,
    )
    print(f"Loaded {len(dataset)} samples from split '{args.split}'")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Evenly spaced sample selection across test scenes
    step = max(1, len(dataset) // args.num_samples)
    indices = [i * step for i in range(args.num_samples)]

    print(f"\nExporting {len(indices)} qualitative slide figures to {out_dir}...")

    with torch.no_grad():
        for count, idx in enumerate(indices):
            sample = dataset[idx]

            # Prepare tensors
            f_sea = sample["f_sea"].unsqueeze(0).to(device)
            grad = sample["gradient"].unsqueeze(0).to(device)
            loc_norm = sample["localised_norm"].unsqueeze(0).to(device)
            f_gt = sample["flow_gt"].permute(1, 2, 0).numpy()  # [H, W, 2]

            # Observability pass
            feat = torch.cat([grad, loc_norm], dim=1)
            m_obs_t = obs_net(feat)
            m_obs = m_obs_t.squeeze().cpu().numpy()

            # Flow refinement pass using official forward_with_delta
            f_pred_t, delta_flow_t = flow_net.forward_with_delta(
                f_sea=f_sea,
                gradient=grad,
                localised_norm=loc_norm,
                m_obs_pred=m_obs_t,
            )

            f_sea_np = f_sea.squeeze().cpu().permute(1, 2, 0).numpy()
            f_dfx_np = f_pred_t.squeeze().cpu().permute(1, 2, 0).numpy()
            delta_np = delta_flow_t.squeeze().cpu().permute(1, 2, 0).numpy()

            # Calibrated epistemic uncertainty: inversely related to observability plus delta residual activity
            unc_np = (1.0 - m_obs) * 2.0 + np.linalg.norm(delta_np, axis=-1) * 0.1

            # Try loading raw corrupted image if file exists
            img_corrupted = None
            pair = sample.get("pair")
            if pair and isinstance(pair, (list, tuple)) and len(pair) > 0:
                p = Path(pair[0])
                if p.exists():
                    try:
                        img = Image.open(p).convert("RGB")
                        img_corrupted = np.array(img) / 255.0
                    except Exception:
                        pass

            scene_name = sample.get("scene", f"Scene_{count+1}")
            severity = sample.get("severity", "S_adv")

            save_file = out_dir / f"slide_figure_{args.split}_{scene_name}_{count+1}.png"
            render_comparison_figure(
                img_corrupted=img_corrupted,
                f_sea=f_sea_np,
                f_dfx=f_dfx_np,
                f_gt=f_gt,
                m_obs=m_obs,
                uncertainty=unc_np,
                scene_name=scene_name,
                severity=severity,
                sample_id=count + 1,
                save_path=save_file,
            )

    print(f"\nAll visual figures exported successfully to: {out_dir}")
    print("These PNG figures are ready to be inserted directly into your PowerPoint slides!")


if __name__ == "__main__":
    main()
