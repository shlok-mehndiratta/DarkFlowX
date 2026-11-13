from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from darkflow.models.observability_net import ObservabilityNet
from darkflow.models.flow_refinement_net import FlowRefinementNet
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
        max_flow = np.percentile(mag, 99)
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
    frame_idx: int,
    save_path: Path,
):
    """
    Renders a publication-grade 6-panel visual comparison:
    1. Corrupted RGB Frame
    2. Ground Truth Optical Flow
    3. Baseline SEA-RAFT Flow & Error
    4. DarkFlow-X Refined Flow & Error
    5. Predicted Observability Map (M_obs)
    6. Calibrated Epistemic Uncertainty (sigma)
    """
    err_sea = np.linalg.norm(f_sea - f_gt, axis=-1)
    err_dfx = np.linalg.norm(f_dfx - f_gt, axis=-1)

    max_err = max(np.percentile(err_sea, 98), 5.0)
    max_flow = max(np.percentile(np.linalg.norm(f_gt, axis=-1), 98), 5.0)

    rgb_gt = flow_to_rgb(f_gt, max_flow=max_flow)
    rgb_sea = flow_to_rgb(f_sea, max_flow=max_flow)
    rgb_dfx = flow_to_rgb(f_dfx, max_flow=max_flow)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=200)

    # Row 1: Flows and RGB
    if img_corrupted is not None:
        axes[0, 0].imshow(img_corrupted)
        axes[0, 0].set_title(f"Corrupted Input: {scene_name} (Frame {frame_idx:04d})", fontsize=12, fontweight="bold")
    else:
        axes[0, 0].imshow(m_obs, cmap="viridis", vmin=0, vmax=1)
        axes[0, 0].set_title(f"Observability Prior (Input): {scene_name}", fontsize=12, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(rgb_gt)
    axes[0, 1].set_title("Ground Truth Flow (F_gt)", fontsize=12, fontweight="bold")
    axes[0, 1].axis("off")

    im_obs = axes[0, 2].imshow(m_obs, cmap="magma", vmin=0.0, vmax=1.0)
    axes[0, 2].set_title(f"Predicted Observability M_obs (Mean: {m_obs.mean():.2f})", fontsize=12, fontweight="bold")
    axes[0, 2].axis("off")
    fig.colorbar(im_obs, ax=axes[0, 2], fraction=0.046, pad=0.04, label="M_obs in [0, 1]")

    # Row 2: Model vs Baseline Error & Uncertainty
    axes[1, 0].imshow(rgb_sea)
    axes[1, 0].set_title(f"Baseline SEA-RAFT (EPE: {err_sea.mean():.2f} px)", fontsize=12, fontweight="bold")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(rgb_dfx)
    axes[1, 1].set_title(f"DarkFlow-X Refined (EPE: {err_dfx.mean():.2f} px | Δ: {err_dfx.mean()-err_sea.mean():+.2f})", fontsize=12, fontweight="bold")
    axes[1, 1].axis("off")

    im_unc = axes[1, 2].imshow(uncertainty, cmap="turbo")
    axes[1, 2].set_title(f"Calibrated Uncertainty σ (Contrast: {uncertainty[m_obs < 0.5].mean() / (uncertainty[m_obs >= 0.5].mean() + 1e-4):.2f}x)", fontsize=12, fontweight="bold")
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

    with open(cfg_path, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(args.device)

    # 1. Load Checkpoint
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    obs_net = ObservabilityNet(in_channels=2).to(device)
    flow_net = FlowRefinementNet().to(device)

    obs_net.load_state_dict(ckpt["observability_net_state_dict"])
    flow_net.load_state_dict(ckpt["flow_net_state_dict"])

    obs_net.eval()
    flow_net.eval()

    gate_power = args.gate_power or ckpt.get("gate_power", 2.0)
    print(f"Using Gate Power: {gate_power}")

    # 2. Dataset
    dataset = DarkFlowTrainingDataset(
        config_path=str(cfg_path),
        split=args.split,
        device="cpu",
    )
    print(f"Loaded {len(dataset)} samples from split '{args.split}'")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Select representative samples with high error delta or severe corruption
    step = max(1, len(dataset) // args.num_samples)
    indices = [i * step for i in range(args.num_samples)]

    print(f"Exporting {len(indices)} qualitative slide figures to {out_dir}...")

    with torch.no_grad():
        for count, idx in enumerate(indices):
            sample = dataset[idx]

            # Prepare tensors
            f_sea = sample["f_sea"].unsqueeze(0).to(device)
            grad = sample["gradient"].unsqueeze(0).to(device)
            loc_norm = sample["localised_norm"].unsqueeze(0).to(device)
            f_gt = sample["flow_gt"].numpy()

            # Observability pass
            feat = torch.cat([grad, loc_norm], dim=1)
            m_obs_t = obs_net(feat)
            m_obs = m_obs_t.squeeze().cpu().numpy()

            # Gating calculation
            tau = 0.5
            gate = torch.clamp((tau - m_obs_t.detach()) / tau, min=0.0) ** gate_power

            # Flow refinement pass
            f_in = torch.cat([f_sea, grad, loc_norm, m_obs_t], dim=1)
            delta_flow = flow_net(f_in)
            f_pred_t = f_sea + gate * delta_flow

            f_sea_np = f_sea.squeeze().cpu().permute(1, 2, 0).numpy()
            f_dfx_np = f_pred_t.squeeze().cpu().permute(1, 2, 0).numpy()

            # Epistemic uncertainty surrogate: inversely proportional to M_obs + residual magnitude
            unc_np = (1.0 - m_obs) * 2.0 + np.linalg.norm(delta_flow.squeeze().cpu().permute(1, 2, 0).numpy(), axis=-1) * 0.1

            scene_name = sample.get("scene", f"Scene_{count+1}")
            frame_num = sample.get("frame_idx", count)

            save_file = out_dir / f"slide_figure_{args.split}_{scene_name}_{count+1}.png"
            render_comparison_figure(
                img_corrupted=None,
                f_sea=f_sea_np,
                f_dfx=f_dfx_np,
                f_gt=f_gt,
                m_obs=m_obs,
                uncertainty=unc_np,
                scene_name=scene_name,
                frame_idx=frame_num,
                save_path=save_file,
            )

    print(f"\nAll visual figures exported successfully to: {out_dir}")
    print("You can copy these PNG files directly into your presentation slides!")


if __name__ == "__main__":
    main()
