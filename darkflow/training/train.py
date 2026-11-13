from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from darkflow.models.observability_net import ObservabilityNet
from darkflow.models.flow_refinement_net import FlowRefinementNet
from darkflow.training.dataset import DarkFlowTrainingDataset
from darkflow.training.losses import JointLoss


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load DarkFlow-X YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def choose_device(config: dict[str, Any], requested_device: str | None = None) -> torch.device:
    """Select configured device with safe fallback."""

    requested = str(
        requested_device
        if requested_device is not None
        else config.get("training", {}).get("device", "cpu")
    ).lower()

    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")

        print("WARNING: CUDA unavailable. Falling back to CPU.")
        return torch.device("cpu")

    if requested == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")

        print("WARNING: MPS unavailable. Falling back to CPU.")
        return torch.device("cpu")

    return torch.device("cpu")


def create_dataloader(
    dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a DataLoader."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Move tensor entries of a batch to the selected device."""

    result = {}

    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.to(device)
        else:
            result[key] = value

    return result


def forward_pass(
    obs_net: torch.nn.Module,
    flow_net: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    return_delta: bool = False,
):
    """
    Run the complete DarkFlow-X forward pipeline.

    Auxiliary:
        Gradient + Localised Norm -> M_obs_pred

    Main:
        F_sea + Gradient + Localised Norm + M_obs_pred -> F_pred (and optionally delta_flow)
    """

    obs_input = torch.cat(
        [
            batch["gradient"],
            batch["localised_norm"],
        ],
        dim=1,
    )

    m_obs_pred = obs_net(obs_input)

    if return_delta:
        f_pred, delta_flow = flow_net.forward_with_delta(
            f_sea=batch["f_sea"],
            gradient=batch["gradient"],
            localised_norm=batch["localised_norm"],
            m_obs_pred=m_obs_pred,
        )
        return m_obs_pred, f_pred, delta_flow

    f_pred = flow_net(
        f_sea=batch["f_sea"],
        gradient=batch["gradient"],
        localised_norm=batch["localised_norm"],
        m_obs_pred=m_obs_pred,
    )

    return m_obs_pred, f_pred


def train_one_epoch(
    obs_net,
    flow_net,
    loader,
    criterion,
    optimizer,
    device,
):
    """Train both networks for one epoch."""

    obs_net.train()
    flow_net.train()

    total_sum = 0.0
    flow_sum = 0.0
    obs_sum = 0.0
    reg_sum = 0.0
    num_batches = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)

        m_obs_pred, f_pred, delta_flow = forward_pass(
            obs_net,
            flow_net,
            batch,
            return_delta=True,
        )

        losses = criterion(
            flow_pred=f_pred,
            flow_gt=batch["flow_gt"],
            m_obs_pred=m_obs_pred,
            m_obs_gt=batch["m_obs_gt"],
            delta_flow=delta_flow,
        )

        losses["total"].backward()
        optimizer.step()

        total_sum += losses["total"].detach().item()
        flow_sum += losses["flow"].detach().item()
        obs_sum += losses["observability"].detach().item()
        reg_sum += losses["reg"].detach().item()

        num_batches += 1

    if num_batches == 0:
        raise RuntimeError(
            "Training DataLoader produced zero batches."
        )

    return {
        "total": total_sum / num_batches,
        "flow": flow_sum / num_batches,
        "observability": obs_sum / num_batches,
        "reg": reg_sum / num_batches,
    }


@torch.no_grad()
def validate(
    obs_net,
    flow_net,
    loader,
    criterion,
    device,
):
    """Evaluate both networks on the validation set."""

    obs_net.eval()
    flow_net.eval()

    total_sum = 0.0
    flow_sum = 0.0
    obs_sum = 0.0
    reg_sum = 0.0
    base_flow_sum = 0.0
    num_batches = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        m_obs_pred, f_pred, delta_flow = forward_pass(
            obs_net,
            flow_net,
            batch,
            return_delta=True,
        )

        losses = criterion(
            flow_pred=f_pred,
            flow_gt=batch["flow_gt"],
            m_obs_pred=m_obs_pred,
            m_obs_gt=batch["m_obs_gt"],
            delta_flow=delta_flow,
        )

        base_epe = torch.linalg.vector_norm(
            batch["f_sea"] - batch["flow_gt"],
            dim=1,
        ).mean().item()

        total_sum += losses["total"].item()
        flow_sum += losses["flow"].item()
        obs_sum += losses["observability"].item()
        reg_sum += losses["reg"].item()
        base_flow_sum += base_epe

        num_batches += 1

    if num_batches == 0:
        raise RuntimeError(
            "Validation DataLoader produced zero batches."
        )

    return {
        "total": total_sum / num_batches,
        "flow": flow_sum / num_batches,
        "observability": obs_sum / num_batches,
        "reg": reg_sum / num_batches,
        "base_flow": base_flow_sum / num_batches,
    }


def build_models(device: torch.device, gate_power: float = 1.0):
    """Build the two DarkFlow-X networks."""

    obs_net = ObservabilityNet(
        in_channels=2,
    ).to(device)

    flow_net = FlowRefinementNet(
        in_channels=5,
        out_channels=2,
        gate_power=gate_power,
    ).to(device)

    return obs_net, flow_net


def save_checkpoint(
    path: Path,
    epoch: int,
    obs_net,
    flow_net,
    optimizer,
    train_metrics,
    val_metrics,
    config,
):
    """Save model, optimizer, metrics, and configuration."""

    checkpoint = {
        "epoch": epoch,
        "observability_net": obs_net.state_dict(),
        "flow_refinement_net": flow_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "config": config,
        "gate_power": getattr(flow_net, "gate_power", 1.0),
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, path)


def main():
    parser = argparse.ArgumentParser(
        description="Train DarkFlow-X."
    )

    parser.add_argument(
        "--config",
        default="darkflow/configs/darkflow.yaml",
        help="Path to DarkFlow-X configuration.",
    )

    parser.add_argument(
        "--device",
        choices=["cuda", "mps", "cpu"],
        default=None,
        help="Device to use for training (overrides config).",
    )

    parser.add_argument(
        "--severity",
        nargs="+",
        default=None,
        help="Optional severities to train on (e.g. S4 or S1 S2 S3 S4).",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config).",
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of dataloader workers (overrides config).",
    )

    parser.add_argument(
        "--resume",
        default=None,
        help="Optional checkpoint to resume from.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs to train (overrides config).",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config).",
    )

    parser.add_argument(
        "--lambda-reg",
        type=float,
        default=None,
        help="Regularization weight on delta flow (overrides config).",
    )

    parser.add_argument(
        "--keep-last-n",
        type=int,
        default=None,
        help="Keep only the N most recent epoch checkpoints (prunes older ones to save disk space).",
    )

    parser.add_argument(
        "--save-latest-only",
        action="store_true",
        help="Keep only darkflow_latest.pt and darkflow_best.pt to minimize storage footprint.",
    )

    parser.add_argument(
        "--alpha-focus",
        type=float,
        default=None,
        help="Weight for focused low-observability flow loss (overrides config, default 0.5).",
    )

    parser.add_argument(
        "--gate-power",
        type=float,
        default=None,
        help="Exponent for threshold gate (overrides config, default 1.0=linear).",
    )

    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default=None,
        choices=["cosine", "none"],
        help="Learning rate scheduler ('cosine' or 'none', overrides config).",
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory to save checkpoints (overrides config).",
    )

    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory to save training logs (overrides config).",
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    config = load_config(args.config)
    training_cfg = config["training"]

    device = choose_device(config, requested_device=args.device)

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(training_cfg["batch_size"])
    )

    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(training_cfg["num_workers"])
    )

    epochs = (
        args.epochs
        if args.epochs is not None
        else int(training_cfg["epochs"])
    )

    learning_rate = (
        args.lr
        if args.lr is not None
        else float(training_cfg["learning_rate"])
    )

    lambda_reg = (
        args.lambda_reg
        if args.lambda_reg is not None
        else float(training_cfg.get("lambda_reg", 0.001))
    )

    alpha_focus = (
        args.alpha_focus
        if args.alpha_focus is not None
        else float(training_cfg.get("alpha_focus", 0.5))
    )

    gate_power = (
        args.gate_power
        if args.gate_power is not None
        else float(training_cfg.get("gate_power", 1.0))
    )
    training_cfg["gate_power"] = gate_power
    training_cfg["alpha_focus"] = alpha_focus
    training_cfg["lambda_reg"] = lambda_reg

    lr_scheduler_type = (
        args.lr_scheduler
        if args.lr_scheduler is not None
        else str(training_cfg.get("lr_scheduler", "cosine")).lower()
    )

    pin_memory = (device.type == "cuda")

    print("=" * 60)
    print("DarkFlow-X Training")
    print("=" * 60)
    print(f"Device        : {device}")
    print(f"Epochs        : {epochs}")
    print(f"Batch size    : {batch_size}")
    print(f"Num workers   : {num_workers}")
    print(f"Pin memory    : {pin_memory}")
    print(f"Learning rate : {learning_rate}")
    print(f"LR scheduler  : {lr_scheduler_type}")
    print(f"Lambda obs    : {training_cfg['lambda_obs']}")
    print(f"Lambda flow   : {training_cfg['lambda_flow']}")
    print(f"Alpha focus   : {alpha_focus}")
    print(f"Gate power    : {gate_power}")
    print(f"Lambda reg    : {lambda_reg}")
    print(f"Severities    : {args.severity if args.severity else config['dataset']['severities']}")
    print("=" * 60)

    # ---------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------

    train_dataset = DarkFlowTrainingDataset(
        config_path=args.config,
        split="train",
        severities=args.severity,
    )

    val_dataset = DarkFlowTrainingDataset(
        config_path=args.config,
        split="val",
        severities=args.severity,
    )

    print(f"Train samples : {len(train_dataset)}")
    print(f"Val samples   : {len(val_dataset)}")

    train_loader = create_dataloader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        pin_memory=pin_memory,
    )

    val_loader = create_dataloader(
        val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
    )

    # ---------------------------------------------------------
    # Models
    # ---------------------------------------------------------

    obs_net, flow_net = build_models(device, gate_power=gate_power)

    # ---------------------------------------------------------
    # Loss
    # ---------------------------------------------------------

    criterion = JointLoss(
        lambda_obs=training_cfg["lambda_obs"],
        lambda_flow=training_cfg["lambda_flow"],
        lambda_reg=lambda_reg,
        alpha_focus=alpha_focus,
        tau=float(training_cfg.get("tau", 0.5)),
        obs_loss_type=training_cfg.get("obs_loss_type", "mse"),
    )

    # ---------------------------------------------------------
    # Optimizer & Scheduler
    # ---------------------------------------------------------

    parameters = (
        list(obs_net.parameters())
        + list(flow_net.parameters())
    )

    optimizer = torch.optim.AdamW(
        parameters,
        lr=learning_rate,
        weight_decay=training_cfg["weight_decay"],
    )

    scheduler = None
    if lr_scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-6,
        )

    # ---------------------------------------------------------
    # Resume
    # ---------------------------------------------------------

    start_epoch = 1

    if args.resume is not None:
        checkpoint_path = Path(args.resume)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

        obs_net.load_state_dict(
            checkpoint["observability_net"]
        )

        flow_net.load_state_dict(
            checkpoint["flow_refinement_net"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        start_epoch = (
            int(checkpoint["epoch"]) + 1
        )

        if scheduler is not None and start_epoch > 1:
            for _ in range(start_epoch - 1):
                scheduler.step()

        print(
            f"Resumed from epoch "
            f"{checkpoint['epoch']}"
        )

    # ---------------------------------------------------------
    # Output directories
    # ---------------------------------------------------------

    checkpoint_dir = Path(
        args.checkpoint_dir
        if args.checkpoint_dir is not None
        else training_cfg["checkpoint_dir"]
    )

    log_dir = Path(
        args.log_dir
        if args.log_dir is not None
        else training_cfg["log_dir"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    history_path = log_dir / "history.json"

    history = []
    if history_path.exists():
        with open(history_path, "r") as f:
            history = json.load(f)

    best_val_flow = float("inf")
    if history:
        for entry in history:
            if "val" in entry and "flow" in entry["val"]:
                best_val_flow = min(best_val_flow, entry["val"]["flow"])

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------

    for epoch in range(
        start_epoch,
        epochs + 1,
    ):
        start_time = time.time()

        train_metrics = train_one_epoch(
            obs_net=obs_net,
            flow_net=flow_net,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = validate(
            obs_net=obs_net,
            flow_net=flow_net,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        elapsed = time.time() - start_time

        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = learning_rate

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_metrics,
            "val": val_metrics,
            "time_seconds": elapsed,
        }

        history.append(record)

        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        print()
        print(
            f"Epoch {epoch}/{epochs} (LR: {current_lr:.6f})"
        )
        print(
            f"  Train Total : "
            f"{train_metrics['total']:.6f}"
        )
        print(
            f"  Train Flow  : "
            f"{train_metrics['flow']:.6f} px"
        )
        print(
            f"  Train Obs   : "
            f"{train_metrics['observability']:.6f}"
        )
        if train_metrics.get("reg", 0.0) > 0:
            print(
                f"  Train Reg   : "
                f"{train_metrics['reg']:.6f}"
            )
        print(
            f"  Val Total   : "
            f"{val_metrics['total']:.6f}"
        )
        delta_flow = val_metrics['flow'] - val_metrics.get('base_flow', val_metrics['flow'])
        print(
            f"  Val Flow    : "
            f"{val_metrics['flow']:.6f} px "
            f"(Base SEA-RAFT: {val_metrics.get('base_flow', float('nan')):.4f} px | Δ: {delta_flow:+.4f} px)"
        )
        print(
            f"  Val Obs     : "
            f"{val_metrics['observability']:.6f}"
        )
        if val_metrics.get("reg", 0.0) > 0:
            print(
                f"  Val Reg     : "
                f"{val_metrics['reg']:.6f}"
            )
        print(
            f"  Time        : {elapsed:.1f}s"
        )

        # ---------------------------------------------------------
        # Best model checkpoint
        # ---------------------------------------------------------
        if val_metrics["flow"] < best_val_flow:
            best_val_flow = val_metrics["flow"]
            best_path = checkpoint_dir / "darkflow_best.pt"
            save_checkpoint(
                path=best_path,
                epoch=epoch,
                obs_net=obs_net,
                flow_net=flow_net,
                optimizer=optimizer,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                config=config,
            )
            print(
                f"  * Best Model: "
                f"{best_path} (Val Flow: {best_val_flow:.4f} px)"
            )

        # ---------------------------------------------------------
        # Periodic checkpoint
        # ---------------------------------------------------------
        save_every = training_cfg["save_every"]

        if (
            epoch % save_every == 0
            or epoch == epochs
        ):
            if args.save_latest_only:
                checkpoint_path = checkpoint_dir / "darkflow_latest.pt"
            else:
                checkpoint_path = (
                    checkpoint_dir
                    / f"darkflow_epoch_{epoch:03d}.pt"
                )

            save_checkpoint(
                path=checkpoint_path,
                epoch=epoch,
                obs_net=obs_net,
                flow_net=flow_net,
                optimizer=optimizer,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                config=config,
            )

            print(
                f"  Checkpoint  : "
                f"{checkpoint_path}"
            )

            # Prune older epoch checkpoints if keep_last_n is specified
            if args.keep_last_n is not None and args.keep_last_n > 0 and not args.save_latest_only:
                existing = sorted(checkpoint_dir.glob("darkflow_epoch_*.pt"))
                if len(existing) > args.keep_last_n:
                    to_remove = existing[:-args.keep_last_n]
                    for old_ckpt in to_remove:
                        try:
                            old_ckpt.unlink()
                            print(f"  Pruned old  : {old_ckpt.name}")
                        except OSError:
                            pass

    print()
    print("Training complete.")


if __name__ == "__main__":
    main()
