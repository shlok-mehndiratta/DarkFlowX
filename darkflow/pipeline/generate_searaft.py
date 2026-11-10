from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Reuse the existing verified SEA-RAFT implementation
# ============================================================

from models.infer_sea_raft import run_inference, load_model  # noqa: E402


# ============================================================
# Configuration
# ============================================================

def load_config(config_path: Path) -> Dict:
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def resolve_path(path_string: str) -> Path:
    path = Path(path_string)

    if path.is_absolute():
        return path

    if (PROJECT_ROOT / path).exists():
        return PROJECT_ROOT / path

    if (PROJECT_ROOT.parent / path).exists():
        return PROJECT_ROOT.parent / path

    return PROJECT_ROOT / path


# ============================================================
# Dataset discovery
# ============================================================

def discover_samples(
    dataset_root: Path,
    scenes: List[str],
    severities: List[str],
):
    allowed_scenes = set(scenes)
    samples = []

    for severity in severities:
        severity_root = dataset_root / severity

        if not severity_root.exists():
            continue

        subdirs = sorted(p for p in severity_root.iterdir() if p.is_dir())
        if not subdirs:
            continue

        is_nested = any(sub.name in allowed_scenes for sub in subdirs)

        if is_nested:
            for scene in scenes:
                scene_root = severity_root / scene
                if not scene_root.exists():
                    continue

                for pair_dir in sorted(
                    p for p in scene_root.iterdir()
                    if p.is_dir()
                ):
                    image1 = pair_dir / "frame_01.png"
                    image2 = pair_dir / "frame_02.png"

                    if not image1.exists() or not image2.exists():
                        continue

                    samples.append(
                        {
                            "severity": severity,
                            "scene": scene,
                            "pair": pair_dir.name,
                            "image1": image1,
                            "image2": image2,
                        }
                    )
        else:
            for pair_dir in subdirs:
                matched_scene = None
                for s in allowed_scenes:
                    if f"_{s}_" in pair_dir.name:
                        matched_scene = s
                        break
                if matched_scene is None:
                    continue

                image1 = pair_dir / "frame_01.png"
                image2 = pair_dir / "frame_02.png"

                if not image1.exists() or not image2.exists():
                    continue

                samples.append(
                    {
                        "severity": severity,
                        "scene": matched_scene,
                        "pair": pair_dir.name,
                        "image1": image1,
                        "image2": image2,
                    }
                )

    return samples


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate and cache SEA-RAFT flow predictions "
            "for the DarkFlow-X dataset."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            PROJECT_ROOT
            / "darkflow/configs/darkflow.yaml"
        ),
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="all",
    )

    parser.add_argument(
        "--severity",
        nargs="*",
        default=None,
        help="Optional severity filter, e.g. S0 S1 S2",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cached SEA-RAFT flows.",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------

    config = load_config(args.config)

    dataset_root = resolve_path(
        config["dataset"]["root"]
    )

    output_root = resolve_path(
        config["outputs"]["searaft"]
    )

    checkpoint = resolve_path(
        config["searaft"]["checkpoint"]
    )

    requested_device = config["searaft"].get(
        "device"
    )

    configured_severities = config[
        "dataset"
    ]["severities"]

    severities = (
        args.severity
        if args.severity
        else configured_severities
    )

    if args.split == "all":
        splits = ["train", "val", "test"]
    else:
        splits = [args.split]

    # --------------------------------------------------------
    # Validate dataset path
    # --------------------------------------------------------

    if not dataset_root.exists():
        raise FileNotFoundError(
            "\nDarkness dataset root does not exist:\n"
            f"  {dataset_root}\n\n"
            "Set dataset.root in "
            "darkflow/configs/darkflow.yaml "
            "to the actual Darkness dataset location."
        )

    # --------------------------------------------------------
    # Validate checkpoint
    # --------------------------------------------------------

    if not checkpoint.exists():
        raise FileNotFoundError(
            "\nSEA-RAFT checkpoint does not exist:\n"
            f"  {checkpoint}"
        )

    total_processed = 0
    total_skipped = 0

    print()
    print("=" * 60)
    print("Initializing SEA-RAFT model...")
    print("=" * 60)
    sea_model, sea_args = load_model(
        checkpoint=checkpoint,
        device=requested_device,
    )

    # --------------------------------------------------------
    # Process each split
    # --------------------------------------------------------

    for split in splits:
        scenes = config["splits"][split]

        print()
        print("=" * 60)
        print(f"SEA-RAFT CACHE — {split.upper()}")
        print("=" * 60)
        print(f"Scenes:     {len(scenes)}")
        print(f"Severities: {severities}")

        samples = discover_samples(
            dataset_root,
            scenes,
            severities,
        )

        print(
            f"[Dataset] Found {len(samples)} samples."
        )

        for index, sample in enumerate(
            samples,
            start=1,
        ):
            output_dir = (
                output_root
                / split
                / sample["severity"]
                / sample["scene"]
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path = (
                output_dir
                / f"{sample['pair']}.npy"
            )

            if (
                output_path.exists()
                and not args.overwrite
            ):
                total_skipped += 1
                continue

            print(
                f"[{index}/{len(samples)}] "
                f"{split}/"
                f"{sample['severity']}/"
                f"{sample['scene']}/"
                f"{sample['pair']}"
            )

            result = run_inference(
                img1_path=sample["image1"],
                img2_path=sample["image2"],
                device=requested_device,
                checkpoint=checkpoint,
                model=sea_model,
                args=sea_args,
            )

            flow = result["flow"]

            flow = np.asarray(
                flow,
                dtype=np.float32,
            )

            # Existing infer_sea_raft.py returns [2,H,W].
            if flow.ndim != 3:
                raise ValueError(
                    f"Unexpected SEA-RAFT flow rank "
                    f"{flow.ndim} for "
                    f"{sample['image1']}"
                )

            if flow.shape[0] == 2:
                flow = np.transpose(
                    flow,
                    (1, 2, 0),
                )

            expected_shape = (
                config["dataset"]["image_height"],
                config["dataset"]["image_width"],
                2,
            )

            if flow.shape != expected_shape:
                raise ValueError(
                    f"Unexpected SEA-RAFT flow shape "
                    f"{flow.shape} for "
                    f"{sample['image1']}. "
                    f"Expected {expected_shape}."
                )

            if not np.isfinite(flow).all():
                raise ValueError(
                    "SEA-RAFT produced non-finite "
                    f"flow for {sample['image1']}"
                )

            np.save(
                output_path,
                flow,
            )

            total_processed += 1

    print()
    print("=" * 60)
    print("SEA-RAFT CACHE COMPLETE")
    print("=" * 60)
    print(f"Processed : {total_processed}")
    print(f"Skipped   : {total_skipped}")
    print(f"Output    : {output_root}")
    print("=" * 60)


if __name__ == "__main__":
    main()
