from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from darkflow.features.gradient import gradient_magnitude
from darkflow.features.localised_norm import localised_norm


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str) -> dict:
    path = Path(config_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    with open(path, "r") as f:
        return yaml.safe_load(f)


def resolve_project_path(path_str: str) -> Path:
    path = Path(path_str)

    if path.is_absolute():
        return path

    if (PROJECT_ROOT / path).exists():
        return PROJECT_ROOT / path

    if (PROJECT_ROOT.parent / path).exists():
        return PROJECT_ROOT.parent / path

    return PROJECT_ROOT / path


def image_to_tensor(path: Path) -> torch.Tensor:
    """
    Load RGB image and convert to float tensor [1, 3, H, W]
    with values in [0, 1].
    """
    image = Image.open(path).convert("RGB")

    array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)

    return tensor


def discover_samples(
    dataset_root: Path,
    split: str,
    scenes: list[str],
    severities: list[str],
) -> list[dict]:
    allowed_scenes = set(scenes)
    samples = []

    for severity in severities:
        severity_dir = dataset_root / severity
        if not severity_dir.exists():
            continue

        subdirs = sorted(p for p in severity_dir.iterdir() if p.is_dir())
        if not subdirs:
            continue

        is_nested = any(sub.name in allowed_scenes for sub in subdirs)

        if is_nested:
            for scene in scenes:
                scene_dir = severity_dir / scene
                if not scene_dir.exists():
                    continue

                for pair_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir()):
                    image1 = pair_dir / "frame_01.png"
                    image2 = pair_dir / "frame_02.png"
                    if not image1.exists() or not image2.exists():
                        continue

                    samples.append(
                        {
                            "split": split,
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
                        "split": split,
                        "severity": severity,
                        "scene": matched_scene,
                        "pair": pair_dir.name,
                        "image1": image1,
                        "image2": image2,
                    }
                )

    return samples


def save_feature(feature: torch.Tensor, output_path: Path) -> None:
    """
    Save feature as float32 numpy array.

    Expected feature shape:
        [1, 1, H, W] or [1, H, W]

    Saved shape:
        [H, W]
    """
    feature = feature.detach().cpu().float().squeeze()

    if feature.ndim != 2:
        raise ValueError(
            f"Expected single-channel 2D feature, got shape {tuple(feature.shape)}"
        )

    array = feature.numpy().astype(np.float32)

    if not np.isfinite(array).all():
        raise ValueError(
            f"Feature contains NaN/Inf values: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, array)


def process_sample(
    sample: dict,
    feature_root: Path,
    kernel_size: int,
    overwrite: bool,
) -> tuple[bool, bool]:

    split = sample["split"]
    severity = sample["severity"]
    scene = sample["scene"]
    pair = sample["pair"]

    gradient_path = (
        feature_root
        / split
        / severity
        / scene
        / "gradient"
        / f"{pair}.npy"
    )

    localised_norm_path = (
        feature_root
        / split
        / severity
        / scene
        / "localised_norm"
        / f"{pair}.npy"
    )

    gradient_exists = gradient_path.exists()
    localised_norm_exists = localised_norm_path.exists()

    if gradient_exists and localised_norm_exists and not overwrite:
        return False, False

    image1 = image_to_tensor(sample["image1"])
    image2 = image_to_tensor(sample["image2"])

    expected_h = 436
    expected_w = 1024

    if image1.shape[-2:] != (expected_h, expected_w):
        raise ValueError(
            f"Unexpected image1 shape for {sample['image1']}: "
            f"{tuple(image1.shape[-2:])}; expected {(expected_h, expected_w)}"
        )

    if image2.shape[-2:] != (expected_h, expected_w):
        raise ValueError(
            f"Unexpected image2 shape for {sample['image2']}: "
            f"{tuple(image2.shape[-2:])}; expected {(expected_h, expected_w)}"
        )

    with torch.inference_mode():

        if overwrite or not gradient_exists:
            gradient = gradient_magnitude(image1)
            save_feature(gradient, gradient_path)

        if overwrite or not localised_norm_exists:
            local_norm = localised_norm(
                image1,
                image2,
                kernel_size=kernel_size,
            )
            save_feature(local_norm, localised_norm_path)

    return not gradient_exists, not localised_norm_exists


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Gradient and Localised Norm feature caches."
    )

    parser.add_argument(
        "--config",
        default="darkflow/configs/darkflow.yaml",
        help="Path to DarkFlow-X YAML configuration.",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="train",
        help="Dataset split to process.",
    )

    parser.add_argument(
        "--severity",
        default=None,
        choices=["S0", "S1", "S2", "S3", "S4"],
        help="Process only one severity level.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute features even if cached files already exist.",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    dataset_root = resolve_project_path(
        config["dataset"]["root"]
    )

    feature_root = resolve_project_path(
        config["outputs"]["features"]
    )

    configured_severities = config["dataset"]["severities"]

    if args.severity is not None:
        severities = [args.severity]
    else:
        severities = configured_severities

    kernel_size = int(
        config["features"]["localised_norm"]["kernel_size"]
    )

    if kernel_size % 2 == 0:
        raise ValueError(
            f"Localised Norm kernel_size must be odd, got {kernel_size}"
        )

    if config["features"]["gradient"]["enabled"] is False:
        raise ValueError(
            "Gradient feature generation is disabled in configuration."
        )

    if config["features"]["localised_norm"]["enabled"] is False:
        raise ValueError(
            "Localised Norm feature generation is disabled in configuration."
        )

    split_names = (
        ["train", "val", "test"]
        if args.split == "all"
        else [args.split]
    )

    total = 0
    generated_gradient = 0
    generated_local_norm = 0
    skipped = 0

    print("=" * 70)
    print("DarkFlow-X Feature Generation")
    print("=" * 70)
    print(f"Dataset root : {dataset_root}")
    print(f"Feature root : {feature_root}")
    print(f"Splits       : {split_names}")
    print(f"Severities   : {severities}")
    print(f"Kernel size  : {kernel_size}")
    print(f"Overwrite    : {args.overwrite}")
    print("=" * 70)

    for split in split_names:

        scenes = config["splits"][split]

        samples = discover_samples(
            dataset_root=dataset_root,
            split=split,
            scenes=scenes,
            severities=severities,
        )

        print(
            f"\n[{split}] discovered {len(samples)} samples"
        )

        for index, sample in enumerate(samples, start=1):

            generated_grad, generated_norm = process_sample(
                sample=sample,
                feature_root=feature_root,
                kernel_size=kernel_size,
                overwrite=args.overwrite,
            )

            total += 1
            generated_gradient += int(generated_grad)
            generated_local_norm += int(generated_norm)

            if not generated_grad and not generated_norm:
                skipped += 1

            if index == 1 or index % 50 == 0 or index == len(samples):
                print(
                    f"[{split}] {index}/{len(samples)} | "
                    f"{sample['severity']} | "
                    f"{sample['scene']} | "
                    f"{sample['pair']}"
                )

    print("\n" + "=" * 70)
    print("Feature Generation Complete")
    print("=" * 70)
    print(f"Samples processed       : {total}")
    print(f"Gradient generated      : {generated_gradient}")
    print(f"Localised Norm generated: {generated_local_norm}")
    print(f"Skipped (already cached) : {skipped}")
    print(f"Output root             : {feature_root}")
    print("=" * 70)


if __name__ == "__main__":
    main()
