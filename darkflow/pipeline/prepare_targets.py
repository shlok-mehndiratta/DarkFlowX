from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path):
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


def load_flow(path: Path) -> np.ndarray:
    flow = np.load(path)

    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(
            f"Invalid flow shape {flow.shape} in {path}. "
            "Expected [H, W, 2]."
        )

    return flow.astype(np.float32)


def read_flo(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic = np.fromfile(
            f,
            np.float32,
            count=1,
        )[0]

        if abs(float(magic) - 202021.25) > 1e-4:
            raise ValueError(
                f"Invalid .flo magic number in {path}"
            )

        width = int(
            np.fromfile(
                f,
                np.int32,
                count=1,
            )[0]
        )

        height = int(
            np.fromfile(
                f,
                np.int32,
                count=1,
            )[0]
        )

        data = np.fromfile(
            f,
            np.float32,
        )

    expected = height * width * 2

    if data.size != expected:
        raise ValueError(
            f"Invalid .flo file {path}: "
            f"expected {expected} values, "
            f"found {data.size}"
        )

    return data.reshape(
        height,
        width,
        2,
    ).astype(np.float32)


def compute_epe(
    flow_pred: np.ndarray,
    flow_gt: np.ndarray,
) -> np.ndarray:
    if flow_pred.shape != flow_gt.shape:
        raise ValueError(
            f"Flow shape mismatch: "
            f"pred={flow_pred.shape}, "
            f"gt={flow_gt.shape}"
        )

    difference = flow_pred - flow_gt

    epe = np.sqrt(
        np.sum(
            difference ** 2,
            axis=-1,
        )
    )

    return epe.astype(np.float32)


def epe_to_observability(
    epe: np.ndarray,
    sigma: float,
) -> np.ndarray:
    if sigma <= 0:
        raise ValueError(
            f"sigma must be > 0, got {sigma}"
        )

    m_obs = np.exp(
        -(epe ** 2)
        / (2.0 * sigma ** 2)
    )

    return m_obs.astype(np.float32)


def discover_samples(
    dataset_root: Path,
    scenes,
    severities,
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
                    flow_gt = pair_dir / "flow_gt.flo"
                    if not flow_gt.exists():
                        continue

                    samples.append(
                        {
                            "severity": severity,
                            "scene": scene,
                            "pair": pair_dir.name,
                            "flow_gt": flow_gt,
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

                flow_gt = pair_dir / "flow_gt.flo"
                if not flow_gt.exists():
                    continue

                samples.append(
                    {
                        "severity": severity,
                        "scene": matched_scene,
                        "pair": pair_dir.name,
                        "flow_gt": flow_gt,
                    }
                )

    return samples


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate M_obs_GT from SEA-RAFT "
            "flow and Sintel ground truth."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "darkflow/configs/darkflow.yaml",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="all",
    )

    parser.add_argument(
        "--severity",
        nargs="+",
        default=None,
        help="Optional severities to process (e.g. S1 S2).",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    dataset_root = resolve_path(
        config["dataset"]["root"]
    )

    searaft_root = resolve_path(
        config["outputs"]["searaft"]
    )

    output_root = resolve_path(
        config["outputs"]["observability_gt"]
    )

    sigma = float(
        config["observability"]["sigma"]
    )

    if args.split == "all":
        splits = ["train", "val", "test"]
    else:
        splits = [args.split]

    total_processed = 0
    total_skipped = 0

    for split in splits:
        scenes = config["splits"][split]
        severities = (
            args.severity
            if args.severity
            else config["dataset"]["severities"]
        )

        print()
        print("=" * 60)
        print(f"Preparing M_obs_GT: {split}")
        print("=" * 60)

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
            searaft_path = (
                searaft_root
                / split
                / sample["severity"]
                / sample["scene"]
                / f"{sample['pair']}.npy"
            )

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

            if not searaft_path.exists():
                raise FileNotFoundError(
                    "SEA-RAFT flow not found:\n"
                    f"  {searaft_path}\n"
                    "Run generate_searaft.py first."
                )

            print(
                f"[{index}/{len(samples)}] "
                f"{split}/{sample['severity']}/"
                f"{sample['scene']}/{sample['pair']}"
            )

            flow_sea = load_flow(
                searaft_path
            )

            flow_gt = read_flo(
                sample["flow_gt"]
            )

            epe = compute_epe(
                flow_sea,
                flow_gt,
            )

            m_obs_gt = epe_to_observability(
                epe,
                sigma,
            )

            np.save(
                output_path,
                m_obs_gt,
            )

            total_processed += 1

    print()
    print("=" * 60)
    print("M_OBS_GT GENERATION COMPLETE")
    print("=" * 60)
    print(f"Processed: {total_processed}")
    print(f"Skipped:   {total_skipped}")
    print(f"Sigma:     {sigma}")
    print(f"Output:    {output_root}")
    print("=" * 60)


if __name__ == "__main__":
    main()
