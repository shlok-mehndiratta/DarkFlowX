from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import yaml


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

    return PROJECT_ROOT / path


def load_npy(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing cached file: {path}")

    array = np.load(path)

    if not np.isfinite(array).all():
        raise ValueError(f"NaN/Inf detected in: {path}")

    return array.astype(np.float32)


def flow_hwc_to_chw(flow: np.ndarray) -> np.ndarray:
    """
    Convert optical flow from [H,W,2] to [2,H,W].
    """
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(
            f"Expected flow shape [H,W,2], got {flow.shape}"
        )

    return np.transpose(flow, (2, 0, 1))


def feature_hw_to_chw(feature: np.ndarray) -> np.ndarray:
    """
    Convert a single-channel feature [H,W] to [1,H,W].
    """
    if feature.ndim != 2:
        raise ValueError(
            f"Expected feature shape [H,W], got {feature.shape}"
        )

    return feature[None, ...]


class DarkFlowTrainingDataset(Dataset):
    """
    Dataset for the DarkFlow-X joint training pipeline.

    Each sample contains:

        f_sea          : [2,H,W]
        gradient       : [1,H,W]
        localised_norm : [1,H,W]
        m_obs_gt       : [1,H,W]
        flow_gt        : [2,H,W]

    Ground-truth quantities are returned only as training targets.
    """

    def __init__(
        self,
        config_path: str = "darkflow/configs/darkflow.yaml",
        split: str = "train",
        severities: list[str] | None = None,
    ):
        super().__init__()

        if split not in {"train", "val", "test"}:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Expected train, val, or test."
            )

        self.config = load_config(config_path)
        self.split = split

        self.dataset_root = resolve_project_path(
            self.config["dataset"]["root"]
        )

        self.searaft_root = resolve_project_path(
            self.config["outputs"]["searaft"]
        )

        self.feature_root = resolve_project_path(
            self.config["outputs"]["features"]
        )

        self.obs_root = resolve_project_path(
            self.config["outputs"]["observability_gt"]
        )

        self.severities = (
            severities
            if severities is not None
            else self.config["dataset"]["severities"]
        )

        self.scenes = self.config["splits"][split]

        self.samples = self._discover_samples()

    def _discover_samples(self) -> list[dict]:

        samples = []

        for severity in self.severities:

            for scene in self.scenes:

                pair_root = (
                    self.dataset_root
                    / severity
                    / scene
                )

                if not pair_root.exists():
                    raise FileNotFoundError(
                        f"Dataset scene directory not found: "
                        f"{pair_root}"
                    )

                pair_dirs = sorted(
                    p for p in pair_root.iterdir()
                    if p.is_dir()
                )

                for pair_dir in pair_dirs:

                    pair = pair_dir.name

                    flow_gt = pair_dir / "flow_gt.flo"

                    searaft = (
                        self.searaft_root
                        / self.split
                        / severity
                        / scene
                        / f"{pair}.npy"
                    )

                    gradient = (
                        self.feature_root
                        / self.split
                        / severity
                        / scene
                        / "gradient"
                        / f"{pair}.npy"
                    )

                    localised_norm = (
                        self.feature_root
                        / self.split
                        / severity
                        / scene
                        / "localised_norm"
                        / f"{pair}.npy"
                    )

                    m_obs_gt = (
                        self.obs_root
                        / self.split
                        / severity
                        / scene
                        / f"{pair}.npy"
                    )

                    required = [
                        flow_gt,
                        searaft,
                        gradient,
                        localised_norm,
                        m_obs_gt,
                    ]

                    missing = [
                        str(path)
                        for path in required
                        if not path.exists()
                    ]

                    if missing:
                        raise FileNotFoundError(
                            "Missing cached training artifact(s):\n"
                            + "\n".join(missing)
                        )

                    samples.append(
                        {
                            "severity": severity,
                            "scene": scene,
                            "pair": pair,
                            "flow_gt": flow_gt,
                            "f_sea": searaft,
                            "gradient": gradient,
                            "localised_norm": localised_norm,
                            "m_obs_gt": m_obs_gt,
                        }
                    )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:

        sample = self.samples[index]

        flow_gt = flow_hwc_to_chw(
            load_npy(sample["flow_gt"])
        )

        f_sea = flow_hwc_to_chw(
            load_npy(sample["f_sea"])
        )

        gradient = feature_hw_to_chw(
            load_npy(sample["gradient"])
        )

        localised_norm = feature_hw_to_chw(
            load_npy(sample["localised_norm"])
        )

        m_obs_gt = feature_hw_to_chw(
            load_npy(sample["m_obs_gt"])
        )

        spatial_size = flow_gt.shape[-2:]

        for name, array in {
            "F_sea": f_sea,
            "Gradient": gradient,
            "Localised Norm": localised_norm,
            "M_obs_GT": m_obs_gt,
        }.items():

            if array.shape[-2:] != spatial_size:
                raise ValueError(
                    f"Spatial shape mismatch for {name}: "
                    f"expected {spatial_size}, "
                    f"got {array.shape[-2:]}"
                )

        if flow_gt.shape[0] != 2:
            raise ValueError(
                f"F_gt must have 2 channels, got {flow_gt.shape}"
            )

        if f_sea.shape[0] != 2:
            raise ValueError(
                f"F_sea must have 2 channels, got {f_sea.shape}"
            )

        if gradient.shape[0] != 1:
            raise ValueError(
                f"Gradient must have 1 channel, got {gradient.shape}"
            )

        if localised_norm.shape[0] != 1:
            raise ValueError(
                f"Localised Norm must have 1 channel, "
                f"got {localised_norm.shape}"
            )

        if m_obs_gt.shape[0] != 1:
            raise ValueError(
                f"M_obs_GT must have 1 channel, got {m_obs_gt.shape}"
            )

        if not np.isfinite(m_obs_gt).all():
            raise ValueError(
                f"M_obs_GT contains invalid values for "
                f"{sample['scene']}/{sample['pair']}"
            )

        if m_obs_gt.min() < 0.0 or m_obs_gt.max() > 1.0:
            raise ValueError(
                f"M_obs_GT must be in [0,1], got range "
                f"[{m_obs_gt.min()}, {m_obs_gt.max()}]"
            )

        return {
            "f_sea": torch.from_numpy(f_sea),
            "gradient": torch.from_numpy(gradient),
            "localised_norm": torch.from_numpy(localised_norm),
            "m_obs_gt": torch.from_numpy(m_obs_gt),
            "flow_gt": torch.from_numpy(flow_gt),
            "severity": sample["severity"],
            "scene": sample["scene"],
            "pair": sample["pair"],
        }
