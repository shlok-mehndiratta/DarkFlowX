from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Sample:
    severity: str
    scene: str
    pair_dir: Path
    image1: Path
    image2: Path
    flow_gt: Path


def read_flo(path: Path) -> np.ndarray:
    """
    Read a Sintel .flo file.

    Returns
    -------
    np.ndarray
        Flow array with shape [H, W, 2].
    """
    with path.open("rb") as f:
        magic = np.fromfile(f, np.float32, count=1)[0]

        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file: {path}")

        width = int(np.fromfile(f, np.int32, count=1)[0])
        height = int(np.fromfile(f, np.int32, count=1)[0])

        data = np.fromfile(
            f,
            np.float32,
            count=2 * width * height,
        )

    expected = 2 * width * height

    if data.size != expected:
        raise ValueError(
            f"Unexpected .flo size for {path}: "
            f"expected {expected}, got {data.size}"
        )

    return data.reshape(height, width, 2)


def image_to_tensor(path: Path) -> torch.Tensor:
    """
    Load RGB image.

    Returns
    -------
    torch.Tensor
        Float tensor [3, H, W] in [0, 1].
    """
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0

    return (
        torch.from_numpy(array)
        .permute(2, 0, 1)
        .contiguous()
    )


class DarknessDataset(Dataset):
    """
    DarkFlow-X dataset.

    Expected structure:

        dataset_root/
        ├── S0/
        │   └── scene/
        │       └── pair/
        │           ├── frame_01.png
        │           ├── frame_02.png
        │           └── flow_gt.flo
        ├── S1/
        ├── S2/
        ├── S3/
        └── S4/

    Scene splits are supplied externally through the configuration.
    """

    SEVERITIES = ("S0", "S1", "S2", "S3", "S4")

    def __init__(
        self,
        dataset_root: str | Path,
        split: str,
        scene_splits: Dict[str, List[str]],
        severities: List[str] | None = None,
    ):
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.scene_splits = scene_splits

        if split not in scene_splits:
            raise ValueError(
                f"Unknown split '{split}'. "
                f"Available splits: {list(scene_splits)}"
            )

        self.severities = severities or list(self.SEVERITIES)

        invalid = set(self.severities) - set(self.SEVERITIES)

        if invalid:
            raise ValueError(
                f"Invalid severity levels: {sorted(invalid)}"
            )

        self.samples = self._discover_samples()

        if not self.samples:
            raise RuntimeError(
                f"No samples found for split='{split}' "
                f"under {self.dataset_root}"
            )

    def _discover_samples(self) -> List[Sample]:
        allowed_scenes = set(self.scene_splits[self.split])
        samples: List[Sample] = []

        for severity in self.severities:
            severity_dir = self.dataset_root / severity
            if not severity_dir.exists():
                continue

            subdirs = sorted(p for p in severity_dir.iterdir() if p.is_dir())
            if not subdirs:
                continue

            is_nested = any(sub.name in allowed_scenes for sub in subdirs)

            if is_nested:
                for scene_dir in subdirs:
                    if scene_dir.name not in allowed_scenes:
                        continue

                    for pair_dir in sorted(scene_dir.iterdir()):
                        if not pair_dir.is_dir():
                            continue

                        image1 = pair_dir / "frame_01.png"
                        image2 = pair_dir / "frame_02.png"
                        flow_gt = pair_dir / "flow_gt.flo"

                        if not image1.exists() or not image2.exists() or not flow_gt.exists():
                            continue

                        samples.append(
                            Sample(
                                severity=severity,
                                scene=scene_dir.name,
                                pair_dir=pair_dir,
                                image1=image1,
                                image2=image2,
                                flow_gt=flow_gt,
                            )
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
                    flow_gt = pair_dir / "flow_gt.flo"

                    if not image1.exists() or not image2.exists() or not flow_gt.exists():
                        continue

                    samples.append(
                        Sample(
                            severity=severity,
                            scene=matched_scene,
                            pair_dir=pair_dir,
                            image1=image1,
                            image2=image2,
                            flow_gt=flow_gt,
                        )
                    )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def metadata(self, index: int) -> Sample:
        return self.samples[index]

    def __getitem__(self, index: int) -> Dict:
        sample = self.samples[index]

        return {
            "image1": image_to_tensor(
                sample.image1
            ),
            "image2": image_to_tensor(
                sample.image2
            ),
            "flow_gt": torch.from_numpy(
                read_flo(sample.flow_gt)
            ).permute(2, 0, 1).contiguous(),
            "severity": sample.severity,
            "scene": sample.scene,
            "pair": sample.pair_dir.name,
        }
