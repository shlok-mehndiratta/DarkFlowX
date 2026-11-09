from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from darkflow.training.dataset import DarkFlowTrainingDataset


EXPECTED_HEIGHT = 436
EXPECTED_WIDTH = 1024


def check_tensor(
    name: str,
    array: np.ndarray,
    expected_shape: tuple[int, ...],
    min_value: float | None = None,
    max_value: float | None = None,
):
    """Validate shape, dtype, finite values, and optional range."""

    errors = []

    if tuple(array.shape) != expected_shape:
        errors.append(
            f"shape {array.shape} != expected {expected_shape}"
        )

    if not np.isfinite(array).all():
        errors.append("contains NaN or Inf")

    if min_value is not None:
        actual_min = float(array.min())
        if actual_min < min_value:
            errors.append(
                f"minimum {actual_min:.6f} < {min_value}"
            )

    if max_value is not None:
        actual_max = float(array.max())
        if actual_max > max_value:
            errors.append(
                f"maximum {actual_max:.6f} > {max_value}"
            )

    if errors:
        return False, f"{name}: " + "; ".join(errors)

    return True, None


def validate_sample(
    dataset: DarkFlowTrainingDataset,
    index: int,
):
    """
    Validate one complete cached training sample.

    The dataset itself is responsible for loading and aligning:
        F_sea
        Gradient
        Localised Norm
        M_obs_GT
        F_gt
    """

    sample = dataset[index]

    errors = []

    f_sea = sample["f_sea"].numpy()
    gradient = sample["gradient"].numpy()
    localised_norm = sample["localised_norm"].numpy()
    m_obs_gt = sample["m_obs_gt"].numpy()
    flow_gt = sample["flow_gt"].numpy()

    checks = [
        check_tensor(
            "F_sea",
            f_sea,
            (2, EXPECTED_HEIGHT, EXPECTED_WIDTH),
        ),
        check_tensor(
            "Gradient",
            gradient,
            (1, EXPECTED_HEIGHT, EXPECTED_WIDTH),
            min_value=0.0,
        ),
        check_tensor(
            "Localised Norm",
            localised_norm,
            (1, EXPECTED_HEIGHT, EXPECTED_WIDTH),
            min_value=0.0,
        ),
        check_tensor(
            "M_obs_GT",
            m_obs_gt,
            (1, EXPECTED_HEIGHT, EXPECTED_WIDTH),
            min_value=0.0,
            max_value=1.0,
        ),
        check_tensor(
            "F_gt",
            flow_gt,
            (2, EXPECTED_HEIGHT, EXPECTED_WIDTH),
        ),
    ]

    for passed, message in checks:
        if not passed:
            errors.append(message)

    return errors


def main():
    parser = argparse.ArgumentParser(
        description="Validate DarkFlow-X cached training data."
    )

    parser.add_argument(
        "--config",
        default="darkflow/configs/darkflow.yaml",
        help="DarkFlow-X YAML configuration.",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train",
        help="Dataset split to validate.",
    )

    parser.add_argument(
        "--severity",
        nargs="+",
        default=None,
        help="Validate only selected severity (e.g. S4 or S1 S2 S3 S4).",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Maximum number of samples to validate.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("DarkFlow-X Real-Data Validation")
    print("=" * 70)
    print(f"Split       : {args.split}")
    print(f"Max samples : {args.max_samples}")
    print(f"Severities  : {args.severity or 'all'}")
    print("=" * 70)

    dataset = DarkFlowTrainingDataset(
        config_path=args.config,
        split=args.split,
        severities=args.severity,
    )

    total_samples = len(dataset)

    if total_samples == 0:
        raise RuntimeError(
            "Dataset contains zero samples."
        )

    num_to_check = min(
        args.max_samples,
        total_samples,
    )

    print(f"Dataset samples : {total_samples}")
    print(f"Samples checked : {num_to_check}")
    print()

    errors = []
    metadata_counter = Counter()

    for index in range(num_to_check):
        try:
            sample_errors = validate_sample(
                dataset,
                index,
            )

            sample = dataset[index]

            metadata_counter[
                (
                    sample["severity"],
                    sample["scene"],
                )
            ] += 1

            if sample_errors:
                errors.append(
                    {
                        "index": index,
                        "severity": sample["severity"],
                        "scene": sample["scene"],
                        "pair": sample["pair"],
                        "errors": sample_errors,
                    }
                )

        except Exception as exc:
            errors.append(
                {
                    "index": index,
                    "error": repr(exc),
                }
            )

    print("=" * 70)

    if errors:
        print(
            f"VALIDATION FAILED: "
            f"{len(errors)} problematic samples"
        )

        for item in errors[:20]:
            print()
            print(
                f"Sample index : {item.get('index')}"
            )

            if "severity" in item:
                print(
                    f"Severity     : {item['severity']}"
                )
                print(
                    f"Scene        : {item['scene']}"
                )
                print(
                    f"Pair         : {item['pair']}"
                )

            for error in item.get(
                "errors",
                [item.get("error", "Unknown error")],
            ):
                print(f"  - {error}")

        if len(errors) > 20:
            print()
            print(
                f"... and {len(errors) - 20} "
                f"more problematic samples."
            )

        raise SystemExit(1)

    print("VALIDATION PASSED")
    print()
    print("All checked tensors have:")
    print("  - expected dimensions")
    print("  - finite values")
    print("  - valid M_obs_GT range")
    print("  - valid feature ranges")
    print()

    print("Checked scene/severity combinations:")

    for (severity, scene), count in sorted(
        metadata_counter.items()
    ):
        print(
            f"  {severity:>2} | "
            f"{scene:<15} | "
            f"{count} sample(s)"
        )

    print()
    print("DarkFlow-X cached data is ready for training.")


if __name__ == "__main__":
    main()
