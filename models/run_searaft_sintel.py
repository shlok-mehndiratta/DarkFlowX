#!/usr/bin/env python3

import sys
import csv
import json
import math
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAINING_DIR = PROJECT_ROOT / "training"
CLEAN_DIR = TRAINING_DIR / "clean"
FLOW_DIR = TRAINING_DIR / "flow"
INVALID_DIR = TRAINING_DIR / "invalid"

RESULTS_DIR = PROJECT_ROOT / "results" / "sea_raft" / "clean"

FLOW_OUT_DIR = RESULTS_DIR / "flows"
INFO_OUT_DIR = RESULTS_DIR / "info"
UNCERTAINTY_OUT_DIR = RESULTS_DIR / "uncertainty"
VIZ_OUT_DIR = RESULTS_DIR / "visualizations"

METRICS_FILE = RESULTS_DIR / "metrics.csv"


# ============================================================
# IMPORT SEA-RAFT
# ============================================================

SEA_RAFT_CORE = PROJECT_ROOT / "third_party" / "SEA-RAFT" / "core"

if str(SEA_RAFT_CORE) not in sys.path:
    sys.path.insert(0, str(SEA_RAFT_CORE))

from raft import RAFT
from safetensors.torch import load_file


CONFIG_PATH = (
    PROJECT_ROOT
    / "third_party"
    / "SEA-RAFT"
    / "config"
    / "eval"
    / "spring-M.json"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "sea_raft_spring_M"
    / "model.safetensors"
)


# ============================================================
# ARGUMENTS COMPATIBILITY
# ============================================================

class RAFTArgs(dict):

    def __getattr__(self, key):
        return self[key]


# ============================================================
# DEVICE
# ============================================================

def choose_device(requested=None):

    if requested:
        return torch.device(requested)

    if torch.backends.mps.is_available():
        print("[INFO] Using Apple MPS")
        return torch.device("mps")

    if torch.cuda.is_available():
        print("[INFO] Using CUDA")
        return torch.device("cuda")

    print("[INFO] Using CPU")
    return torch.device("cpu")


# ============================================================
# LOAD CONFIG
# ============================================================

def load_config():

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    return RAFTArgs(config)


# ============================================================
# CHECKPOINT COMPATIBILITY
# ============================================================

def add_checkpoint_aliases(state_dict):

    aliases = {}

    mapping = {
        "cnet.layer2.0.bn3": "cnet.layer2.0.downsample.1",
        "cnet.layer3.0.bn3": "cnet.layer3.0.downsample.1",
        "fnet.layer2.0.bn3": "fnet.layer2.0.downsample.1",
        "fnet.layer3.0.bn3": "fnet.layer3.0.downsample.1",
    }

    suffixes = [
        "weight",
        "bias",
        "running_mean",
        "running_var",
        "num_batches_tracked",
    ]

    for src_prefix, dst_prefix in mapping.items():

        for suffix in suffixes:

            src = f"{src_prefix}.{suffix}"
            dst = f"{dst_prefix}.{suffix}"

            if src in state_dict and dst not in state_dict:
                aliases[dst] = state_dict[src]

    state_dict.update(aliases)

    return state_dict


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(device):

    print()
    print("=" * 60)
    print("Loading SEA-RAFT")
    print("=" * 60)

    print(f"Config     : {CONFIG_PATH}")
    print(f"Checkpoint : {CHECKPOINT_PATH}")
    print(f"Device     : {device}")

    args = load_config()

    model = RAFT(args)

    state_dict = load_file(
        str(CHECKPOINT_PATH),
        device="cpu"
    )

    state_dict = add_checkpoint_aliases(state_dict)

    missing, unexpected = model.load_state_dict(
        state_dict,
        strict=False
    )

    if missing:
        print(f"[WARN] Missing keys: {len(missing)}")

    if unexpected:
        print(f"[WARN] Unexpected keys: {len(unexpected)}")

    model = model.to(device)
    model.eval()

    print("[OK] SEA-RAFT loaded")

    return model, args


# ============================================================
# IMAGE READING
# ============================================================

def read_image(path):

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Could not read image: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = torch.from_numpy(
        image
    ).permute(2, 0, 1).float()

    return image


# ============================================================
# FLOW READING
# ============================================================

def read_flo(path):

    with open(path, "rb") as f:

        magic = np.fromfile(
            f,
            np.float32,
            count=1
        )[0]

        if magic != 202021.25:
            raise RuntimeError(
                f"Invalid .flo file: {path}"
            )

        width = np.fromfile(
            f,
            np.int32,
            count=1
        )[0]

        height = np.fromfile(
            f,
            np.int32,
            count=1
        )[0]

        data = np.fromfile(
            f,
            np.float32,
            count=2 * width * height
        )

    flow = data.reshape(
        height,
        width,
        2
    )

    return flow


# ============================================================
# FLOW WRITING
# ============================================================

def write_flo(path, flow):

    flow = np.asarray(
        flow,
        dtype=np.float32
    )

    height, width = flow.shape[:2]

    with open(path, "wb") as f:

        np.array(
            [202021.25],
            dtype=np.float32
        ).tofile(f)

        np.array(
            [width],
            dtype=np.int32
        ).tofile(f)

        np.array(
            [height],
            dtype=np.int32
        ).tofile(f)

        flow.tofile(f)


# ============================================================
# FLOW VISUALIZATION
# ============================================================

def flow_to_color(flow):

    fx = flow[..., 0]
    fy = flow[..., 1]

    magnitude, angle = cv2.cartToPolar(
        fx,
        fy,
        angleInDegrees=True
    )

    hsv = np.zeros(
        (flow.shape[0], flow.shape[1], 3),
        dtype=np.uint8
    )

    hsv[..., 0] = (
        angle / 2
    ).astype(np.uint8)

    hsv[..., 1] = 255

    # Robust normalization so huge outliers
    # do not dominate visualization.
    scale = np.percentile(
        magnitude,
        99
    )

    if scale > 0:
        value = np.clip(
            magnitude / scale * 255,
            0,
            255
        )
    else:
        value = np.zeros_like(magnitude)

    hsv[..., 2] = value.astype(np.uint8)

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )


# ============================================================
# UNCERTAINTY
# ============================================================

def derive_uncertainty(info):

    """
    SEA-RAFT info tensor:

        info[:, 0:2] -> mixture weights
        info[:, 2:4] -> log-b parameters

    We convert this into a scalar uncertainty estimate
    following the SEA-RAFT representation.
    """

    raw_b = info[:, 2:]

    weight = info[:, :2]

    log_b = torch.zeros_like(raw_b)

    # SEA-RAFT default bounds from its evaluation logic.
    # These are read from args in the calling function.
    return raw_b, weight


def compute_uncertainty(info, args):

    raw_b = info[:, 2:]

    weight = info[:, :2]

    if not getattr(args, "use_var", False):

        var_max = 0
        var_min = 0

    else:

        var_max = args.var_max
        var_min = args.var_min

    log_b = torch.zeros_like(raw_b)

    log_b[:, 0] = torch.clamp(
        raw_b[:, 0],
        min=0,
        max=var_max
    )

    log_b[:, 1] = torch.clamp(
        raw_b[:, 1],
        min=var_min,
        max=0
    )

    mixture_weights = torch.softmax(
        weight,
        dim=1
    )

    variance = torch.sum(
        mixture_weights
        * torch.exp(log_b),
        dim=1
    )

    return variance


# ============================================================
# SINGLE PAIR INFERENCE
# ============================================================

@torch.inference_mode()
def run_pair(
    model,
    args,
    image1_path,
    image2_path,
    device
):

    image1 = read_image(image1_path)
    image2 = read_image(image2_path)

    height = image1.shape[1]
    width = image1.shape[2]

    image1 = image1.unsqueeze(0).to(device)
    image2 = image2.unsqueeze(0).to(device)

    start = time.perf_counter()

    output = model(
        image1,
        image2,
        iters=args.iters,
        test_mode=True
    )

    elapsed = time.perf_counter() - start

    flow = output["flow"][-1]
    info = output["info"][-1]

    # SEA-RAFT itself unpads its output.
    flow = flow[0]
    info = info[0]

    flow_np = (
        flow
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    info_np = (
        info
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    uncertainty = compute_uncertainty(
        info.unsqueeze(0),
        args
    )[0]

    uncertainty_np = (
        uncertainty
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    assert flow_np.shape[:2] == (height, width)

    return (
        flow_np,
        info_np,
        uncertainty_np,
        elapsed
    )


# ============================================================
# VALIDITY MASK
# ============================================================

def read_valid_mask(path, shape):

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise RuntimeError(
            f"Could not read invalid mask: {path}"
        )

    if mask.shape != shape:
        raise RuntimeError(
            f"Mask shape {mask.shape} != GT shape {shape}"
        )

    # Sintel invalid masks mark invalid pixels.
    valid = mask == 0

    return valid


# ============================================================
# EPE
# ============================================================

def compute_epe(pred, gt, valid_mask):

    error = pred - gt

    epe = np.sqrt(
        np.sum(
            error ** 2,
            axis=2
        )
    )

    finite = np.isfinite(gt).all(axis=2)

    magnitude = np.sqrt(
        np.sum(
            gt ** 2,
            axis=2
        )
    )

    valid = (
        valid_mask
        & finite
        & (magnitude < 1e9)
    )

    valid_epe = epe[valid]

    if len(valid_epe) == 0:

        return {
            "epe": np.nan,
            "valid_pixels": 0,
            "px1": np.nan,
            "px3": np.nan,
            "px5": np.nan,
        }

    return {
        "epe": float(np.mean(valid_epe)),
        "valid_pixels": int(valid_epe.size),
        "px1": float(np.mean(valid_epe < 1.0)),
        "px3": float(np.mean(valid_epe < 3.0)),
        "px5": float(np.mean(valid_epe < 5.0)),
    }


# ============================================================
# PAIR ENUMERATION
# ============================================================

def enumerate_pairs(scene=None):

    scenes = []

    if scene:

        scene_dir = CLEAN_DIR / scene

        if not scene_dir.exists():
            raise RuntimeError(
                f"Scene does not exist: {scene_dir}"
            )

        scenes = [scene_dir]

    else:

        scenes = sorted(
            p
            for p in CLEAN_DIR.iterdir()
            if p.is_dir()
            and not p.name.startswith(".")
        )

    pairs = []

    for scene_dir in scenes:

        frames = sorted(
            scene_dir.glob("*.png")
        )

        for i in range(
            len(frames) - 1
        ):

            frame1 = frames[i]
            frame2 = frames[i + 1]

            frame_name = frame1.stem

            gt_path = (
                FLOW_DIR
                / scene_dir.name
                / f"{frame_name}.flo"
            )

            invalid_path = (
                INVALID_DIR
                / scene_dir.name
                / f"{frame_name}.png"
            )

            if not gt_path.exists():
                print(
                    f"[WARN] Missing GT: {gt_path}"
                )
                continue

            if not invalid_path.exists():
                print(
                    f"[WARN] Missing invalid mask: "
                    f"{invalid_path}"
                )
                continue

            pairs.append({
                "scene": scene_dir.name,
                "frame": frame_name,
                "image1": frame1,
                "image2": frame2,
                "gt": gt_path,
                "invalid": invalid_path,
            })

    return pairs


# ============================================================
# OUTPUT PATHS
# ============================================================

def output_paths(pair):

    scene = pair["scene"]
    frame = pair["frame"]

    return {
        "flow": (
            FLOW_OUT_DIR
            / scene
            / f"{frame}.npy"
        ),

        "flow_flo": (
            FLOW_OUT_DIR
            / scene
            / f"{frame}.flo"
        ),

        "info": (
            INFO_OUT_DIR
            / scene
            / f"{frame}.npy"
        ),

        "uncertainty": (
            UNCERTAINTY_OUT_DIR
            / scene
            / f"{frame}.npy"
        ),

        "visualization": (
            VIZ_OUT_DIR
            / scene
            / f"{frame}.png"
        ),
    }


# ============================================================
# METRICS
# ============================================================

METRIC_FIELDS = [
    "global_index",
    "scene",
    "frame",
    "epe",
    "px1",
    "px3",
    "px5",
    "valid_pixels",
    "inference_seconds",
]


def append_metrics(row):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    exists = METRICS_FILE.exists()

    with open(
        METRICS_FILE,
        "a",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=METRIC_FIELDS
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Run SEA-RAFT on Sintel training pairs."
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Global pair index to start from."
    )

    parser.add_argument(
        "--num-pairs",
        type=int,
        default=None,
        help="Number of pairs to process."
    )

    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Run only one Sintel scene."
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["mps", "cpu", "cuda"],
        help="Inference device."
    )

    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="Override SEA-RAFT iteration count."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print selected pairs."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run pairs whose outputs already exist."
    )

    args_cli = parser.parse_args()

    # --------------------------------------------------------
    # ENUMERATE
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("SEA-RAFT Sintel Runner")
    print("=" * 60)

    print(f"Training dir : {TRAINING_DIR}")
    print(f"Clean dir    : {CLEAN_DIR}")

    pairs = enumerate_pairs(
        scene=args_cli.scene
    )

    total = len(pairs)

    print(f"Total pairs  : {total}")

    if total == 0:
        print("[ERROR] No pairs found.")
        return

    start = max(
        0,
        args_cli.start
    )

    if args_cli.num_pairs is None:
        end = total
    else:
        end = min(
            total,
            start + args_cli.num_pairs
        )

    selected = pairs[start:end]

    print(
        f"Selected     : {start} -> {end - 1}"
    )

    print(
        f"Count        : {len(selected)}"
    )

    # --------------------------------------------------------
    # DRY RUN
    # --------------------------------------------------------

    if args_cli.dry_run:

        print()
        print("Selected pairs:")

        for i, pair in enumerate(
            selected,
            start=start
        ):

            print(
                f"[{i}] "
                f"{pair['scene']}/"
                f"{pair['frame']}"
            )

        return

    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = choose_device(
        args_cli.device
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model, model_args = load_model(
        device
    )

    if args_cli.iters is not None:

        model_args.iters = args_cli.iters

    print()
    print(
        f"SEA-RAFT iterations: {model_args.iters}"
    )

    # --------------------------------------------------------
    # PROCESS
    # --------------------------------------------------------

    processed = 0
    skipped = 0
    failed = 0

    total_time = 0.0

    for local_idx, pair in enumerate(
        selected
    ):

        global_idx = start + local_idx

        outputs = output_paths(pair)

        for path in outputs.values():
            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

        print()
        print("-" * 60)

        print(
            f"[{global_idx + 1}/{total}] "
            f"{pair['scene']}/"
            f"{pair['frame']}"
        )

        print(
            f"  {pair['image1'].name}"
            f" -> "
            f"{pair['image2'].name}"
        )

        # ----------------------------------------------------
        # SKIP EXISTING
        # ----------------------------------------------------

        if (
            not args_cli.overwrite
            and outputs["flow"].exists()
            and outputs["info"].exists()
            and outputs["uncertainty"].exists()
        ):

            print(
                "  [SKIP] Outputs already exist"
            )

            skipped += 1
            continue

        try:

            # ------------------------------------------------
            # INFERENCE
            # ------------------------------------------------

            flow_pred, info, uncertainty, elapsed = run_pair(
                model=model,
                args=model_args,
                image1_path=pair["image1"],
                image2_path=pair["image2"],
                device=device
            )

            # ------------------------------------------------
            # GT
            # ------------------------------------------------

            gt = read_flo(
                pair["gt"]
            )

            valid_mask = read_valid_mask(
                pair["invalid"],
                gt.shape[:2]
            )

            # ------------------------------------------------
            # METRICS
            # ------------------------------------------------

            metrics = compute_epe(
                flow_pred,
                gt,
                valid_mask
            )

            # ------------------------------------------------
            # SAVE FLOW
            # ------------------------------------------------

            np.save(
                outputs["flow"],
                flow_pred
            )

            write_flo(
                outputs["flow_flo"],
                flow_pred
            )

            # ------------------------------------------------
            # SAVE INFO
            # ------------------------------------------------

            np.save(
                outputs["info"],
                info
            )

            # ------------------------------------------------
            # SAVE UNCERTAINTY
            # ------------------------------------------------

            np.save(
                outputs["uncertainty"],
                uncertainty
            )

            # ------------------------------------------------
            # VISUALIZATION
            # ------------------------------------------------

            flow_vis = flow_to_color(
                flow_pred
            )

            cv2.imwrite(
                str(outputs["visualization"]),
                flow_vis
            )

            # ------------------------------------------------
            # METRICS CSV
            # ------------------------------------------------

            row = {
                "global_index": global_idx,
                "scene": pair["scene"],
                "frame": pair["frame"],
                "epe": metrics["epe"],
                "px1": metrics["px1"],
                "px3": metrics["px3"],
                "px5": metrics["px5"],
                "valid_pixels": metrics["valid_pixels"],
                "inference_seconds": elapsed,
            }

            append_metrics(row)

            # ------------------------------------------------
            # PRINT
            # ------------------------------------------------

            print(
                f"  EPE       : {metrics['epe']:.4f}"
            )

            print(
                f"  <1px      : {metrics['px1'] * 100:.2f}%"
            )

            print(
                f"  <3px      : {metrics['px3'] * 100:.2f}%"
            )

            print(
                f"  <5px      : {metrics['px5'] * 100:.2f}%"
            )

            print(
                f"  Valid px  : {metrics['valid_pixels']:,}"
            )

            print(
                f"  Inference : {elapsed:.2f}s"
            )

            processed += 1
            total_time += elapsed

        except Exception as e:

            failed += 1

            print(
                f"  [ERROR] {type(e).__name__}: {e}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 60)
    print("RUN COMPLETE")
    print("=" * 60)

    print(
        f"Processed : {processed}"
    )

    print(
        f"Skipped   : {skipped}"
    )

    print(
        f"Failed    : {failed}"
    )

    if processed > 0:

        print(
            f"Total inference time : "
            f"{total_time:.2f}s"
        )

        print(
            f"Average pair time    : "
            f"{total_time / processed:.2f}s"
        )

    print()
    print(
        f"Results: {RESULTS_DIR}"
    )


if __name__ == "__main__":
    main()
