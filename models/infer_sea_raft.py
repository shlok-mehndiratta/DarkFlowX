import sys
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import safetensors.torch


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SEA_RAFT_ROOT = PROJECT_ROOT / "third_party" / "SEA-RAFT"
SEA_RAFT_CORE = SEA_RAFT_ROOT / "core"

CONFIG_PATH = (
    SEA_RAFT_ROOT
    / "config"
    / "eval"
    / "spring-M.json"
)

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "sea_raft_spring_M"
    / "model.safetensors"
)


# ============================================================
# Import SEA-RAFT
# ============================================================

if not SEA_RAFT_CORE.is_dir():
    raise FileNotFoundError(
        f"SEA-RAFT core directory not found: {SEA_RAFT_CORE}"
    )

if str(SEA_RAFT_CORE) not in sys.path:
    sys.path.insert(0, str(SEA_RAFT_CORE))

from raft import RAFT


# ============================================================
# Helpers
# ============================================================

class RAFTArgs(dict):
    """
    SEA-RAFT expects argparse-style attribute access.
    This adapter allows both args["x"] and args.x.
    """
    __getattr__ = dict.__getitem__


def choose_device():
    """
    Prefer CUDA if available, then Apple MPS, then CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_config(config_path=None):
    """
    Load SEA-RAFT configuration.
    """
    config_path = Path(config_path) if config_path else CONFIG_PATH

    if not config_path.is_file():
        raise FileNotFoundError(
            f"SEA-RAFT config not found: {config_path}"
        )

    with open(config_path, "r") as f:
        config = json.load(f)

    return RAFTArgs(**config)


def add_checkpoint_aliases(state_dict):
    """
    The Hugging Face SEA-RAFT checkpoint stores BatchNorm
    parameters under:

        *.bn3.*

    while the current model exposes the same module through:

        *.downsample.1.*

    These are aliases of the same BatchNorm module.

    Add the missing state_dict aliases so strict loading succeeds.
    """

    prefixes = [
        "cnet.layer2.0",
        "cnet.layer3.0",
        "fnet.layer2.0",
        "fnet.layer3.0",
    ]

    suffixes = [
        "weight",
        "bias",
        "running_mean",
        "running_var",
        "num_batches_tracked",
    ]

    added = 0

    for prefix in prefixes:
        for suffix in suffixes:

            source = f"{prefix}.bn3.{suffix}"
            target = f"{prefix}.downsample.1.{suffix}"

            if source in state_dict and target not in state_dict:
                state_dict[target] = state_dict[source]
                added += 1

    return added


def load_model(checkpoint=None, device=None):
    """
    Construct SEA-RAFT and load the synthetic-pretrained checkpoint.
    """

    checkpoint = (
        Path(checkpoint)
        if checkpoint
        else DEFAULT_CHECKPOINT
    )

    device = (
        torch.device(device)
        if device
        else choose_device()
    )

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"SEA-RAFT checkpoint not found: {checkpoint}"
        )

    args = load_config()

    print("Creating SEA-RAFT model...")

    model = RAFT(args)

    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("\nLoading checkpoint...")

    state_dict = safetensors.torch.load_file(
        str(checkpoint),
        device="cpu"
    )

    print(
        "Original checkpoint tensors:",
        len(state_dict)
    )

    added = add_checkpoint_aliases(state_dict)

    print(
        "Compatibility tensors added:",
        added
    )

    result = model.load_state_dict(
        state_dict,
        strict=True
    )

    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "SEA-RAFT checkpoint loading failed.\n"
            f"Missing keys: {result.missing_keys}\n"
            f"Unexpected keys: {result.unexpected_keys}"
        )

    model = model.to(device)
    model.eval()

    print("SEA-RAFT checkpoint loaded successfully.")

    return model, args


def read_image(image_path):
    """
    Read image as RGB float tensor in [0,255].

    Returns:
        Tensor of shape (3,H,W)
    """

    image_path = Path(image_path)

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = np.ascontiguousarray(image)

    tensor = (
        torch.from_numpy(image)
        .permute(2, 0, 1)
        .float()
    )

    return tensor


def pad_to_multiple(image1, image2, multiple=8):
    """
    Pad both images to dimensions divisible by 8.

    Replication padding is used so the original image dimensions
    can be restored after inference.
    """

    _, height, width = image1.shape

    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple

    if pad_h or pad_w:

        image1 = F.pad(
            image1,
            (0, pad_w, 0, pad_h),
            mode="replicate"
        )

        image2 = F.pad(
            image2,
            (0, pad_w, 0, pad_h),
            mode="replicate"
        )

    return (
        image1,
        image2,
        height,
        width
    )


def compute_uncertainty(info, args):
    """
    Reproduce SEA-RAFT's uncertainty computation from custom.py.

    SEA-RAFT predicts:
        info[:, 0:2] -> mixture weights
        info[:, 2:4] -> log variance parameters

    Returns:
        uncertainty map of shape (H,W)
    """

    raw_b = info[:, 2:]

    weight = F.softmax(
        info[:, :2],
        dim=1
    )

    # SEA-RAFT config:
    # var_min = 0
    # var_max = 10

    log_b0 = torch.clamp(
        raw_b[:, 0:1],
        min=args.var_min,
        max=args.var_max
    )

    log_b1 = torch.clamp(
        raw_b[:, 1:2],
        min=args.var_min,
        max=args.var_max
    )

    log_b = torch.cat(
        [log_b0, log_b1],
        dim=1
    )

    uncertainty = (
        log_b * weight
    ).sum(
        dim=1,
        keepdim=True
    )

    return uncertainty[:, 0]


# ============================================================
# Main inference function
# ============================================================

@torch.inference_mode()
def run_inference(
    img1_path,
    img2_path,
    device=None,
    checkpoint=None,
    model=None,
    args=None,
):
    """
    Run SEA-RAFT optical flow inference.

    Returns:

        {
            "flow":       numpy array (2,H,W),
            "uncertainty": numpy array (H,W)
        }
    """

    device = (
        torch.device(device)
        if device
        else choose_device()
    )

    if model is None or args is None:
        model, args = load_model(
            checkpoint=checkpoint,
            device=device
        )

    image1 = read_image(img1_path)
    image2 = read_image(img2_path)

    if image1.shape != image2.shape:
        raise ValueError(
            "Input images must have identical dimensions. "
            f"Got {tuple(image1.shape)} and "
            f"{tuple(image2.shape)}"
        )

    image1, image2, original_h, original_w = (
        pad_to_multiple(
            image1,
            image2,
            multiple=8
        )
    )

    image1 = image1.unsqueeze(0).to(device)
    image2 = image2.unsqueeze(0).to(device)

    print(
        f"Running SEA-RAFT on {device}..."
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    result = model(
        image1,
        image2,
        iters=args.iters,
        test_mode=True
    )

    flow = result["final"]

    # SEA-RAFT returns info predictions as a list
    # (one prediction per refinement iteration).
    # Use the final iteration's uncertainty information.
    info_predictions = result["info"]
    if isinstance(info_predictions, (list, tuple)):
        if len(info_predictions) == 0:
            raise RuntimeError(
                "SEA-RAFT returned an empty info prediction list."
            )
        info = info_predictions[-1]
    else:
        info = info_predictions

    # --------------------------------------------------------
    # Remove padding
    # --------------------------------------------------------

    flow = flow[
        :,
        :,
        :original_h,
        :original_w
    ]

    info = info[
        :,
        :,
        :original_h,
        :original_w
    ]

    # --------------------------------------------------------
    # Convert uncertainty
    # --------------------------------------------------------

    uncertainty = compute_uncertainty(
        info,
        args
    )

    # --------------------------------------------------------
    # CPU / NumPy
    # --------------------------------------------------------

    flow = (
        flow[0]
        .float()
        .cpu()
        .numpy()
    )

    uncertainty = (
        uncertainty[0]
        .float()
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    expected_flow_shape = (
        2,
        original_h,
        original_w
    )

    expected_uncertainty_shape = (
        original_h,
        original_w
    )

    if flow.shape != expected_flow_shape:
        raise RuntimeError(
            f"Unexpected flow shape: {flow.shape}; "
            f"expected {expected_flow_shape}"
        )

    if uncertainty.shape != expected_uncertainty_shape:
        raise RuntimeError(
            f"Unexpected uncertainty shape: "
            f"{uncertainty.shape}; expected "
            f"{expected_uncertainty_shape}"
        )

    if not np.isfinite(flow).all():
        raise RuntimeError(
            "SEA-RAFT produced non-finite flow values."
        )

    if not np.isfinite(uncertainty).all():
        raise RuntimeError(
            "SEA-RAFT produced non-finite uncertainty values."
        )

    return {
        "flow": flow,
        "uncertainty": uncertainty,
    }


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="SEA-RAFT optical flow inference"
    )

    parser.add_argument(
        "--img1",
        required=True
    )

    parser.add_argument(
        "--img2",
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        default=None
    )

    parser.add_argument(
        "--device",
        choices=["mps", "cpu", "cuda"],
        default=None
    )

    args_cli = parser.parse_args()

    result = run_inference(
        img1_path=args_cli.img1,
        img2_path=args_cli.img2,
        device=args_cli.device,
        checkpoint=args_cli.checkpoint,
    )

    flow = result["flow"]
    uncertainty = result["uncertainty"]

    magnitude = np.sqrt(
        flow[0] ** 2 +
        flow[1] ** 2
    )

    print()
    print("========================================")
    print("SEA-RAFT INFERENCE SUCCESS")
    print("========================================")

    print(
        "Flow shape       :",
        flow.shape
    )

    print(
        "Uncertainty shape:",
        uncertainty.shape
    )

    print(
        "Flow finite      :",
        np.isfinite(flow).all()
    )

    print(
        "Uncertainty finite:",
        np.isfinite(uncertainty).all()
    )

    print(
        "Mean flow magnitude:",
        float(magnitude.mean())
    )

    print(
        "Max flow magnitude :",
        float(magnitude.max())
    )

    print(
        "Mean uncertainty   :",
        float(uncertainty.mean())
    )

    print(
        "Min uncertainty    :",
        float(uncertainty.min())
    )

    print(
        "Max uncertainty    :",
        float(uncertainty.max())
    )
