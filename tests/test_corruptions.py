"""
Unit tests for the DarkFlow-X physics-based corruption engine.
Tests deterministic seeding, range preservation, and corruption functions.
"""
import numpy as np
import pytest

from darkflow.corruptions import (
    apply_corruption,
    SUPPORTED_FAMILIES,
    SUPPORTED_LEVELS,
)
from darkflow.corruptions.seeds import get_generator, get_pair_generator
from darkflow.corruptions.linearize import srgb_to_linear, linear_to_srgb
from darkflow.corruptions.gt_mask import (
    compute_frame_lost_mask,
    compute_pair_lost_evidence_mask,
)


def test_deterministic_seeding():
    """Verify that identical keys produce identical random sequences via PCG64."""
    rng1 = get_generator("MPI-Sintel", "cave_2", "frame_0001", "darkness", "S2")
    rng2 = get_generator("MPI-Sintel", "cave_2", "frame_0001", "darkness", "S2")
    val1 = rng1.standard_normal(10)
    val2 = rng2.standard_normal(10)
    assert np.allclose(val1, val2), "Seeding should be strictly deterministic."

    # Different frame must produce different sequence
    rng3 = get_generator("MPI-Sintel", "cave_2", "frame_0002", "darkness", "S2")
    val3 = rng3.standard_normal(10)
    assert not np.allclose(val1, val3), "Different frames must have different seeds."


def test_linearize_roundtrip():
    """Test srgb to linear and back preserves values within rounding tolerance."""
    img_srgb = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    img_lin = srgb_to_linear(img_srgb)
    assert img_lin.min() >= 0.0 and img_lin.max() <= 1.0
    assert img_lin.dtype == np.float32

    reconstructed = linear_to_srgb(img_lin, to_uint8=True)
    assert np.allclose(img_srgb.astype(float), reconstructed.astype(float), atol=2.0)


@pytest.mark.parametrize("family", ["darkness", "glare", "clipping", "combined"])
def test_corruption_generation_uint8(family):
    """Test all corruption families execute cleanly and return valid uint8 images."""
    img1 = np.full((64, 64, 3), 128, dtype=np.uint8)
    img2 = np.full((64, 64, 3), 128, dtype=np.uint8)

    # S0 identity check
    out1_s0, out2_s0 = apply_corruption(img1, img2, family=family, level="S0")
    assert np.array_equal(img1, out1_s0)
    assert np.array_equal(img2, out2_s0)

    # S2 severity execution
    out1_s2, out2_s2 = apply_corruption(
        img1, img2,
        family=family,
        level="S2",
        scene="test_scene",
        frame1_id="frame_0001",
        frame2_id="frame_0002"
    )
    assert out1_s2.shape == img1.shape
    assert out2_s2.shape == img2.shape
    assert out1_s2.dtype == np.uint8
    assert out2_s2.dtype == np.uint8


def test_gt_mask_computation():
    """Test ground-truth lost mask returns boolean array of correct shape."""
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    mask = compute_frame_lost_mask(img, family="combined", level="S2")
    assert mask.shape == (64, 64)
    assert mask.dtype == bool

    # Clean frame should have zero lost pixels
    mask_s0 = compute_frame_lost_mask(img, family="darkness", level="S0")
    assert mask_s0.sum() == 0

    # Pair lost evidence mask
    flow_gt = np.zeros((64, 64, 2), dtype=np.float32)
    pair_mask = compute_pair_lost_evidence_mask(img, img, flow_gt, level="S2", family="combined")
    assert pair_mask.shape == (64, 64)
    assert pair_mask.dtype == bool
