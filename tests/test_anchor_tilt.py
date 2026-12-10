"""Tests for anchor placement: yaw-preserving tilts and the floor-footprint pivot."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scipy.spatial.transform import Rotation

from moca.data.dataset import (
    _apply_part_transform,
    _part_translation,
    _sample_tilt_rotation,
)


def test_tilt_has_zero_yaw_twist():
    # Rotation axis lies in the xz-plane, so the quaternion's y component is
    # exactly zero: no twist about the vertical axis.
    for seed in range(50):
        rot = _sample_tilt_rotation(180.0, np.random.default_rng(seed))
        qx, qy, qz, qw = rot.as_quat()
        assert abs(qy) < 1e-12


def test_tilt_respects_max_angle():
    for seed in range(50):
        rot = _sample_tilt_rotation(30.0, np.random.default_rng(seed))
        assert rot.magnitude() <= np.deg2rad(30.0) + 1e-9


def test_tilt_is_seeded():
    a = _sample_tilt_rotation(180.0, np.random.default_rng(7)).as_matrix()
    b = _sample_tilt_rotation(180.0, np.random.default_rng(7)).as_matrix()
    c = _sample_tilt_rotation(180.0, np.random.default_rng(8)).as_matrix()
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_reconstruction_invariant_with_tilted_anchor():
    # Mirror the _proc_part bookkeeping: input = rot.apply(gt - center),
    # stored rotation = rot.inv().as_matrix(), stored translation = center.
    # The dataset invariant pointclouds_gt == pointclouds @ R.T + t must hold.
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(500, 3))
    center = gt.mean(axis=0)
    rot = _sample_tilt_rotation(180.0, rng)
    inp = rot.apply(gt - center)
    stored_r = rot.inv().as_matrix()
    rebuilt = inp @ stored_r.T + center
    assert np.allclose(rebuilt, gt, atol=1e-10)


def _anchor_rotations(rng):
    """The stored rotation matrices the three anchor_orientation modes produce."""
    return {
        "keep": np.eye(3),
        "tilt_only": _sample_tilt_rotation(180.0, rng).inv().as_matrix(),
        "free": Rotation.random(random_state=3).inv().as_matrix(),
    }


def test_floor_anchor_keeps_reconstruction_invariant():
    # Mirror the _proc_part bookkeeping for an anchor pivoted on its floor
    # footprint: input = (gt - pivot) @ R + pivot, stored translation from
    # _part_translation. The invariant gt == input @ R.T + t must survive the
    # off-centre pivot for every orientation mode.
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(500, 3)) + np.array([0.3, 0.6, -0.2])
    center = gt.mean(axis=0)
    pivot = np.array([center[0], 0.0, center[2]])
    for mode, stored_r in _anchor_rotations(rng).items():
        inp = _apply_part_transform(gt, pivot, stored_r, pivot)
        trans = _part_translation(pivot, stored_r, pivot)
        assert np.allclose(inp @ stored_r.T + trans, gt, atol=1e-10), mode


def test_floor_anchor_rotates_about_its_footprint():
    # The footprint itself is the only fixed point: the anchor stays at the
    # object's place on y=0 instead of collapsing onto the origin.
    rng = np.random.default_rng(1)
    pivot = np.array([0.25, 0.0, -0.4])
    for mode, stored_r in _anchor_rotations(rng).items():
        moved = _apply_part_transform(pivot[None, :], pivot, stored_r, pivot)
        assert np.allclose(moved[0], pivot, atol=1e-12), mode


def test_keep_floor_anchor_is_observed_at_gt_pose():
    rng = np.random.default_rng(2)
    gt = rng.normal(size=(200, 3)) + np.array([0.1, 0.5, 0.2])
    center = gt.mean(axis=0)
    pivot = np.array([center[0], 0.0, center[2]])
    inp = _apply_part_transform(gt, pivot, np.eye(3), pivot)
    trans = _part_translation(pivot, np.eye(3), pivot)
    assert np.allclose(inp, gt, atol=1e-12)
    assert np.allclose(trans, np.zeros(3), atol=1e-12)


def test_identity_placement_is_bit_exact():
    # A 'keep' anchor standing on its footprint must come out of the loader as the
    # GT anchor itself, not as (p - pivot) + pivot: in float32 that round-trip costs
    # half a ULP, which showed up as a 6e-08 offset on every val anchor.
    rng = np.random.default_rng(0)
    gt = (rng.normal(size=(500, 3)) + np.array([0.3, 0.6, -0.2])).astype(np.float32)
    center = gt.mean(axis=0)
    pivot = np.array([center[0], 0.0, center[2]], dtype=np.float32)
    placed = _apply_part_transform(gt, pivot, np.eye(3), pivot)
    assert np.array_equal(placed, gt), "identity placement must be bit-for-bit"
    assert np.allclose(_part_translation(pivot, np.eye(3), pivot), np.zeros(3), atol=0.0)


def test_non_anchor_parts_stay_centered():
    # shift=0 keeps the old convention: input centered at the origin, stored
    # translation equal to the part centroid.
    rng = np.random.default_rng(3)
    gt = rng.normal(size=(200, 3)) + np.array([-0.7, 0.9, 0.4])
    center = gt.mean(axis=0)
    stored_r = Rotation.random(random_state=5).inv().as_matrix()
    shift = np.zeros(3)
    inp = _apply_part_transform(gt, center, stored_r, shift)
    trans = _part_translation(center, stored_r, shift)
    assert np.allclose(inp.mean(axis=0), np.zeros(3), atol=1e-10)
    assert np.allclose(trans, center, atol=1e-12)
    assert np.allclose(inp @ stored_r.T + trans, gt, atol=1e-10)


def test_invalid_anchor_orientation_rejected():
    import pytest

    from moca.data.dataset import PointCloudDataset

    with pytest.raises((ValueError, FileNotFoundError)) as excinfo:
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            anchor_orientation="sideways",
        )
    # The orientation check must fire before any file access.
    assert "anchor_orientation" in str(excinfo.value)


def test_tilt_requires_anchor_free_and_common_floor():
    import pytest

    from moca.data.dataset import PointCloudDataset

    with pytest.raises(ValueError, match="anchor_free"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            anchor_orientation="tilt_only",
            anchor_free=False,
            common_floor_enabled=True,
        )
    with pytest.raises(ValueError, match="common_floor"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            anchor_orientation="tilt_only",
            anchor_free=True,
            common_floor_enabled=False,
        )


def test_floor_adjacent_anchor_uses_tolerance_band():
    from moca.data.dataset import PointCloudDataset

    counts = np.array([10, 500, 300])
    # part 0 dangles lowest; part 1 rests 0.1% of height higher; part 2 floats high
    distances = np.array([0.0, 0.001, 0.5], dtype=np.float32)
    # exact-equality behavior (tolerance 0): the tiny dangling part wins
    assert PointCloudDataset._largest_floor_adjacent_part(counts, distances, 0.0) == 0
    # with a 2%-of-height band (height 1.0 -> 0.02), the largest touching part wins
    assert PointCloudDataset._largest_floor_adjacent_part(counts, distances, 0.02) == 1
    # far-away parts never become candidates
    assert PointCloudDataset._largest_floor_adjacent_part(counts, np.array([0.5, 0.6, 0.7], dtype=np.float32), 0.02) == 0


def test_largest_area_anchor_breaks_token_count_ties():
    from moca.data.dataset import PointCloudDataset

    ds = PointCloudDataset.__new__(PointCloudDataset)
    ds.anchor_selection_mode = "largest_area"
    # token counts saturate at the budget cap, so the two big parts tie
    counts = np.array([512, 512, 192])
    distances = np.zeros(3, dtype=np.float32)
    assert ds._select_anchor_idx(counts, distances, 1.0, areas=np.array([0.06, 0.2, 0.01])) == 1
    # no usable areas: fall back to the count rule
    assert ds._select_anchor_idx(counts, distances, 1.0) == 0
    assert ds._select_anchor_idx(counts, distances, 1.0, areas=np.zeros(3)) == 0
    # the other modes ignore areas
    ds.anchor_selection_mode = "largest_part"
    assert ds._select_anchor_idx(counts, distances, 1.0, areas=np.array([0.06, 0.2, 0.01])) == 0


def test_unknown_anchor_selection_mode_rejected():
    import pytest

    from moca.data.dataset import PointCloudDataset

    with pytest.raises(ValueError, match="anchor_selection"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            anchor_selection={"mode": "biggest"},
        )


def test_unposed_anchor_needs_anchor_free_but_no_floor():
    import pytest

    from moca.data.dataset import PointCloudDataset

    with pytest.raises(ValueError, match="anchor_free"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            anchor_orientation="unposed",
            anchor_free=False,
        )
    # with anchor_free the orientation checks pass; only the missing file stops it
    with pytest.raises(Exception) as excinfo:
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            anchor_orientation="unposed",
            anchor_free=True,
            common_floor_enabled=False,
        )
    assert "anchor_orientation" not in str(excinfo.value) and "common_floor" not in str(excinfo.value)
