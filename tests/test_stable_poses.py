"""Tests for online stable-pose placement (moca.data.stable_poses)."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moca.data.stable_poses import (
    DOWN_AXIS,
    rotation_to_floor,
    sample_pose_rotation,
    stable_poses,
)


def _box(x: float, y: float, z: float) -> np.ndarray:
    return np.array(np.meshgrid([0.0, x], [0.0, y], [0.0, z])).T.reshape(-1, 3)


def test_cube_has_six_faces_at_forty_five_degrees():
    down, tips = stable_poses(_box(1.0, 1.0, 1.0), min_tip_angle_deg=0.0)
    assert len(down) == 6
    assert np.allclose(tips, 45.0, atol=1e-6)


def test_tall_box_margins_match_geometry():
    # 0.1 x 1 x 0.1 column: on the small face it tips at atan(0.05 / 0.5) = 5.7 deg,
    # on a side face at atan(0.5 / 0.05) -> clamped by the square cross-section to 45.
    _, tips = stable_poses(_box(0.1, 1.0, 0.1), min_tip_angle_deg=0.0)
    tips = sorted(round(float(t), 1) for t in tips)
    assert tips == [5.7, 5.7, 45.0, 45.0, 45.0, 45.0]


def test_margin_filter_drops_marginal_faces():
    _, tips = stable_poses(_box(0.1, 1.0, 0.1), min_tip_angle_deg=10.0)
    assert len(tips) == 4
    assert float(np.min(tips)) >= 10.0


def test_offset_center_of_mass_rejects_faces():
    # CoM pushed outside the cube along +x: only the face it would topple onto
    # (normal -x) still holds it.
    down, _ = stable_poses(
        _box(1.0, 1.0, 1.0), center_of_mass=np.array([1.4, 0.5, 0.5]), min_tip_angle_deg=0.0
    )
    assert len(down) == 1
    assert np.allclose(down[0], [-1.0, 0.0, 0.0], atol=1e-9)


def test_rotation_puts_the_contact_face_on_the_floor():
    points = _box(0.1, 1.0, 0.1)
    down, tips = stable_poses(points, min_tip_angle_deg=0.0)
    for vector, tip in zip(down, tips):
        matrix = rotation_to_floor(vector)
        assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
        assert np.isclose(float(np.linalg.det(matrix)), 1.0, atol=1e-9)
        assert np.allclose(matrix @ vector, DOWN_AXIS, atol=1e-9)
        rotated = points @ matrix.T
        # the contact face is the lowest thing in the rotated object
        on_floor = rotated[:, 1] <= rotated[:, 1].min() + 1e-9
        assert on_floor.sum() >= 3, tip


def test_degenerate_clouds_return_nothing():
    assert len(stable_poses(np.zeros((3, 3)))[0]) == 0
    flat = np.random.default_rng(0).normal(size=(64, 3))
    flat[:, 1] = 0.0
    assert len(stable_poses(flat)[0]) == 0


def test_canonical_probability_controls_sampling():
    points = _box(0.4, 1.0, 0.4)
    assert sample_pose_rotation(points, canonical_prob=1.0) is None
    draws = [
        sample_pose_rotation(points, canonical_prob=0.5, rng=np.random.default_rng(seed))
        for seed in range(40)
    ]
    kept = [d for d in draws if d is None]
    sampled = [d for d in draws if d is not None]
    assert kept and sampled
    # with canonical_prob > 0 the sampled alternatives never duplicate canonical
    assert all(not np.allclose(d, np.eye(3), atol=1e-6) for d in sampled)


def test_zero_canonical_prob_keeps_canonical_face_reachable():
    points = _box(0.4, 1.0, 0.4)
    draws = [
        sample_pose_rotation(points, canonical_prob=0.0, rng=np.random.default_rng(seed))
        for seed in range(60)
    ]
    # canonical is never kept outright...
    assert all(d is not None for d in draws)
    # ...but its face is back in the pool, so some draw lands the box on its bottom
    assert any(np.allclose(d, np.eye(3), atol=1e-6) for d in draws)


def test_sampling_is_seeded_and_prefers_stable_poses():
    points = _box(0.4, 1.0, 0.4)
    a = sample_pose_rotation(points, canonical_prob=0.0, rng=np.random.default_rng(3))
    b = sample_pose_rotation(points, canonical_prob=0.0, rng=np.random.default_rng(3))
    assert np.allclose(a, b)
    # A near-zero temperature concentrates the weight on the most stable pose.
    # Opposite faces of a box tie, so match on the margin rather than on one rotation.
    down, tips = stable_poses(points, min_tip_angle_deg=5.0)
    picked = sample_pose_rotation(
        points, canonical_prob=0.0, temperature=0.02, rng=np.random.default_rng(11)
    )
    matched = [t for v, t in zip(down, tips) if np.allclose(picked, rotation_to_floor(v), atol=1e-9)]
    assert matched, "sampled rotation does not correspond to any candidate pose"
    assert np.isclose(matched[0], tips.max())


def test_dataset_requires_common_floor():
    from moca.data.dataset import PointCloudDataset

    with pytest.raises(ValueError, match="common_floor"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            common_floor_enabled=False,
            stable_poses={"enabled": True},
        )
    with pytest.raises(ValueError, match="canonical_prob"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            common_floor_enabled=True,
            stable_poses={"enabled": True, "canonical_prob": 1.5},
        )


def test_per_dataset_canonical_prob_resolves_by_dataset_name():
    from moca.data.dataset import PointCloudDataset

    per_dataset = {"enabled": True, "canonical_prob": {"omniobject3d": 1.5}}
    # the map entry for this dataset is what gets validated
    with pytest.raises(ValueError, match="canonical_prob"):
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="omniobject3d",
            common_floor_enabled=True,
            stable_poses=per_dataset,
        )
    # a map entry for a different dataset is ignored: this dataset falls back to
    # the default, passes validation, and only fails later on the missing file
    with pytest.raises(Exception) as err:
        PointCloudDataset(
            split="train",
            data_path="/nonexistent.hdf5",
            dataset_name="everyday",
            common_floor_enabled=True,
            stable_poses=per_dataset,
        )
    assert "canonical_prob" not in str(err.value)


# --------------------------------------------------------------------------- most-stable target

from moca.data.stable_poses import area_weighted_centroid, most_stable_pose  # noqa: E402


def test_area_weighted_centroid_weights_parts_by_area_and_ignores_sharp_points():
    # Part 0: 4 uniform points around x=0, area 1. Part 1: 4 uniform points around
    # x=10, area 3, plus 100 sharp points piled at x=100 that must not count.
    part0 = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]], dtype=np.float64)
    part1 = np.array([[9, 0, 0], [11, 0, 0], [10, -1, 0], [10, 1, 0]], dtype=np.float64)
    sharp = np.full((100, 3), 100.0)
    points = np.concatenate([part0, part1, sharp])
    flags = np.concatenate([np.zeros(8), np.ones(100)])
    com = area_weighted_centroid(points, flags, counts_per_part=[4, 104], areas_per_part=[1.0, 3.0])
    np.testing.assert_allclose(com, [(1.0 * 0.0 + 3.0 * 10.0) / 4.0, 0.0, 0.0], atol=1e-12)
    # No flags: every point is uniform; part 1's pile then counts (same area weight).
    com_all = area_weighted_centroid(points, None, counts_per_part=[4, 104], areas_per_part=[1.0, 3.0])
    assert com_all[0] > 10.0
    # A part without uniform samples falls back to all its samples.
    com_fb = area_weighted_centroid(points, np.concatenate([np.zeros(4), np.ones(104)]),
                                    counts_per_part=[4, 104], areas_per_part=[1.0, 3.0])
    assert abs(com_fb[0] - (0.0 + 3.0 * np.mean(points[4:, 0])) / 4.0) < 1e-9
    # Nothing carries area: plain centroid.
    np.testing.assert_allclose(
        area_weighted_centroid(points, flags, counts_per_part=[4, 104], areas_per_part=[0.0, 0.0]),
        points.mean(axis=0),
    )


def test_most_stable_pose_returns_max_tip_face_and_tied_alternatives():
    cube = _box(1.0, 1.0, 1.0)
    poses = most_stable_pose(cube, alternative_tol_deg=3.0, max_poses=8)
    assert poses is not None
    down, tips = poses
    assert down.shape[0] == 6 and np.allclose(tips, 45.0, atol=1e-6)   # all six faces tie

    tall = _box(1.0, 3.0, 1.0)   # four long sides at 45 deg, the two ends at 18.4 deg
    down, tips = most_stable_pose(tall, alternative_tol_deg=3.0, max_poses=8)
    assert down.shape[0] == 4 and np.allclose(tips, 45.0, atol=1e-6)
    assert np.allclose(np.abs(down[:, 1]), 0.0, atol=1e-9)             # sides, not ends
    # A wide tolerance admits the ends too; max_poses caps the set.
    down, tips = most_stable_pose(tall, alternative_tol_deg=30.0, max_poses=8)
    assert down.shape[0] == 6 and tips[0] >= tips[-1]
    down, tips = most_stable_pose(tall, alternative_tol_deg=30.0, max_poses=2)
    assert down.shape[0] == 2
    # Zero tolerance: only the best face unless others tie exactly.
    down, _ = most_stable_pose(tall, alternative_tol_deg=0.0)
    assert down.shape[0] >= 1

    assert most_stable_pose(np.zeros((3, 3))) is None


# --------------------------------------------------------------------------- energy basins

from moca.data.stable_poses import stable_poses_energy  # noqa: E402


def _prism(n, r=0.15, length=1.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(th), np.zeros(n), r * np.sin(th)], axis=1)
    return np.concatenate([ring + [0, -length / 2, 0], ring + [0, length / 2, 0], [[0, -length / 2, 0]], [[0, length / 2, 0]]])


def test_barrier_ranking_equals_tip_ranking_on_boxes():
    for pts in (_box(1.0, 1.0, 1.0), _box(1.0, 3.0, 1.0)):
        d_tip, t_tip = stable_poses(pts)
        d_bar, t_bar = stable_poses_energy(pts)
        assert d_bar.shape == d_tip.shape
        np.testing.assert_allclose(np.sort(t_bar), np.sort(t_tip), atol=1e-6)


def test_barrier_ranking_drops_rolling_round_bodies_but_keeps_coarse_facets():
    # 16+ facets per revolution read as a round body: only the two end discs rest.
    for n in (16, 24):
        downs, tips = stable_poses_energy(_prism(n))
        assert downs.shape[0] == 2 and np.allclose(np.abs(downs[:, 1]), 1.0, atol=1e-6)
        assert np.allclose(tips, np.degrees(np.arctan2(0.15, 0.5)), atol=0.5)
    # an octagonal body genuinely rests on its facets (22.5 deg each)
    downs, tips = stable_poses_energy(_prism(8))
    assert downs.shape[0] == 10 and np.isclose(tips[0], 22.5, atol=1e-6)
    # a sphere has no resting pose at all
    u = np.random.default_rng(0).normal(size=(400, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    assert stable_poses_energy(u)[0].shape[0] == 0
    assert stable_poses(u)[0].shape[0] > 0   # the tip ranking keeps spurious facets


def test_barrier_ranking_keeps_a_flat_face_next_to_lower_faces():
    # tall prism whose domed base is no rest: only the flat top disc remains, at
    # the same equivalent angle the tip ranking gives that face
    n = 24
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda r, y: np.stack([r * np.cos(th), np.full(n, y), r * np.sin(th)], axis=1)
    dome = np.concatenate([ring(0.15, 0.5), ring(0.15, -0.5), ring(0.10, -0.508), ring(0.05, -0.513), [[0, -0.515, 0]], [[0, 0.5, 0]]])
    d_tip, t_tip = stable_poses(dome)
    d_bar, t_bar = stable_poses_energy(dome)
    assert d_bar.shape[0] == 1 and d_bar[0, 1] > 0.99
    assert np.isclose(t_bar[0], t_tip[0], atol=1e-3)


def test_most_stable_pose_ranking_switch():
    pts = _prism(24)
    down_tip, _ = most_stable_pose(pts, ranking="tip", alternative_tol_deg=3.0)
    down_bar, _ = most_stable_pose(pts, ranking="barrier", alternative_tol_deg=3.0)
    assert down_tip.shape[0] >= 2 and down_bar.shape[0] == 2
    with pytest.raises(ValueError, match="ranking"):
        most_stable_pose(pts, ranking="energy")


def test_tip_ranking_with_rolling_rejection():
    # same tip angles as before, minus the facets of round bodies
    for n in (16, 24):
        downs, tips = stable_poses(_prism(n), drop_rolling=True)
        assert downs.shape[0] == 2 and np.allclose(np.abs(downs[:, 1]), 1.0, atol=1e-6)
    downs, tips = stable_poses(_prism(8), drop_rolling=True)
    assert downs.shape[0] == 10
    cube = _box(1.0, 1.0, 1.0)
    np.testing.assert_allclose(stable_poses(cube, drop_rolling=True)[1], stable_poses(cube)[1])
    u = np.random.default_rng(0).normal(size=(400, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    assert stable_poses(u, drop_rolling=True)[0].shape[0] == 0
    down, _ = most_stable_pose(_prism(24), ranking="tip_norolling", alternative_tol_deg=3.0)
    assert down.shape[0] == 2


def test_most_stable_pose_absolute_threshold_admits_solid_faces():
    tall = _box(1.0, 3.0, 1.0)   # four long sides at 45 deg, the two ends at 18.4 deg
    # The tie rule alone keeps the four sides; the ends are 27 deg behind.
    down, tips = most_stable_pose(tall, alternative_tol_deg=5.0, max_poses=12)
    assert down.shape[0] == 4
    # An absolute threshold below the ends' margin admits them regardless of the gap...
    down, tips = most_stable_pose(tall, alternative_tol_deg=5.0, alternative_min_tip_deg=15.0, max_poses=12)
    assert down.shape[0] == 6 and tips[0] >= tips[-1] and tips.min() > 15.0
    # ... a threshold above it does not, and the best face is always kept.
    down, tips = most_stable_pose(tall, alternative_tol_deg=5.0, alternative_min_tip_deg=30.0, max_poses=12)
    assert down.shape[0] == 4
    down, tips = most_stable_pose(tall, alternative_tol_deg=0.0, alternative_min_tip_deg=80.0, max_poses=12)
    assert down.shape[0] >= 1 and np.isclose(tips[0], 45.0, atol=1e-6)
    # max_poses still caps the union.
    down, _ = most_stable_pose(tall, alternative_tol_deg=5.0, alternative_min_tip_deg=15.0, max_poses=3)
    assert down.shape[0] == 3


def test_contact_tolerance_widens_the_support_of_an_uneven_face():
    rng = np.random.default_rng(0)
    # A 1 x 0.3 x 1 slab whose bottom face is bowed: one half sits 0.004 (0.3% of the
    # diagonal) above the other. Strict contact rests it on the low half only.
    xs, zs = np.meshgrid(np.linspace(0, 1, 25), np.linspace(0, 1, 25))
    bottom = np.stack([xs.ravel(), np.where(xs.ravel() > 0.5, 0.004, 0.0), zs.ravel()], 1)
    top = bottom + [0.0, 0.3, 0.0]
    sides = rng.random((400, 3)) * [1.0, 0.3, 1.0]
    pts = np.concatenate([bottom, top, sides])
    com = np.array([0.5, 0.15, 0.5])
    down = np.array([0.0, -1.0, 0.0])
    strict = stable_poses(pts, center_of_mass=com, coplanar_tol=1e-3, min_tip_angle_deg=0.0)
    loose = stable_poses(pts, center_of_mass=com, coplanar_tol=5e-3, min_tip_angle_deg=0.0)
    tip = lambda res: float(res[1][np.argmax(res[0] @ down)])
    assert tip(strict) < tip(loose)                 # the loose contact counts the whole face
    assert np.isclose(tip(loose), np.degrees(np.arctan2(0.5, 0.15)), atol=2.0)
    # The same value reaches most_stable_pose through its own argument.
    best_strict = most_stable_pose(pts, center_of_mass=com, coplanar_tol=1e-3)
    best_loose = most_stable_pose(pts, center_of_mass=com, coplanar_tol=5e-3)
    assert best_loose is not None and best_strict is not None
    assert best_loose[1][0] > best_strict[1][0] or np.isclose(best_loose[1][0], best_strict[1][0])


def _cylinder(radius: float, height: float, n_round: int = 72, n_axial: int = 12) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n_round, endpoint=False); ys = np.linspace(0, height, n_axial)
    side = np.array([[radius * np.cos(t), y, radius * np.sin(t)] for y in ys for t in th])
    rr = np.linspace(0, radius, 6)[1:]
    caps = np.array([[r * np.cos(t), y, r * np.sin(t)] for y in (0.0, height) for r in rr for t in th[::6]])
    return np.concatenate([side, caps, [[0, 0, 0], [0, height, 0]]])


def test_fast_rolling_filter_drops_cylinder_sides_and_keeps_flat_faces():
    cyl = _cylinder(0.5, 1.2)
    down, tips = stable_poses(cyl, min_tip_angle_deg=0.5, coplanar_tol=5e-3)
    assert (np.abs(down[:, 1]) < 0.3).sum() >= 10            # the side ring survives the plain ranking
    down_f, tips_f = stable_poses(cyl, min_tip_angle_deg=0.5, coplanar_tol=5e-3, drop_rolling="fast")
    assert down_f.shape[0] == 2 and np.allclose(np.abs(down_f[:, 1]), 1.0, atol=1e-6)   # only the two ends
    assert np.allclose(tips_f, np.degrees(np.arctan2(0.5, 0.6)), atol=1.0)
    # A cube has no round body: nothing is dropped.
    cube = _box(1.0, 1.0, 1.0)
    assert stable_poses(cube, drop_rolling="fast")[0].shape[0] == 6
    # Through most_stable_pose with the ranking name.
    poses = most_stable_pose(cyl, ranking="tip_norolling_fast", coplanar_tol=5e-3)
    assert poses is not None and poses[0].shape[0] == 2
