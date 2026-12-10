"""Most-stable resting pose as the GT target, with tied faces as accepted alternatives.

Covers the frame bookkeeping (dataset -> batch -> loss), the dataset path on a
closed box, the collate, and the min-over-candidates loss.
"""

import csv
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from moca.data.dataset import PointCloudDataset
from moca.data.datamodule import varlen_collate_fn
from moca.data.stable_poses import rotation_to_floor, stable_poses
from moca.modeling import MOCA


def _write_box_dataset(path: Path):
    """A 1 x 3 x 1 box (y long) split into two closed halves."""
    halves = [
        trimesh.creation.box(extents=(1.0, 1.5, 1.0), transform=trimesh.transformations.translation_matrix([0, -0.75, 0])),
        trimesh.creation.box(extents=(1.0, 1.5, 1.0), transform=trimesh.transformations.translation_matrix([0, 0.75, 0])),
    ]
    with h5py.File(path, "w") as h5:
        ds_group = h5.create_group("data_split").create_group("toy")
        ds_group.create_dataset("train", data=np.array([b"frag0"]))
        ds_group.create_dataset("val", data=np.array([b"frag0"]))
        frag = h5.create_group("frag0")
        for i, mesh in enumerate(halves):
            part = frag.create_group(f"part_{i:03d}")
            part.create_dataset("vertices", data=np.asarray(mesh.vertices, dtype=np.float32))
            part.create_dataset("faces", data=np.asarray(mesh.faces, dtype=np.int64))
            part.create_dataset("normals", data=np.asarray(mesh.vertex_normals, dtype=np.float32))


def _write_scale_csv(path: Path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "object_longest_dim_m"])
        writer.writerow(["frag0", "0.3"])


def _make_dataset(root: Path, split: str = "train", **overrides) -> PointCloudDataset:
    raw_path, csv_path = root / "toy.hdf5", root / "sizes.csv"
    if not raw_path.exists():
        _write_box_dataset(raw_path)
    if not csv_path.exists():
        _write_scale_csv(csv_path)
    kwargs = dict(
        split=split,
        data_path=str(raw_path),
        dataset_name="toy",
        min_parts=2,
        max_parts=8,
        anchor_free=True,
        scale_mode="real_world",
        real_world_scale_enabled=True,
        real_world_scale_csv_path=str(csv_path),
        real_world_scale_datasets=["toy"],
        use_online_hunyuan_tokens=True,
        hunyuan_latents_per_m2=4000.0,
        hunyuan_min_latents_per_part=16,
        hunyuan_max_latents_per_part=64,
        hunyuan_latent_quantum=4,
        surface_points=True,
        surface_points_mode="absolute",
        surface_uniform_density_per_m2=100_000.0,
        surface_sharp_density_per_m2=10_000.0,
        surface_min_points_per_part=256,
        surface_max_points_per_object=8192,
        common_floor_enabled=True,
        anchor_orientation="unposed",
        anchor_selection={"mode": "largest_area"},
        stable_poses={
            "enabled": True,
            "mode": "most_stable",
            "center_of_mass": "area_weighted_uniform",
            "alternative_tol_deg": 3.0,
            "max_poses": 8,
            "max_hull_points": 20000,
        },
    )
    kwargs.update(overrides)
    return PointCloudDataset(**kwargs)


def _unified_config() -> dict:
    return {
        "target_source": "token_radius",
        "radius_factor": 2.0,
        "unified_preparation": {
            "training_mode": "all_parts",
            "timestep_sampling": "uniform",
            "clamp_anchor": False,
            "contact_surface_removal": False,
        },
    }


def _rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle of the rotation taking cloud a onto cloud b (rows correspond)."""
    a0, b0 = a - a.mean(axis=0), b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


class _LossHost:
    """The two attributes _yaw_forgiving_targets reads off the Lightning module."""
    POSE_ALIGN_MIN_T = MOCA.POSE_ALIGN_MIN_T
    unified_training = {"pose_invariance": "yaw", "pose_invariance_position": False}
    alternative_pose_targets = staticmethod(MOCA.alternative_pose_targets)


class TestFrameBookkeeping(unittest.TestCase):
    def test_alternative_rebuilt_from_final_frame_matches_direct_placement(self):
        # Mirror _transform: X centred, pose R_0 about the origin, floor shift, train yaw Y.
        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 3))
        x -= x.mean(axis=0)
        r0 = rotation_to_floor(rng.normal(size=3))
        rk = rotation_to_floor(rng.normal(size=3))
        yaw = Rotation.from_rotvec([0.0, 1.3, 0.0]).as_matrix()

        def place(r):
            posed = x @ r.T
            floor_y = posed[:, 1].min()
            return (posed + np.array([0.0, -floor_y, 0.0])) @ yaw.T, floor_y

        tokens, floor_y = place(r0)
        expected, _ = place(rk)
        q = yaw @ rk @ r0.T @ yaw.T
        pivot = np.array([0.0, -floor_y, 0.0])

        object_ids = torch.zeros(400, dtype=torch.long)
        rebuilt = MOCA.alternative_pose_targets(
            torch.from_numpy(tokens).float(), object_ids,
            alt_ids=torch.tensor([0]), alt_rotations=torch.from_numpy(q[None, None]).float(),
            alt_counts=torch.tensor([1]), alt_pivots=torch.from_numpy(pivot[None]).float(),
        )
        self.assertEqual(len(rebuilt), 1)
        x_k, has = rebuilt[0]
        self.assertTrue(bool(has.all()))
        np.testing.assert_allclose(x_k.numpy(), expected, atol=1e-4)

    def test_objects_without_alternatives_are_flagged(self):
        x = torch.randn(10, 3)
        ids = torch.tensor([3] * 5 + [7] * 5)
        rebuilt = MOCA.alternative_pose_targets(
            x, ids, alt_ids=torch.tensor([3, 7]), alt_rotations=torch.eye(3).repeat(2, 2, 1, 1),
            alt_counts=torch.tensor([2, 0]), alt_pivots=torch.zeros(2, 3),
        )
        self.assertEqual(len(rebuilt), 2)
        for _, has in rebuilt:
            self.assertEqual(has.tolist(), [True] * 5 + [False] * 5)
        self.assertEqual(MOCA.alternative_pose_targets(
            x, ids, None, None, None, None), [])


class TestDatasetPath(unittest.TestCase):
    def test_box_rests_on_a_long_side_with_three_tied_alternatives(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for split in ("val", "train"):
                ds = _make_dataset(Path(tmpdir), split=split)
                sample = ds[0]
                for key in ("pose_alternatives", "pose_alternative_count", "pose_pivot"):
                    self.assertIn(key, sample)
                self.assertEqual(sample["pose_alternatives"].shape, (8, 3, 3))
                # 1 x 3 x 1 box: the four long sides tie at 45 deg, the ends sit at 18 deg.
                self.assertEqual(int(sample["pose_alternative_count"]), 3)
                gt = sample["pointclouds_gt"]
                self.assertAlmostEqual(float(gt[:, 1].min()), 0.0, places=5)
                extent = gt.max(axis=0) - gt.min(axis=0)
                self.assertLess(extent[1], 0.6 * max(extent[0], extent[2]))   # lying, not standing
                # the stored rotations are proper and each puts ANOTHER long side down:
                # the direction that becomes "down" is a side (perpendicular to y) or the
                # current top, never the current bottom
                downs = []
                for k in range(3):
                    q = sample["pose_alternatives"][k]
                    np.testing.assert_allclose(q @ q.T, np.eye(3), atol=1e-5)
                    self.assertAlmostEqual(float(np.linalg.det(q)), 1.0, places=5)
                    new_down = q.T @ np.array([0.0, -1.0, 0.0])
                    self.assertGreater(float(new_down[1]), -0.1, new_down)
                    downs.append(new_down)
                # three distinct faces
                for i in range(3):
                    for j in range(i + 1, 3):
                        self.assertLess(float(downs[i] @ downs[j]), 0.5)

    def test_rebuilt_alternatives_are_resting_poses_of_the_same_object(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir), split="train")
            batch = varlen_collate_fn([ds[0], ds[0]], structural_targets_config=_unified_config())
            for key in ("unified_object_alt_ids", "unified_object_alt_rotations",
                        "unified_object_alt_counts", "unified_object_alt_pivots"):
                self.assertIn(key, batch)
            self.assertEqual(batch["pose_alternatives"].shape[:2], (2, 1))
            max_parts = int(batch["points_per_part"].shape[1])
            self.assertEqual(batch["unified_object_alt_ids"].tolist(), [1, max_parts + 2])
            ids = batch["unified_object_ids_all"]
            self.assertEqual(sorted(torch.unique(ids).tolist()), [1, max_parts + 2])
            x_0 = batch["unified_query_x0"].float()
            rebuilt = MOCA.alternative_pose_targets(
                x_0, ids, batch["unified_object_alt_ids"], batch["unified_object_alt_rotations"],
                batch["unified_object_alt_counts"], batch["unified_object_alt_pivots"],
            )
            self.assertEqual(len(rebuilt), 3)
            for x_k, has in rebuilt:
                self.assertTrue(bool(has.all()))
                for obj in torch.unique(ids).tolist():
                    sel = (ids == obj).numpy()
                    a, b = x_0.numpy()[sel], x_k.numpy()[sel]
                    # rigid: pairwise distances preserved; and not the same placement
                    da = np.linalg.norm(a[:50, None] - a[None, :50], axis=-1)
                    db = np.linalg.norm(b[:50, None] - b[None, :50], axis=-1)
                    np.testing.assert_allclose(da, db, atol=1e-4)
                    self.assertGreater(_rotation_angle_deg(a, b), 30.0)
                    # re-floored and resting on a face: the most stable face of the rebuilt
                    # cloud points down, within the tie tolerance of the chosen one
                    self.assertAlmostEqual(float(b[:, 1].min()), 0.0, places=5)
                    downs, tips = stable_poses(b, max_hull_points=20000, rng=np.random.default_rng(0))
                    bottom = np.argmax(downs @ np.array([0.0, -1.0, 0.0]))
                    self.assertLess(float(downs[bottom, 1]), -0.99)             # a hull face points down
                    # tokens are a sparse sample (tens of points), so their tip angles are
                    # noisier than the dense stream's 3-degree tie; only check it is a top face
                    self.assertGreaterEqual(float(tips[bottom]), float(tips[0]) - 10.0)

    def test_sampled_mode_emits_nothing_new(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir), split="val", stable_poses={"enabled": True, "mode": "sampled"})
            sample = ds[0]
            for key in ("pose_alternatives", "pose_alternative_count", "pose_pivot"):
                self.assertNotIn(key, sample)
            batch = varlen_collate_fn([sample], structural_targets_config=_unified_config())
            self.assertNotIn("unified_object_alt_ids", batch)
            self.assertNotIn("pose_alternatives", batch)

    def test_invalid_mode_and_centroid_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for bad in ({"enabled": True, "mode": "best"}, {"enabled": True, "center_of_mass": "volume"},
                        {"enabled": True, "alternative_tol_deg": -1.0}):
                with self.assertRaises(ValueError):
                    _make_dataset(Path(tmpdir), split="val", stable_poses=bad)


class TestForgivingLoss(unittest.TestCase):
    def _standing_box(self, rng, n=300):
        pts = rng.uniform([-0.5, 0.0, -0.5], [0.5, 3.0, 0.5], size=(n, 3))
        return pts

    def test_prediction_in_a_tied_pose_costs_nothing(self):
        rng = np.random.default_rng(1)
        x_a = self._standing_box(rng)                  # object A, with one alternative (flip)
        x_b = self._standing_box(rng) + np.array([4.0, 0.0, 0.0])   # object B, no alternatives
        x_0 = np.concatenate([x_a, x_b])
        ids = torch.tensor([1] * len(x_a) + [2] * len(x_b))
        # A's alternative: upside down about its pivot, Q = 180 deg about x.
        q = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix()
        pivot = np.array([0.0, 1.5, 0.0])
        flipped = (x_a - pivot) @ q.T + pivot
        flipped[:, 1] -= flipped[:, 1].min()
        yaw = Rotation.from_rotvec([0.0, 0.7, 0.0]).as_matrix()
        target_a = (flipped - flipped.mean(axis=0) * [1, 0, 1]) @ yaw.T + flipped.mean(axis=0) * [1, 0, 1]
        target = np.concatenate([target_a, x_b])      # the model's clean estimate: A flipped + yawed, B as is

        # x_t is built from the GT x_0 as in training; v_pred is whatever makes the
        # model's implied clean estimate x_t - t v_pred equal the candidate pose.
        t = 0.5
        x1 = rng.normal(size=x_0.shape)
        x_t = (1 - t) * x_0 + t * x1
        v_pred = (x_t - target) / t
        v_t = x1 - x_0
        output = {
            "v_pred": torch.from_numpy(v_pred).float(), "v_t": torch.from_numpy(v_t).float(),
            "t_all": torch.full((len(x_0),), t), "x_0": torch.from_numpy(x_0).float(),
            "x_t": torch.from_numpy(x_t).float(), "object_ids": ids,
            "alt_ids": torch.tensor([1, 2]), "alt_rotations": torch.from_numpy(np.stack([q, np.eye(3)])[:, None]).float(),
            "alt_counts": torch.tensor([1, 0]), "alt_pivots": torch.from_numpy(np.stack([pivot, np.zeros(3)])).float(),
        }
        aligned, yaw_fit, stats = MOCA._yaw_forgiving_targets(_LossHost(), output)
        loss = torch.nn.functional.mse_loss(output["v_pred"], aligned["v_t"])
        self.assertLess(float(loss), 1e-6)
        self.assertAlmostEqual(float(stats["pose_alt_chosen_frac"]), 1.0)
        self.assertAlmostEqual(float(stats["pose_alt_mean_count"]), 0.5)
        self.assertEqual(yaw_fit.shape[0], 2)
        # Without the alternatives the same prediction is far from the target.
        plain = {k: v for k, v in output.items() if not k.startswith("alt_")}
        aligned_plain, _, stats_plain = MOCA._yaw_forgiving_targets(_LossHost(), plain)
        self.assertGreater(float(torch.nn.functional.mse_loss(output["v_pred"], aligned_plain["v_t"])), 1.0)
        self.assertEqual(stats_plain, {})

    def test_identity_stays_preferred_when_closer(self):
        rng = np.random.default_rng(2)
        x_0 = self._standing_box(rng)
        ids = torch.ones(len(x_0), dtype=torch.long)
        t = 0.5
        x1 = rng.normal(size=x_0.shape)
        x_t = (1 - t) * x_0 + t * x1
        v_pred = (x_t - x_0) / t
        q = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix()
        output = {
            "v_pred": torch.from_numpy(v_pred).float(), "v_t": torch.from_numpy(x1 - x_0).float(),
            "t_all": torch.full((len(x_0),), t), "x_0": torch.from_numpy(x_0).float(),
            "x_t": torch.from_numpy(x_t).float(), "object_ids": ids,
            "alt_ids": torch.tensor([1]), "alt_rotations": torch.from_numpy(q[None, None]).float(),
            "alt_counts": torch.tensor([1]), "alt_pivots": torch.tensor([[0.0, 1.5, 0.0]]),
        }
        aligned, _, stats = MOCA._yaw_forgiving_targets(_LossHost(), output)
        self.assertLess(float(torch.nn.functional.mse_loss(output["v_pred"], aligned["v_t"])), 1e-6)
        self.assertAlmostEqual(float(stats["pose_alt_chosen_frac"]), 0.0)


if __name__ == "__main__":
    unittest.main()


def test_dataset_rejects_bad_contact_settings(tmp_path):
    import pytest
    for bad in (
        {"enabled": True, "mode": "most_stable", "coplanar_tol": 0.0},
        {"enabled": True, "mode": "most_stable", "coplanar_tol": -1e-3},
        {"enabled": True, "mode": "most_stable", "alternative_min_tip_deg": 0.0},
        {"enabled": True, "mode": "most_stable", "alternative_min_tip_deg": float("nan")},
    ):
        with pytest.raises(ValueError):
            _make_dataset(tmp_path, split="val", stable_poses=bad)
    ds = _make_dataset(tmp_path, split="val", stable_poses={"enabled": True, "mode": "most_stable",
                                                              "coplanar_tol": 5e-3, "alternative_min_tip_deg": 30.0, "max_poses": 12})
    assert ds.stable_pose_coplanar_tol == 5e-3 and ds.stable_pose_alternative_min_tip_deg == 30.0
    ds = _make_dataset(tmp_path, split="val", stable_poses={"enabled": True, "mode": "most_stable"})
    assert ds.stable_pose_coplanar_tol == 1e-3 and ds.stable_pose_alternative_min_tip_deg is None
