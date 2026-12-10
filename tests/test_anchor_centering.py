"""anchor_selection.center_on_anchor: the reference part is locked (identity pose).

Without it the object is centred on its centroid, so the anchor (largest-area part,
observed centred at the origin and unrotated) still has to move by the offset between
its own centroid and the object's. With it, that offset is removed from every stream,
so the anchor's stored pose is the identity and its input equals its target.
"""
import csv
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import trimesh

from moca.data.dataset import PointCloudDataset


def _write_dataset(path: Path):
    """Two closed boxes of different size, so the largest-area part is unambiguous
    and the object centroid is well away from the anchor's centroid."""
    parts = [
        trimesh.creation.box(extents=(1.0, 2.0, 1.0), transform=trimesh.transformations.translation_matrix([0, -1.0, 0])),
        trimesh.creation.box(extents=(1.0, 0.6, 1.0), transform=trimesh.transformations.translation_matrix([0, 0.3, 0])),
    ]
    with h5py.File(path, "w") as h5:
        ds_group = h5.create_group("data_split").create_group("toy")
        ds_group.create_dataset("train", data=np.array([b"frag0"]))
        ds_group.create_dataset("val", data=np.array([b"frag0"]))
        frag = h5.create_group("frag0")
        for i, mesh in enumerate(parts):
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
        _write_dataset(raw_path)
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
        common_floor_enabled=False,
        anchor_orientation="keep",
        anchor_selection={"mode": "largest_area", "center_on_anchor": True},
        stable_poses={"enabled": False},
    )
    kwargs.update(overrides)
    return PointCloudDataset(**kwargs)


def _parts(sample):
    counts = np.asarray(sample["points_per_part"])
    n = int((counts > 0).sum())
    offsets = np.concatenate([[0], np.cumsum(counts[:n])])
    anchor = int(np.flatnonzero(np.asarray(sample["anchor_parts"])[:n])[0])
    return n, offsets, anchor


class TestCenterOnAnchor(unittest.TestCase):
    def test_anchor_pose_is_identity_and_input_equals_target(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for split in ("train", "val"):
                ds = _make_dataset(Path(tmpdir), split=split)
                sample = ds[0]
                n, offsets, a = _parts(sample)
                self.assertEqual(n, 2)
                # the big box is the reference
                areas = np.asarray(sample["surface_area_per_part"])[:n]
                self.assertEqual(a, int(np.argmax(areas)))
                rot, trans = sample["rotations"][a], sample["translations"][a]
                np.testing.assert_allclose(rot, np.eye(3), atol=1e-6)
                np.testing.assert_allclose(trans, 0.0, atol=1e-5)
                x = sample["pointclouds"][offsets[a]:offsets[a + 1]]
                y = sample["pointclouds_gt"][offsets[a]:offsets[a + 1]]
                np.testing.assert_allclose(x, y, atol=1e-5)
                # the anchor's centroid is the origin of the target frame
                np.testing.assert_allclose(y.mean(axis=0), 0.0, atol=2e-3)
                # the other part still carries a real pose, and gt == x @ R.T + t holds
                for p in range(n):
                    xp = sample["pointclouds"][offsets[p]:offsets[p + 1]]
                    yp = sample["pointclouds_gt"][offsets[p]:offsets[p + 1]]
                    np.testing.assert_allclose(xp @ sample["rotations"][p].T + sample["translations"][p], yp, atol=1e-4)
                other = 1 - a
                self.assertGreater(float(np.linalg.norm(sample["translations"][other])), 0.05)
                # the dense surface stream moved with the tokens
                tsi = np.asarray(sample["token_surface_indices"])
                np.testing.assert_allclose(sample["surface_points"][tsi], sample["pointclouds"], atol=1e-5)

    def test_default_keeps_object_centroid_at_origin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir), split="val", anchor_selection={"mode": "largest_area"})
            sample = ds[0]
            n, offsets, a = _parts(sample)
            y = sample["pointclouds_gt"][: offsets[n]]
            ya = y[offsets[a]:offsets[a + 1]]
            np.testing.assert_allclose(sample["rotations"][a], np.eye(3), atol=1e-6)
            # object centroid at the origin, anchor displaced by its centroid offset
            np.testing.assert_allclose(y.mean(axis=0), 0.0, atol=2e-3)
            np.testing.assert_allclose(sample["translations"][a], ya.mean(axis=0), atol=1e-4)
            self.assertGreater(float(np.linalg.norm(sample["translations"][a])), 0.02)

    def test_rejected_with_floor_or_unposed_anchor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                _make_dataset(Path(tmpdir), common_floor_enabled=True)
            with self.assertRaises(ValueError):
                _make_dataset(Path(tmpdir), common_floor_enabled=True, anchor_orientation="unposed")


if __name__ == "__main__":
    unittest.main()
