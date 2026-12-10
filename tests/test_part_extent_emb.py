"""Per-part metric extent embedding: data threading and embedding channel.

The extent is sqrt of the cached surface area (meters). It must survive
scene composition unscaled (honest real-world size, independent of the scene
coordinate renorm), reach the unified all_parts batch as a per-point array,
and widen the encoding manager only when part_extent_emb_on is set.
"""

import unittest

import numpy as np
import torch

from moca.data.datamodule import (
    _compose_scene_sample,
    _prepare_unified_tensors_numpy,
)
from moca.flow_model.embedding_varlen import PointCloudEncodingManagerVarLen
from moca.flow_model.point_cloud_dit_unified_varlen import PointCloudDiTUnifiedVarLen


def _all_parts_batch(with_areas: bool = True):
    """One sample, three 8-point parts, max_parts=4."""
    n_per_part = 8
    max_parts = 4
    rng = np.random.default_rng(0)
    total = 3 * n_per_part
    pointclouds_gt = rng.normal(size=(total, 3)).astype(np.float32)
    points_per_part = np.zeros((1, max_parts), dtype=np.int64)
    points_per_part[0, :3] = n_per_part
    adjacency = np.zeros((1, max_parts + 1, max_parts + 1), dtype=np.float32)
    adjacency[0, :3, :3] = 1.0
    adjacency[0, :3, max_parts] = 1.0
    adjacency[0, max_parts, :3] = 1.0
    batch = {
        "pointclouds_gt": pointclouds_gt,
        "pointclouds": pointclouds_gt + 10.0,
        "points_per_part": points_per_part,
        "cu_seqlens": np.array([0, total], dtype=np.int64),
    }
    if with_areas:
        areas = np.zeros((1, max_parts), dtype=np.float32)
        areas[0, :3] = [1.0, 4.0, 0.25]
        batch["surface_area_per_part"] = areas
    targets = {
        "adjacency_target": adjacency,
        "structural_target_threshold": np.array([0.02], dtype=np.float32),
    }
    return batch, targets, n_per_part


class TestUnifiedPrepPartExtents(unittest.TestCase):
    def test_all_parts_emits_sqrt_area_per_point(self):
        batch, targets, n_per_part = _all_parts_batch()
        np.random.seed(0)
        result = _prepare_unified_tensors_numpy(batch, targets)
        extents = result["unified_part_extents_all"]
        self.assertIsNotNone(extents)
        self.assertEqual(extents.shape[0], result["unified_x_all"].shape[0])
        expected = np.repeat(np.array([1.0, 2.0, 0.5], dtype=np.float32), n_per_part)
        np.testing.assert_allclose(extents, expected, atol=1e-6)

    def test_all_parts_without_areas_emits_none(self):
        batch, targets, _ = _all_parts_batch(with_areas=False)
        np.random.seed(0)
        result = _prepare_unified_tensors_numpy(batch, targets)
        self.assertIsNone(result["unified_part_extents_all"])

class TestComposeSceneAreas(unittest.TestCase):
    @staticmethod
    def _object_sample(index: int, area: float, offset: float):
        max_parts = 4
        n_points = 5
        rng = np.random.default_rng(index)
        points = (rng.normal(size=(n_points, 3)) * 0.1 + offset).astype(np.float32)
        points_per_part = np.zeros(max_parts, dtype=np.int64)
        points_per_part[0] = n_points
        rotations = np.zeros((max_parts, 3, 3), dtype=np.float32)
        rotations[0] = np.eye(3, dtype=np.float32)
        areas = np.zeros(max_parts, dtype=np.float32)
        areas[0] = area
        return {
            "index": np.array(index, dtype=np.int64),
            "name": f"obj_{index}",
            "points_per_part": points_per_part,
            "pointclouds": points.copy(),
            "pointclouds_gt": points.copy(),
            "rotations": rotations,
            "translations": np.zeros((max_parts, 3), dtype=np.float32),
            "anchor_parts": np.array([True, False, False, False]),
            "scales": np.array(1.0, dtype=np.float32),
            "coord_unscale": np.array(1.0, dtype=np.float32),
            "overlap_threshold": np.array(0.01, dtype=np.float32),
            "surface_area_per_part": areas,
        }

    def test_areas_survive_composition_unscaled(self):
        samples = [self._object_sample(0, 1.5, 0.0), self._object_sample(1, 0.3, 1.0)]
        result = _compose_scene_sample(
            samples,
            layout_config=None,
            rng=np.random.default_rng(0),
            scale_mode="robust_part_bbox",
        )
        expected = np.array([1.5, 0.3, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(result["surface_area_per_part"], expected, atol=0.0)


class TestExtentEmbeddingChannel(unittest.TestCase):
    @staticmethod
    def _manager(part_extent_emb_on: bool):
        return PointCloudEncodingManagerVarLen(
            in_dim=0,
            embed_dim=32,
            multires=10,
            scale_emb_on=True,
            local_feat_concat_on=False,
            local_feat_dim=0,
            part_extent_emb_on=part_extent_emb_on,
        )

    def test_flag_widens_projection_by_extent_channel(self):
        off = self._manager(False)
        on = self._manager(True)
        self.assertEqual(
            on.emb_proj.in_features - off.emb_proj.in_features,
            on.extent_embedding.out_dim,
        )

    def test_forward_uses_extents_and_requires_them(self):
        manager = self._manager(True)
        tp = 6
        x = torch.randn(tp, 3)
        cond = torch.randn(tp, 3)
        normals = torch.randn(tp, 3)
        scales = torch.ones(tp)
        extents = torch.full((tp,), 0.5)
        out = manager(x, cond, normals, None, None, scales, part_extents=extents)
        self.assertEqual(out.shape, (tp, 32))
        # Extents must change the embedding.
        out_other = manager(x, cond, normals, None, None, scales, part_extents=extents * 4)
        self.assertFalse(torch.allclose(out, out_other))
        with self.assertRaisesRegex(ValueError, "part_extents"):
            manager(x, cond, normals, None, None, scales)

    def test_dit_threads_flag_to_manager(self):
        model = PointCloudDiTUnifiedVarLen(
            in_dim=0,
            out_dim=3,
            embed_dim=64,
            num_layers=1,
            num_heads=2,
            structural_layer=1,
            local_feat_dim=8,
            part_extent_emb_on=True,
        )
        self.assertTrue(model.encoding_manager.part_extent_emb_on)


if __name__ == "__main__":
    unittest.main()
