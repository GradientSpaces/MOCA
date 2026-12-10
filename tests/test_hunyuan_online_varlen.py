"""Online Hunyuan token mode: dataset, collate index threading, and encoder.

Covers the no-cache varlen path where tokens are FPS anchors of the
surface stream (``use_online_hunyuan_tokens``) and the frozen ShapeVAE
encodes them in the model (``HunyuanShapeVAEVarLenFeatures``).
"""

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from moca.data.dataset import PointCloudDataset
from moca.data.datamodule import (
    varlen_collate_fn,
)
from moca.encoder.hunyuan_shapevae import HUNYUAN_SCALE
from moca.encoder.hunyuan_shapevae_varlen import (
    HunyuanShapeVAEVarLenFeatures,
    encode_cross,
    encode_injected,
    encode_post,
)


def _write_mesh_dataset(path: Path):
    """Three quad/triangle parts with distinct areas, shifted along x."""
    parts = [
        # (vertices, faces) — part 0: unit quad (raw area 1.0)
        (
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32),
            np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        ),
        # part 1: small triangle (raw area 0.125)
        (
            np.array([[3, 0, 0], [3.5, 0, 0], [3, 0.5, 0]], dtype=np.float32),
            np.array([[0, 1, 2]], dtype=np.int64),
        ),
        # part 2: 2x1 quad (raw area 2.0)
        (
            np.array([[5, 0, 0], [7, 0, 0], [5, 1, 0], [7, 1, 0]], dtype=np.float32),
            np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        ),
    ]
    with h5py.File(path, "w") as h5:
        ds_group = h5.create_group("data_split")
        dataset_group = ds_group.create_group("toy")
        dataset_group.create_dataset("train", data=np.array([b"frag0"]))
        dataset_group.create_dataset("val", data=np.array([b"frag0"]))
        frag = h5.create_group("frag0")
        for i, (vertices, faces) in enumerate(parts):
            part = frag.create_group(f"part_{i:03d}")
            part.create_dataset("vertices", data=vertices)
            part.create_dataset("faces", data=faces)
            part.create_dataset("normals", data=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(vertices), 1)))


def _write_scale_csv(path: Path, longest_dim_m: float = 0.5):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "object_longest_dim_m"])
        writer.writerow(["frag0", str(longest_dim_m)])


def _make_dataset(root: Path, **overrides) -> PointCloudDataset:
    raw_path = root / "toy.hdf5"
    csv_path = root / "sizes.csv"
    if not raw_path.exists():
        _write_mesh_dataset(raw_path)
    if not csv_path.exists():
        _write_scale_csv(csv_path)
    kwargs = dict(
        split="train",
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
        hunyuan_min_latents_per_part=4,
        hunyuan_max_latents_per_part=24,
        hunyuan_latent_quantum=4,
        surface_points=True,
        surface_points_mode="absolute",
        surface_uniform_density_per_m2=100_000.0,
        surface_sharp_density_per_m2=10_000.0,
        surface_min_points_per_part=32,
        surface_max_points_per_object=8192,
    )
    kwargs.update(overrides)
    return PointCloudDataset(**kwargs)


class TestOnlineHunyuanDataset(unittest.TestCase):
    def test_sample_keys_and_token_surface_invariant(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir))
            sample = ds[0]

            self.assertNotIn("features", sample)
            for key in (
                "token_surface_indices",
                "surface_points",
                "surface_normals",
                "surface_sharp_flags",
                "surface_points_per_part",
                "token_radius",
            ):
                self.assertIn(key, sample)

            counts = sample["points_per_part"]
            idx = sample["token_surface_indices"]
            self.assertEqual(idx.shape[0], int(counts.sum()))
            # The one invariant that covers metre scaling, the pre-attached
            # stream, per-part shuffle, and every global transform at once.
            np.testing.assert_allclose(
                sample["pointclouds"], sample["surface_points"][idx], atol=1e-5
            )
            np.testing.assert_allclose(
                sample["pointclouds_normals"], sample["surface_normals"][idx], atol=1e-5
            )

    def test_no_anchor_reference_is_largest_area_centred_and_unrotated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # cap 8 makes the two quads tie on token count; area must pick the 2x1 quad
            ds = _make_dataset(
                Path(tmpdir),
                hunyuan_max_latents_per_part=8,
                anchor_selection={"mode": "largest_area"},
                floor_edges=False,
            )
            sample = ds[0]
            n_parts = int(sample["num_parts"])
            counts = sample["points_per_part"][:n_parts]
            offsets = np.concatenate([[0], np.cumsum(counts)])
            areas = sample["surface_area_per_part"][:n_parts]

            anchors = np.flatnonzero(sample["anchor_parts"][:n_parts])
            self.assertEqual(anchors.tolist(), [int(np.argmax(areas))])
            self.assertEqual(int((counts == counts.max()).sum()), 2)

            for i in range(n_parts):
                st, ed = int(offsets[i]), int(offsets[i + 1])
                pts, gt = sample["pointclouds"][st:ed], sample["pointclouds_gt"][st:ed]
                rot, trans = sample["rotations"][i], sample["translations"][i]
                np.testing.assert_allclose(pts @ rot.T + trans, gt, atol=1e-5)
                # every part, the reference included, is observed centred
                np.testing.assert_allclose(pts.mean(axis=0), 0.0, atol=1e-5)
            a = int(anchors[0])
            np.testing.assert_allclose(sample["rotations"][a], np.eye(3), atol=1e-6)
            # no floor in the scene: no floor edges for the adjacency head
            self.assertTrue(np.isinf(sample["support_floor_distance"][:n_parts]).all())

    def test_floor_arm_reference_is_unposed_and_object_stands_on_floor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(
                Path(tmpdir),
                common_floor_enabled=True,
                anchor_orientation="unposed",
                anchor_selection={"mode": "largest_area"},
            )
            np.random.seed(5)
            sample = ds[0]
            n_parts = int(sample["num_parts"])
            counts = sample["points_per_part"][:n_parts]
            offsets = np.concatenate([[0], np.cumsum(counts)])
            anchors = np.flatnonzero(sample["anchor_parts"][:n_parts])
            self.assertEqual(anchors.tolist(), [int(np.argmax(sample["surface_area_per_part"][:n_parts]))])
            for i in range(n_parts):
                st, ed = int(offsets[i]), int(offsets[i + 1])
                pts, gt = sample["pointclouds"][st:ed], sample["pointclouds_gt"][st:ed]
                np.testing.assert_allclose(pts @ sample["rotations"][i].T + sample["translations"][i], gt, atol=1e-5)
                np.testing.assert_allclose(pts.mean(axis=0), 0.0, atol=1e-5)
            # the reference is observed like any other part: not at its true orientation
            a = int(anchors[0])
            self.assertFalse(np.allclose(sample["rotations"][a], np.eye(3), atol=1e-3))
            # the object itself stands on the floor, and the floor has adjacency targets
            self.assertAlmostEqual(float(sample["pointclouds_gt"][:, 1].min()), 0.0, places=5)
            self.assertTrue(np.isfinite(sample["support_floor_distance"][:n_parts]).all())

    def test_all_parts_collate_emits_batch_unique_object_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir))
            samples = [ds[0], ds[0]]
            config = _unified_config(False)
            batch = varlen_collate_fn(samples, structural_targets_config=config)
            ids = batch["unified_object_ids_all"].numpy()
            cu = batch["unified_cu_seqlens_batch"].numpy()
            self.assertEqual(ids.shape[0], batch["unified_x_all"].shape[0])
            # one object per sample here: constant within a sample, distinct across samples
            first, second = np.unique(ids[cu[0]:cu[1]]), np.unique(ids[cu[1]:cu[2]])
            self.assertEqual(first.shape[0], 1)
            self.assertEqual(second.shape[0], 1)
            self.assertNotEqual(int(first[0]), int(second[0]))

    def test_latent_budget_clamp_and_quantum(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir))
            sample = ds[0]
            counts = sample["points_per_part"]
            active = counts[counts > 0]
            surface_counts = sample["surface_points_per_part"]
            areas = sample["surface_area_per_part"]
            for k, area, n_surface in zip(
                active.tolist(), areas[: len(active)].tolist(), surface_counts[: len(active)].tolist()
            ):
                expected = round(area * ds.hunyuan_latents_per_m2 / ds.hunyuan_latent_quantum)
                expected *= ds.hunyuan_latent_quantum
                expected = min(
                    max(expected, ds.hunyuan_min_latents_per_part), ds.hunyuan_max_latents_per_part
                )
                expected = min(expected, n_surface)
                self.assertEqual(k, expected)
                # Unique tokens only: FPS never repeat-fills.
            idx = sample["token_surface_indices"]
            self.assertEqual(len(np.unique(idx)), len(idx))

    def test_radius_scales_with_coordinate_scale_multiplier(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # The radius/threshold are deterministic functions of area and the
            # (deterministic) token budget, so no RNG control is needed.
            sample_1 = _make_dataset(root)[0]
            sample_3 = _make_dataset(root, coordinate_scale_multiplier=3.0)[0]
            self.assertAlmostEqual(
                float(sample_3["token_radius"]),
                3.0 * float(sample_1["token_radius"]),
                places=5,
            )
            self.assertAlmostEqual(
                float(sample_3["overlap_threshold"]),
                3.0 * float(sample_1["overlap_threshold"]),
                places=5,
            )

    def test_mode_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with self.assertRaisesRegex(ValueError, "absolute"):
                _make_dataset(root, surface_points_mode="per_object")
            with self.assertRaisesRegex(ValueError, "multiples"):
                _make_dataset(root, hunyuan_min_latents_per_part=6)


def _unified_config(emit: bool) -> dict:
    return {
        "target_source": "token_radius",
        "radius_factor": 1.0,
        "unified_preparation": {
            "contact_surface_removal": True,
            "contact_surface_normal_threshold": -0.7,
            "emit_point_indices": emit,
        },
    }


class TestUnifiedPointIndexThreading(unittest.TestCase):
    def test_collate_indices_align_with_unified_layout(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir))
            samples = [ds[0], ds[0]]
            np.random.seed(11)
            batch = varlen_collate_fn(samples, structural_targets_config=_unified_config(True))

            self.assertIn("token_surface_indices", batch)
            idx = batch["unified_point_indices"].numpy()
            self.assertEqual(idx.shape[0], batch["unified_x_all"].shape[0])
            cond = batch["unified_cond_all"].numpy()
            role = batch["unified_role_ids"].numpy()
            pointclouds = batch["pointclouds"].numpy()
            pointclouds_gt = batch["pointclouds_gt"].numpy()
            qf_rows = role != 0
            asm_rows = role == 0
            np.testing.assert_allclose(cond[qf_rows], pointclouds[idx[qf_rows]], atol=1e-6)
            np.testing.assert_allclose(cond[asm_rows], pointclouds_gt[idx[asm_rows]], atol=1e-6)

    def test_gated_off_batch_is_identical(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir))
            sample = ds[0]
            np.random.seed(5)
            with_flag = varlen_collate_fn([sample], structural_targets_config=_unified_config(True))
            np.random.seed(5)
            without_flag = varlen_collate_fn([sample], structural_targets_config=_unified_config(False))

            self.assertIn("unified_point_indices", with_flag)
            self.assertNotIn("unified_point_indices", without_flag)
            with_flag.pop("unified_point_indices")
            self.assertEqual(set(with_flag.keys()), set(without_flag.keys()))
            for key, value in with_flag.items():
                if torch.is_tensor(value):
                    self.assertTrue(
                        torch.equal(value, without_flag[key]), f"tensor mismatch for {key}"
                    )

class _StubEncoder(torch.nn.Module):
    """Mimics PointCrossAttentionEncoder's interface with tiny deterministic ops.

    ``cross_attn`` depends on the full context but treats query rows
    independently, exactly like the real block. ``self_attn`` mixes across the
    K axis, so any query padding leaking into stage 2 corrupts real latents
    and fails the per-part reference comparison.
    """

    def __init__(self):
        super().__init__()
        self.point_feats = 4
        self.normal_pe = False
        self.fourier_embedder = torch.nn.Identity()  # keeps xyz as-is
        self.input_proj = torch.nn.Identity()  # width = 3 + point_feats = 7
        self.ln_post = None

    @staticmethod
    def cross_attn(query, data):
        return query + data.mean(dim=1, keepdim=True)

    @staticmethod
    def self_attn(latents):
        return latents + latents.mean(dim=1, keepdim=True)


class _StubVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _StubEncoder()

    @staticmethod
    def pre_kl(latents):
        # (B, K, 7) -> (B, K, 128); the posterior mean-slice keeps the first 64.
        return latents.repeat(1, 1, 19)[..., :128]


def _reference_features(batch, vae, quantum, sharp_flag=False):
    """Old-semantics reference: every part context-tiled and encoded alone.

    Cyclic tiling to the bucket quantum is part of the module's contract (it
    changes the cross-attention context), so the reference replicates it and
    then runs a strictly per-part (B=1, unpadded queries) encode.
    """
    total = batch["pointclouds"].shape[0]
    features = torch.zeros(total, 64)
    flags_out = torch.zeros(total)
    points_per_part = batch["points_per_part"]
    cu_seqlens = batch["cu_seqlens"]
    surface_points = batch["surface_points"]
    surface_normals = batch["surface_normals"]
    surface_flags = batch["surface_sharp_flags"]
    surface_counts = batch["surface_points_per_part"]
    token_idx = batch["token_surface_indices"]
    for row in range(points_per_part.shape[0]):
        token_cursor = int(cu_seqlens[row])
        surface_cursor = 0
        for part in range(points_per_part.shape[1]):
            token_count = int(points_per_part[row, part])
            surface_count = int(surface_counts[row, part])
            if token_count == 0:
                surface_cursor += surface_count
                continue
            surface = surface_points[row, surface_cursor : surface_cursor + surface_count].float()
            normals = surface_normals[row, surface_cursor : surface_cursor + surface_count].float()
            flags = surface_flags[row, surface_cursor : surface_cursor + surface_count].reshape(-1, 1).float()
            local = (token_idx[token_cursor : token_cursor + token_count] - surface_cursor).long()
            low, high = surface.min(dim=0).values, surface.max(dim=0).values
            center = (low + high) * 0.5
            scale = 2.0 * HUNYUAN_SCALE / (high - low).max().clamp_min(1e-6)
            part_surface = torch.cat(((surface - center) * scale, normals, flags), dim=-1)
            padded = math.ceil(surface_count / quantum) * quantum
            if surface_count < padded:
                reps = (padded + surface_count - 1) // surface_count
                part_surface = part_surface.repeat(reps, 1)[:padded]
            part_surface = part_surface.to(torch.float16)
            latents = encode_injected(
                vae, part_surface[None, :, :3], part_surface[None, :, 3:], local[None]
            )
            features[token_cursor : token_cursor + token_count] = latents[0]
            flags_out[token_cursor : token_cursor + token_count] = flags[local.reshape(-1), 0]
            token_cursor += token_count
            surface_cursor += surface_count
    if sharp_flag:
        features = torch.cat((features, flags_out.unsqueeze(-1)), dim=-1)
    return features


class TestHunyuanVarLenEncoder(unittest.TestCase):
    def _batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = _make_dataset(Path(tmpdir))
            np.random.seed(2)
            return varlen_collate_fn([ds[0], ds[0]], structural_targets_config=_unified_config(True))

    def test_zero_parameters_and_empty_state_dict(self):
        extractor = HunyuanShapeVAEVarLenFeatures(hunyuan_root="/nonexistent", checkpoint="/nonexistent")
        self.assertEqual(len(list(extractor.parameters())), 0)
        self.assertEqual(len(extractor.state_dict()), 0)
        self.assertTrue(extractor.requires_batch_context)
        self.assertIsNone(extractor.raw_descriptor_dim)
        self.assertEqual(extractor.pc_feat_dim, 64)
        self.assertEqual(
            HunyuanShapeVAEVarLenFeatures(
                hunyuan_root="/x", checkpoint="/x", append_sharp_flag_to_flow_features=True
            ).pc_feat_dim,
            65,
        )

    def test_forward_matches_per_part_reference(self):
        batch = self._batch()
        for sharp_flag in (False, True):
            extractor = HunyuanShapeVAEVarLenFeatures(
                hunyuan_root="/nonexistent",
                checkpoint="/nonexistent",
                surface_bucket_quantum=64,
                append_sharp_flag_to_flow_features=sharp_flag,
            )
            vae = _StubVAE()
            extractor._holder.append(vae)
            features = extractor(batch)["features"]
            expected = _reference_features(batch, vae, quantum=64, sharp_flag=sharp_flag)
            self.assertEqual(features.shape, expected.shape)
            torch.testing.assert_close(features, expected, atol=1e-6, rtol=1e-6)

    def test_cross_stage_batching_and_padding_isolation(self):
        batch = self._batch()
        counts = batch["points_per_part"]
        active = sorted({int(c) for c in counts[counts > 0].tolist()})
        self.assertGreater(len(active), 1, "toy batch must mix token counts to exercise query padding")
        extractor = HunyuanShapeVAEVarLenFeatures(
            hunyuan_root="/nonexistent", checkpoint="/nonexistent", surface_bucket_quantum=8192
        )
        vae = _StubVAE()
        extractor._holder.append(vae)
        cross_calls, post_calls = [], []

        def spy_cross(vae_, pc, feats, query_index):
            cross_calls.append((tuple(pc.shape), tuple(query_index.shape)))
            return encode_cross(vae_, pc, feats, query_index)

        def spy_post(vae_, latents, readout="mean"):
            post_calls.append(tuple(latents.shape))
            return encode_post(vae_, latents, readout)

        with patch(
            "moca.encoder.hunyuan_shapevae_varlen.encode_cross", spy_cross
        ), patch("moca.encoder.hunyuan_shapevae_varlen.encode_post", spy_post):
            features = extractor(batch)["features"]

        # One context bucket -> a single batched cross-attention call with the
        # query axis padded to the largest token count.
        self.assertEqual(len(cross_calls), 1)
        self.assertEqual(cross_calls[0][0][1], 8192)
        self.assertEqual(cross_calls[0][1][1], active[-1])
        # Stage 2 never sees padding: one call per distinct token count.
        self.assertEqual(len(post_calls), len(active))
        self.assertEqual(sorted(shape[1] for shape in post_calls), active)
        torch.testing.assert_close(
            features, _reference_features(batch, vae, quantum=8192), atol=1e-6, rtol=1e-6
        )

    def test_bucket_quantum_padding(self):
        batch = self._batch()
        extractor = HunyuanShapeVAEVarLenFeatures(
            hunyuan_root="/nonexistent", checkpoint="/nonexistent", surface_bucket_quantum=64
        )
        extractor._holder.append(_StubVAE())
        cross_calls = []

        def spy_cross(vae_, pc, feats, query_index):
            cross_calls.append(tuple(pc.shape))
            return encode_cross(vae_, pc, feats, query_index)

        with patch("moca.encoder.hunyuan_shapevae_varlen.encode_cross", spy_cross):
            extractor(batch)
        self.assertGreater(len(cross_calls), 0)
        # Every encode chunk must be padded to a multiple of the quantum.
        for shape in cross_calls:
            self.assertEqual(shape[1] % 64, 0)

    def test_out_of_bounds_token_indices_raise(self):
        batch = self._batch()
        batch["token_surface_indices"] = torch.as_tensor(batch["token_surface_indices"]).clone()
        batch["token_surface_indices"][0] = 10**6
        extractor = HunyuanShapeVAEVarLenFeatures(hunyuan_root="/nonexistent", checkpoint="/nonexistent")
        extractor._holder.append(_StubVAE())
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            extractor(batch)

    def test_forward_requires_batch_keys(self):
        extractor = HunyuanShapeVAEVarLenFeatures(hunyuan_root="/nonexistent", checkpoint="/nonexistent")
        with self.assertRaisesRegex(KeyError, "token_surface_indices"):
            extractor({"pointclouds": torch.zeros(4, 3)})


if __name__ == "__main__":
    unittest.main()
