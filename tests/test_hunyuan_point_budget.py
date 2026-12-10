"""Tests for hunyuan point-budget batching: token estimate + object-count carving."""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moca.data.dataset import PointCloudDataset
from moca.data.datamodule import _compose_scenes_from_batch


def _budget_dataset(latents_per_m2=10000.0, min_latents=24, max_latents=1024, quantum=8):
    ds = PointCloudDataset.__new__(PointCloudDataset)
    ds.hunyuan_latents_per_m2 = float(latents_per_m2)
    ds.hunyuan_min_latents_per_part = int(min_latents)
    ds.hunyuan_max_latents_per_part = int(max_latents)
    ds.hunyuan_latent_quantum = int(quantum)
    return ds


def test_token_budget_formula():
    ds = _budget_dataset()
    areas = np.array([0.01, 0.0001, 1.0])  # 100 raw, below floor, above cap
    budget = ds._hunyuan_token_budget(areas)
    # np.round is round-half-to-even: round(12.5)*8 = 96; floor 24; cap 1024
    assert budget.tolist() == [96, 24, 1024]
    # quantum rounding: 0.0125 m^2 * 10000 = 125 -> round(125/8)*8 = 128
    assert ds._hunyuan_token_budget(np.array([0.0125])).tolist() == [128]


def _fake_sample(idx, num_parts):
    n = 10 * num_parts
    pts = np.random.default_rng(idx).normal(size=(n, 3)).astype(np.float32)
    ppp = np.zeros(100, dtype=np.int64)
    ppp[:num_parts] = 10
    return {
        "index": idx, "name": f"obj{idx}", "dataset_name": "test", "num_parts": num_parts,
        "overlap_threshold": np.float32(0.05),
        "pointclouds": pts.copy(), "pointclouds_gt": pts.copy(),
        "pointclouds_normals": pts.copy(), "pointclouds_normals_gt": pts.copy(),
        "rotations": np.tile(np.eye(3, dtype=np.float32), (100, 1, 1)),
        "translations": np.zeros((100, 3), dtype=np.float32),
        "points_per_part": ppp,
        "scales": np.float32(0.25),
        "coordinate_scale_multiplier": np.float32(1.0),
        "anchor_parts": np.array([True] + [False] * 99),
        "anchor_indices": np.array([True] * 10 + [False] * (n - 10)),
        "init_rotation": np.eye(3, dtype=np.float32),
        "support_floor_distance": np.zeros(100, dtype=np.float32),
    }


def test_target_objects_carving_covers_pool_and_respects_limits():
    batch = [_fake_sample(i, num_parts=3) for i in range(7)]
    scenes = _compose_scenes_from_batch(
        batch,
        deterministic=True,
        mode="target_objects",
        min_objects=1,
        max_objects=3,
        max_total_parts=100,
    )
    sizes = [len(s["scene_object_names"]) for s in scenes]
    assert all(1 <= n <= 3 for n in sizes)
    # every object from the pool ends up in exactly one scene (tail kept with min_objects=1)
    assert sum(sizes) == 7
    # deterministic grouping reproduces
    scenes2 = _compose_scenes_from_batch(
        batch, deterministic=True, mode="target_objects",
        min_objects=1, max_objects=3, max_total_parts=100,
    )
    assert [len(s["scene_object_names"]) for s in scenes2] == sizes


def test_target_k_mode_unchanged():
    batch = [_fake_sample(i, num_parts=3) for i in range(6)]
    scenes = _compose_scenes_from_batch(
        batch,
        deterministic=True,
        mode="target_k",
        min_objects=2,
        max_objects=8,
        target_min_parts=6,
        target_max_parts=9,
        max_total_parts=100,
    )
    for s in scenes:
        assert len(s["scene_object_names"]) >= 2


def test_real_world_csv_dataset_template(tmp_path):
    csv = tmp_path / "gso_real_world_sizes.csv"
    csv.write_text("name,object_longest_dim_m\ngso/Shoe/x/fractured_0,0.29\n")
    ds = PointCloudDataset.__new__(PointCloudDataset)
    ds.real_world_scale_enabled = True
    ds.dataset_name = "gso"
    ds.real_world_scale_datasets = {"gso"}
    ds.real_world_scale_csv_path = str(tmp_path / "{dataset}_real_world_sizes.csv")
    mapping = ds._load_real_world_scale_map()
    assert mapping == {"gso/Shoe/x/fractured_0": 0.29}
    # plain paths (no placeholder) keep working
    ds.real_world_scale_csv_path = str(csv)
    assert ds._load_real_world_scale_map() == mapping


def test_scene_dataset_provenance():
    pure = [_fake_sample(i, num_parts=2) for i in range(3)]  # all dataset_name="test"
    scenes = _compose_scenes_from_batch(
        pure, deterministic=True, mode="target_objects",
        min_objects=1, max_objects=3, max_total_parts=100,
    )
    assert all(s["dataset_name"] == "test" for s in scenes)

    mixed = [_fake_sample(i, num_parts=2) for i in range(3)]
    mixed[1]["dataset_name"] = "other"
    scenes = _compose_scenes_from_batch(
        mixed, deterministic=True, mode="target_objects",
        min_objects=3, max_objects=3, max_total_parts=100,
    )
    assert scenes[0]["dataset_name"] == "composed"


def _surface_dataset(min_points, max_points_per_part, max_points_per_object):
    """Bare dataset with just the absolute-mode surface sampling knobs the sampler reads."""
    import trimesh  # noqa: F401  (sampler dependency, imported by dataset)

    class _Pool:
        map = staticmethod(map)

        def shutdown(self, *args, **kwargs):
            pass

    ds = PointCloudDataset.__new__(PointCloudDataset)
    ds.surface_points_mode = "absolute"
    ds.surface_uniform_density_per_m2 = 60000.0
    ds.surface_sharp_density_per_m2 = 60000.0
    ds.surface_min_points_per_part = int(min_points)
    ds.surface_max_points_per_part = int(max_points_per_part)
    ds.surface_max_points_per_object = int(max_points_per_object)
    ds.real_world_scale_datasets = set()
    ds._real_world_scale_by_name = {}
    ds._real_world_scale_for_sample = lambda name: 0.5  # == observable extent -> to_meters = 1
    ds._eval_mesh_seed = lambda sample_index, salt: int(salt)
    ds.pool = _Pool()
    return ds


def _box_parts():
    import trimesh

    # areas 6e-4 (below floor), 0.06 (in range), 1.5 m^2 (above the per-part cap)
    return [trimesh.creation.box(extents=(e, e, e)) for e in (0.01, 0.1, 0.5)]


def test_surface_per_part_cap_and_floor():
    ds = _surface_dataset(min_points=1024, max_points_per_part=5120, max_points_per_object=0)
    points, normals, flags, counts, areas = ds._sample_surface_points(
        _box_parts(), sample_index=0, fragment_name="test/obj"
    )
    # per pool: max(round(A * 60000), 1024) capped at 5120 -> [1024, 3600, 5120]; context = 2x
    assert counts.tolist() == [2048, 7200, 10240]
    for pts, nrm, flg, n in zip(points, normals, flags, counts):
        assert pts.shape == (n, 3) and nrm.shape == (n, 3) and flg.shape == (n, 1)
        assert int(flg.sum()) == n // 2  # half uniform, half sharp
    np.testing.assert_allclose(areas, [6e-4, 0.06, 1.5], rtol=1e-5)


def test_surface_per_part_cap_disabled_keeps_density():
    ds = _surface_dataset(min_points=1024, max_points_per_part=0, max_points_per_object=0)
    _, _, _, counts, _ = ds._sample_surface_points(
        _box_parts(), sample_index=0, fragment_name="test/obj"
    )
    assert counts.tolist() == [2048, 7200, 180000]


def test_surface_per_part_cap_precedes_object_cap():
    # per-part cap first (-> 2048 + 7200 + 10240 = 19488), then the object cap shrinks all
    ds = _surface_dataset(min_points=1024, max_points_per_part=5120, max_points_per_object=16000)
    _, _, _, counts, _ = ds._sample_surface_points(
        _box_parts(), sample_index=0, fragment_name="test/obj"
    )
    # the object cap shrinks parts proportionally but the floor is re-applied, so
    # the smallest part stays at the floor while the others give up points
    assert counts.tolist()[0] == 2048
    assert counts.tolist()[1] < 7200 and counts.tolist()[2] < 10240
    assert int(counts.sum()) < 19488


def test_surface_cache_attrs_include_per_part_cap():
    ds = _surface_dataset(min_points=1024, max_points_per_part=5120, max_points_per_object=0)
    attrs = ds._surface_cache_attrs()
    assert attrs["surface_max_points_per_part"] == 5120.0
    assert attrs["surface_min_points_per_part"] == 1024.0


def test_scene_scale_sqrt_objects_switch():
    kwargs = dict(
        deterministic=True, mode="target_objects", min_objects=4, max_objects=4,
        max_total_parts=100, scale_mode="robust_part_bbox",
    )
    with_sqrt = _compose_scenes_from_batch([_fake_sample(i, num_parts=2) for i in range(4)], **kwargs)[0]
    without = _compose_scenes_from_batch(
        [_fake_sample(i, num_parts=2) for i in range(4)], scale_by_sqrt_objects=False, **kwargs
    )[0]
    # 4 objects: the default divides coordinates by an extra sqrt(4) = 2
    assert np.isclose(float(with_sqrt["scales"]), 2.0 * float(without["scales"]), rtol=1e-6)
    np.testing.assert_allclose(without["pointclouds_gt"], 2.0 * with_sqrt["pointclouds_gt"], rtol=1e-5)
    np.testing.assert_allclose(without["point_scales"], 0.5 * with_sqrt["point_scales"], rtol=1e-6)
