"""Split table stamped into the surface cache: hdf5-free fragment lists.

Covers scripts/build_surface_cache.py::_stamp_split_lists and the
cache-first branch of PointCloudDataset._build_fragment_list — the pair that
lets hunyuan-online training run without the main {dataset}.hdf5 file.
"""

import csv
import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moca.data.dataset import PointCloudDataset


def _load_build_script():
    path = REPO_ROOT / "scripts" / "build_surface_cache.py"
    spec = importlib.util.spec_from_file_location("build_surface_cache", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Fragment name -> part count. frag_single is filtered out by min_parts=2;
# frag_ghost appears in the split list but not in the hdf5 (stamp drops it,
# mirroring the loader's KeyError skip).
FRAGS = {"frag0": 3, "frag1": 2, "frag_single": 1}
TRAIN_SPLIT = [b"frag0", b"frag_ghost", b"frag1", b"frag_single"]
VAL_SPLIT = [b"frag1", b"frag0"]
POINTS_PER_PART = 256
RWS = 0.5

DATASET_KWARGS = dict(
    split="train",
    dataset_name="toy",
    min_parts=2,
    max_parts=8,
    anchor_free=True,
    scale_mode="real_world",
    real_world_scale_enabled=True,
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

# Must mirror PointCloudDataset._surface_cache_attrs() for DATASET_KWARGS.
CACHE_ATTRS = {
    "surface_uniform_density_per_m2": 100_000.0,
    "surface_sharp_density_per_m2": 10_000.0,
    "surface_min_points_per_part": 32.0,
    "surface_max_points_per_object": 8192.0,
    "surface_max_points_per_part": 0.0,
}


def _write_toy_hdf5(path: Path):
    with h5py.File(path, "w") as h5:
        splits = h5.create_group("data_split").create_group("toy")
        splits.create_dataset("train", data=np.array(TRAIN_SPLIT))
        splits.create_dataset("val", data=np.array(VAL_SPLIT))
        for name, n_parts in FRAGS.items():
            frag = h5.create_group(name)
            for i in range(n_parts):
                frag.create_group(f"part_{i:03d}")


def _write_scale_csv(path: Path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "object_longest_dim_m"])
        for name in FRAGS:
            writer.writerow([name, str(RWS)])


def _write_fake_cache(cache_root: Path, hdf5_path: Path | None, frag_names=("frag0", "frag1")):
    """Fake but structurally valid cache; stamped from hdf5_path unless None."""
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / "toy_surface_cache.h5"
    rng = np.random.default_rng(0)
    with h5py.File(cache_path, "w") as out:
        for key, value in CACHE_ATTRS.items():
            out.attrs[key] = float(value)
        for name in frag_names:
            n_parts = FRAGS[name]
            total = n_parts * POINTS_PER_PART
            g = out.create_group(name)
            g.create_dataset("points", data=rng.uniform(-0.1, 0.1, (total, 3)).astype(np.float16))
            normals = rng.normal(size=(total, 3))
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            g.create_dataset("normals", data=normals.astype(np.float16))
            g.create_dataset("sharp", data=(rng.uniform(size=total) > 0.5).astype(np.uint8))
            g.create_dataset(
                "points_per_part", data=np.full(n_parts, POINTS_PER_PART, dtype=np.int64)
            )
            g.create_dataset(
                "part_areas_m2", data=0.01 * (1 + np.arange(n_parts, dtype=np.float64))
            )
            g.attrs["rws_built"] = RWS
            g.attrs["total_parts"] = n_parts
        if hdf5_path is not None:
            _load_build_script()._stamp_split_lists(out, hdf5_path, "toy")
    return cache_path


@pytest.fixture
def toy_root(tmp_path):
    hdf5_path = tmp_path / "toy.hdf5"
    _write_toy_hdf5(hdf5_path)
    _write_scale_csv(tmp_path / "sizes.csv")
    return tmp_path


def _make_dataset(root: Path, data_path: Path, use_cache: bool, **overrides):
    kwargs = dict(
        DATASET_KWARGS,
        data_path=str(data_path),
        real_world_scale_csv_path=str(root / "sizes.csv"),
        use_surface_cache=use_cache,
        surface_cache_root=str(root / "surface_cache"),
    )
    kwargs.update(overrides)
    return PointCloudDataset(**kwargs)


def test_stamp_drops_missing_and_preserves_order(toy_root):
    out_path = toy_root / "stamped.h5"
    with h5py.File(out_path, "w") as out:
        _load_build_script()._stamp_split_lists(out, toy_root / "toy.hdf5", "toy")
    with h5py.File(out_path, "r") as out:
        train = out["data_split/train"]
        assert [n.decode() for n in train["names"][:]] == ["frag0", "frag1", "frag_single"]
        assert train["part_counts"][:].tolist() == [3, 2, 1]
        val = out["data_split/val"]
        assert [n.decode() for n in val["names"][:]] == ["frag1", "frag0"]
        assert val["part_counts"][:].tolist() == [2, 3]


def test_fragment_list_matches_hdf5_path(toy_root):
    hdf5_path = toy_root / "toy.hdf5"
    _write_fake_cache(toy_root / "surface_cache", hdf5_path)
    for split in ("train", "val"):
        ds_h5 = _make_dataset(toy_root, hdf5_path, use_cache=False, split=split)
        ds_cache = _make_dataset(toy_root, hdf5_path, use_cache=True, split=split)
        assert ds_cache.fragments == ds_h5.fragments
        assert ds_cache.min_part_count == ds_h5.min_part_count
        assert ds_cache.max_part_count == ds_h5.max_part_count


def test_no_hdf5_needed(toy_root):
    _write_fake_cache(toy_root / "surface_cache", toy_root / "toy.hdf5")
    missing = toy_root / "gone.hdf5"
    (toy_root / "toy.hdf5").unlink()

    ds = _make_dataset(toy_root, missing, use_cache=True)
    assert ds.fragments == ["frag0", "frag1"]
    sample = ds[0]
    for key in ("pointclouds", "surface_points", "token_surface_indices"):
        assert key in sample
    assert int(sample["num_parts"]) == FRAGS["frag0"]


def test_unstamped_cache_falls_back_to_hdf5(toy_root):
    hdf5_path = toy_root / "toy.hdf5"
    _write_fake_cache(toy_root / "surface_cache", hdf5_path=None)
    ds = _make_dataset(toy_root, hdf5_path, use_cache=True)
    assert ds.fragments == ["frag0", "frag1"]


def test_incomplete_cache_fails_fast(toy_root):
    hdf5_path = toy_root / "toy.hdf5"
    cache_path = _write_fake_cache(toy_root / "surface_cache", hdf5_path)
    with h5py.File(cache_path, "a") as out:
        del out["frag1"]
    with pytest.raises(RuntimeError, match="missing 1/2 fragments"):
        _make_dataset(toy_root, hdf5_path, use_cache=True)
