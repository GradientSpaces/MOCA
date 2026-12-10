"""Precompute the surface samples of a dataset (the surface cache).

Sampling every fragment's surface from the raw meshes on each load is the dominant
dataloader cost. This script runs the exact same sampling once per fragment (through
the PointCloudDataset internals) and stores the result, in metres, as fp16 in one HDF5
per dataset. Training and evaluation then read compact arrays instead of meshes
(data.use_surface_cache=true, the default).

The per-fragment build-time real-world size is recorded, so a size CSV update only
rescales coordinates at load time instead of invalidating the cache. The sampling
knobs are stored as root attributes and validated at load time.

Usage:
    python scripts/build_surface_cache.py --data-root <data_root> --dataset everyday \
        [--workers 12] [--limit N] [--out-root DIR]

Needs <data_root>/<dataset>.hdf5 and <data_root>/<dataset>_real_world_sizes.csv; writes
<data_root>/surface_cache/<dataset>_surface_cache.h5.

Sharding (e.g. one cluster job per shard): --shard I --num-shards N builds every N-th
fragment into a separate {dataset}_surface_cache.shardII-of-NN.h5; fragments
already present in the main cache file are skipped. Once all shards finish, fold them
into the main file the dataloader reads (no dataset build, runs in minutes):

    python scripts/build_surface_cache.py --data-root <data_root> --dataset everyday --merge

Resumable: existing fragments in the output file are skipped. Fragments that fail to
build are logged to {dataset}_failed_fragments*.txt next to the output file and
skipped; rerun (e.g. with fewer --workers) to retry them.

The split table of the HDF5 (fragment names + part counts) is stamped into the cache
(automatic for single-file builds and --merge), so the fragment list is built from the
cache alone and {dataset}.hdf5 is not read during training. To upgrade an existing
cache in place, without a rebuild:

    python scripts/build_surface_cache.py --data-root <data_root> --dataset everyday --stamp-splits-only
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_WORKER_DATASET = None
DEFAULT_CACHE_DIR = "surface_cache"   # data.surface_cache_root of config/data/moca_benchmark.yaml
_OUT_DATASET = None    # output dataset name when it differs from the source (fragment names are re-prefixed)


def _out_name(fragment_name: str) -> str:
    """Fragment name under the output dataset (prefix rewrite for --out-dataset)."""
    if _OUT_DATASET is None:
        return fragment_name
    src = _WORKER_DATASET.dataset_name
    assert fragment_name.startswith(src + "/"), fragment_name
    return _OUT_DATASET + fragment_name[len(src):]


def _build_dataset(config_name: str, data_root: str, dataset_name: str, overrides: tuple[str, ...] = ()):
    import hydra

    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / "config"), version_base="1.3"):
        cfg = hydra.compose(
            config_name=config_name,
            overrides=[
                f"data_root={data_root}",
                f"data.dataset_names=[{dataset_name}]",
                # any dataset with a {dataset}_real_world_sizes.csv can be built, not only
                # the ones listed in the training config
                f"data.real_world_scale.datasets=[{dataset_name}]",
                "data.num_workers=0",
                "++data.use_surface_cache=false",
                *overrides,
            ],
        )
        dm = hydra.utils.instantiate(cfg.data)
        dm.setup("fit")
    datasets = [d for d in dm.train_dataset.datasets + dm.val_dataset.datasets
                if d.dataset_name == dataset_name]
    if not datasets:
        raise ValueError(f"Dataset '{dataset_name}' not found under {data_root}")
    return datasets


def _worker_init():
    # Workers inherit the parent's fully built dataset through fork — rebuilding
    # it per process would repeat the full fragment index scan (10+ min on large
    # datasets, paid again on every maxtasksperchild recycle). Only reset the
    # state that must not be shared across a fork: the HDF5 read handle and the
    # mesh-loading thread pool.
    ds = _WORKER_DATASET
    ds._h5_file = None
    ds.pool = ThreadPoolExecutor(max_workers=ds.pool._max_workers)


def _process_fragment(fragment_name: str):
    # One bad fragment (huge mesh, corrupt group, transient ENOMEM) must not
    # kill the whole run: report the failure instead of raising through the pool.
    try:
        return _build_fragment(fragment_name)
    except Exception:
        import traceback

        return {"name": fragment_name, "error": traceback.format_exc()}


def _build_fragment(fragment_name: str):
    ds = _WORKER_DATASET
    group = ds._get_h5_file()[fragment_name]
    from moca.data.dataset import _get_fragment_part_group

    part_group = _get_fragment_part_group(group)
    total_parts = len(part_group.keys())
    all_ids = np.arange(total_parts, dtype=np.int64)
    meshes = ds._load_selected_meshes(fragment_name, all_ids)

    rws = float(ds._real_world_scale_for_sample(fragment_name))
    all_verts = np.concatenate([mesh.vertices for mesh in meshes], axis=0)
    extent = max(float(np.max(all_verts.max(axis=0) - all_verts.min(axis=0))), 1e-8)
    scale_to_meters = rws / extent          # the physical scale of the object

    # raw-unit part areas + extent of what is actually sampled (for the area cache)
    part_areas_raw = [float(m.area) for m in meshes]
    ev = np.concatenate([np.asarray(m.vertices) for m in meshes], axis=0)
    extent_raw = float(np.max(ev.max(axis=0) - ev.min(axis=0)))
    for mesh in meshes:
        mesh.vertices *= scale_to_meters

    pts_list, nrm_list, flg_list, counts, areas = ds._sample_surface_points(
        meshes, 0, fragment_name=fragment_name
    )
    return {
        "name": _out_name(fragment_name),
        "part_areas_raw": np.asarray(part_areas_raw, dtype=np.float64),
        "extent_raw": extent_raw,
        "points": np.concatenate(pts_list, axis=0).astype(np.float16),
        "normals": np.concatenate(nrm_list, axis=0).astype(np.float16),
        "sharp": (np.concatenate(flg_list, axis=0).reshape(-1) > 0.5).astype(np.uint8),
        "points_per_part": np.asarray(counts, dtype=np.int64),
        "part_areas_m2": np.asarray(areas, dtype=np.float64),
        "rws_built": rws,
        "total_parts": total_parts,
    }


def _iter_fragment_paths(group, prefix: str = ""):
    # Fragment names are nested h5 paths ("prefix/category/instance"), so root
    # .keys() only sees the shared top-level prefix. A fragment group is
    # identified by holding a 'points' dataset; anything else is an
    # intermediate group to descend into.
    for name, obj in group.items():
        if not isinstance(obj, h5py.Group):
            continue
        path = f"{prefix}{name}"
        if "points" in obj:
            yield path
        else:
            yield from _iter_fragment_paths(obj, f"{path}/")


def _stamp_split_lists(out: h5py.File, hdf5_path: Path, dataset_name: str, out_dataset: str | None = None) -> None:
    """Copy the hdf5 split table (fragment names + part counts) into the cache.

    With this stamp, PointCloudDataset._build_fragment_list runs from the cache
    alone and training no longer needs {dataset}.hdf5 at all. Names are copied
    verbatim and in order; names missing from the hdf5 are dropped, mirroring
    the loader's hdf5 branch (which skips them via KeyError).
    """
    from moca.data.dataset import _get_fragment_part_group

    stamped = {}
    with h5py.File(hdf5_path, "r", libver="latest", swmr=True) as h5:
        for split, raw in h5["data_split"][dataset_name].items():
            names: list[bytes] = []
            counts: list[int] = []
            for r in raw[:]:
                try:
                    count = len(_get_fragment_part_group(h5[r.decode()]).keys())
                except KeyError:
                    continue
                if out_dataset is not None:
                    r = (out_dataset + r.decode()[len(dataset_name):]).encode()
                names.append(r)
                counts.append(count)
            grp = out.require_group(f"data_split/{split}")
            for key in ("names", "part_counts"):
                if key in grp:
                    del grp[key]
            grp.create_dataset(
                "names", data=np.asarray(names) if names else np.zeros((0,), dtype="S1")
            )
            grp.create_dataset("part_counts", data=np.asarray(counts, dtype=np.int64))
            stamped[split] = len(names)
    print(f"Stamped split table for '{dataset_name}': "
          + ", ".join(f"{split}={n}" for split, n in stamped.items()))


def _merge_shards(out_root: Path, dataset: str, hdf5_path: Path, out_dataset: str | None = None) -> Path | None:
    """Fold shard files into the main cache; returns its path (None when there are no shards)."""
    cache_name = out_dataset or dataset
    main_path = out_root / f"{cache_name}_surface_cache.h5"
    shard_paths = sorted(out_root.glob(f"{cache_name}_surface_cache.shard*-of-*.h5"))
    if not shard_paths:
        print(f"No shard files for '{cache_name}' in {out_root}")
        return None
    copied = 0
    skipped = 0
    with h5py.File(main_path, "a", libver="latest") as out:
        for shard_path in shard_paths:
            with h5py.File(shard_path, "r", libver="latest") as src:
                for key in src.attrs:
                    if key not in out.attrs:
                        out.attrs[key] = float(src.attrs[key])
                    elif float(out.attrs[key]) != float(src.attrs[key]):
                        raise ValueError(
                            f"Sampling knob '{key}' differs: {shard_path.name} has "
                            f"{float(src.attrs[key])}, {main_path.name} has "
                            f"{float(out.attrs[key])}. Refusing to merge caches built "
                            f"with different configs."
                        )
                for name in _iter_fragment_paths(src):
                    if name in out:
                        if "points" in out[name]:
                            skipped += 1
                            continue
                        del out[name]  # torn leftover from a hard-killed run
                    if "/" in name:
                        out.require_group(name.rsplit("/", 1)[0])
                    out.copy(src[name], name)
                    copied += 1
                    if copied % 1000 == 0:
                        out.flush()
            print(f"{shard_path.name} merged ({copied} copied, {skipped} already present so far)",
                  flush=True)
        _stamp_split_lists(out, hdf5_path, dataset, out_dataset)
    print(f"Done: {copied} fragments merged into {main_path} ({skipped} already present).")
    print(f"Verify the cache, then remove the shard files:\n"
          f"    rm {out_root}/{cache_name}_surface_cache.shard*-of-*.h5")
    return main_path


def _write_sidecars(data_root: Path, dataset: str, out_dataset: str, cache_path: Path) -> None:
    """Sidecar files so --out-dataset is usable by the datamodule without an hdf5: area cache from
    the sampled meshes and size CSV with re-prefixed names."""
    import csv

    area_dir = data_root / "hunyuan_area_cache"
    area_dir.mkdir(parents=True, exist_ok=True)
    area_path = area_dir / f"{out_dataset}_part_areas.npz"
    # Rebuilt from the whole cache file on every run (robust to resumes): the area cache holds
    # raw-unit part areas + the extent that converts them to m^2 via (rws / extent)^2. The cache
    # was scaled with the source object's extent, so that extent (from the source area cache) and
    # part_areas_m2 * (extent / rws_built)^2 reproduce the sampled metric areas exactly.
    clean = np.load(area_dir / f"{dataset}_part_areas.npz", allow_pickle=True)
    clean_extent = dict(zip([str(n) for n in clean["fragments"]], np.asarray(clean["extents"], dtype=np.float64)))
    merged = {}
    with h5py.File(cache_path, "r", libver="latest") as done_file:
        for name in _iter_fragment_paths(done_file):
            g = done_file[name]
            ext = float(clean_extent[dataset + name[len(out_dataset):]])
            scale = float(g.attrs["rws_built"]) / ext
            merged[name] = (np.asarray(g["part_areas_m2"][:], dtype=np.float64) / scale**2, ext)
    names_sorted = sorted(merged)
    np.savez_compressed(area_path, fragments=np.asarray(names_sorted, dtype=object),
                        areas=np.asarray([merged[n][0] for n in names_sorted], dtype=object),
                        extents=np.asarray([merged[n][1] for n in names_sorted], dtype=np.float64))
    src_csv = data_root / f"{dataset}_real_world_sizes.csv"
    dst_csv = data_root / f"{out_dataset}_real_world_sizes.csv"
    with src_csv.open(newline="") as fi, dst_csv.open("w", newline="") as fo:
        reader = csv.DictReader(fi)
        writer = csv.DictWriter(fo, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if row["name"].startswith(dataset + "/"):
                row["name"] = out_dataset + row["name"][len(dataset):]
            writer.writerow(row)
    print(f"Sidecars for '{out_dataset}': {area_path.name} ({len(names_sorted)} fragments), {dst_csv.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the surface cache of a dataset.")
    parser.add_argument("--config-name", type=str, default="MOCA_main")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="Only process first N fragments (testing)")
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--shard", type=int, default=0,
                        help="Shard index in [0, --num-shards) for parallel jobs")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split fragments across N independent jobs, each writing its own shard file")
    parser.add_argument("--merge", action="store_true",
                        help="Merge shard files into the main cache file and exit (no dataset build)")
    parser.add_argument("--out-dataset", type=str, default=None,
                        help="write the cache under this dataset name (fragment names re-prefixed); also writes "
                             "the size CSV copy and the area cache for it")
    parser.add_argument("--override", action="append", default=[],
                        help="extra hydra override for the sampling knobs (repeatable), e.g. "
                             "data.surface_sharp_density_per_m2=0; stamped into the cache attrs, so "
                             "pass the same override at train/eval time")
    parser.add_argument("--stamp-splits-only", action="store_true",
                        help="Only copy the hdf5 split table into an existing cache and exit "
                             "(no rebuild; upgrades old caches for hdf5-free training)")
    args = parser.parse_args()

    hdf5_path = args.data_root / f"{args.dataset}.hdf5"
    if args.stamp_splits_only:
        out_root = args.out_root or (args.data_root / DEFAULT_CACHE_DIR)
        cache_path = out_root / f"{args.dataset}_surface_cache.h5"
        if not cache_path.exists():
            raise FileNotFoundError(f"Cache to stamp not found: {cache_path}")
        with h5py.File(cache_path, "a", libver="latest") as out:
            _stamp_split_lists(out, hdf5_path, args.dataset)
        return
    if args.merge:
        out_root = args.out_root or (args.data_root / DEFAULT_CACHE_DIR)
        main_path = _merge_shards(out_root, args.dataset, hdf5_path, args.out_dataset)
        if main_path is not None and args.out_dataset is not None:
            _write_sidecars(args.data_root, args.dataset, args.out_dataset, main_path)
        return
    if not (0 <= args.shard < args.num_shards):
        parser.error(f"--shard must be in [0, {args.num_shards})")

    global _WORKER_DATASET, _OUT_DATASET
    _OUT_DATASET = args.out_dataset
    out_dataset = args.out_dataset or args.dataset
    datasets = _build_dataset(args.config_name, str(args.data_root), args.dataset, tuple(args.override))
    # Any split works: sampling only needs fragment names, which we pass in.
    # Must be set before the Pool forks so workers inherit the built dataset.
    _WORKER_DATASET = datasets[0]
    fragments: list[str] = []
    seen: set[str] = set()
    for ds in datasets:
        for name in ds.fragments:
            name = str(name)
            if name not in seen:
                seen.add(name)
                fragments.append(name)
    if args.limit > 0:
        fragments = fragments[: args.limit]
    if args.num_shards > 1:
        fragments = fragments[args.shard :: args.num_shards]

    out_root = args.out_root or (args.data_root / DEFAULT_CACHE_DIR)
    out_root.mkdir(parents=True, exist_ok=True)
    main_path = out_root / f"{out_dataset}_surface_cache.h5"
    if args.num_shards > 1:
        shard_tag = f"shard{args.shard:02d}-of-{args.num_shards:02d}"
        out_path = out_root / f"{out_dataset}_surface_cache.{shard_tag}.h5"
    else:
        shard_tag = ""
        out_path = main_path

    # Sharded runs typically follow a partial single-file run: skip fragments
    # the main cache already has so shards only build what's missing.
    done_in_main: set[str] = set()
    if args.num_shards > 1 and main_path.exists():
        try:
            with h5py.File(main_path, "r", libver="latest", swmr=True) as prev:
                done_in_main = set(_iter_fragment_paths(prev))
        except OSError as exc:
            raise OSError(
                f"Existing main cache {main_path} is unreadable ({exc}) — likely "
                f"corrupted by a hard kill mid-write. Move it aside and rerun."
            ) from exc

    knob_attrs = datasets[0]._surface_cache_attrs()
    with h5py.File(out_path, "a", libver="latest") as out:
        for key, value in knob_attrs.items():
            out.attrs[key] = float(value)
        # A group without 'points' is a torn leftover from a hard kill: rebuild it.
        todo = [f for f in fragments
                if _out_name(f) not in done_in_main and not (_out_name(f) in out and "points" in out[_out_name(f)])]
        label = f"{out_dataset} {shard_tag}" if shard_tag else out_dataset
        area_rows: dict[str, tuple[np.ndarray, float]] = {}
        print(f"{label}: {len(fragments)} fragments, {len(todo)} to build -> {out_path}")

        failed_suffix = f"_{shard_tag}" if shard_tag else ""
        failed_path = out_root / f"{out_dataset}_failed_fragments{failed_suffix}.txt"
        start = time.time()
        done = 0
        failed = 0
        ctx = mp.get_context("fork")
        # No maxtasksperchild: recycling forks replacement workers from the
        # parent mid-run, usually while the main thread holds the HDF5 lock
        # inside a write — the child inherits the held lock and deadlocks on
        # its first h5 read, permanently eating a pool slot. If worker memory
        # creeps up, restart the script instead (it resumes where it left off).
        with ctx.Pool(processes=args.workers, initializer=_worker_init) as pool:
            for result in pool.imap_unordered(_process_fragment, todo, chunksize=8):
                done += 1
                if "error" in result:
                    failed += 1
                    with open(failed_path, "a") as fh:
                        fh.write(f"{result['name']}\n{result['error']}\n")
                    print(f"\nFAILED {result['name']} (logged to {failed_path})", flush=True)
                else:
                    if result["name"] in out:
                        del out[result["name"]]  # torn leftover from a hard kill
                    g = out.create_group(result["name"])
                    g.create_dataset("points", data=result["points"])
                    g.create_dataset("normals", data=result["normals"])
                    g.create_dataset("sharp", data=result["sharp"])
                    g.create_dataset("points_per_part", data=result["points_per_part"])
                    g.create_dataset("part_areas_m2", data=result["part_areas_m2"])
                    g.attrs["rws_built"] = float(result["rws_built"])
                    g.attrs["total_parts"] = int(result["total_parts"])
                    area_rows[result["name"]] = (result["part_areas_raw"], float(result["extent_raw"]))
                # Persist metadata periodically so a hard kill (OOM, time limit)
                # loses at most the last flush interval instead of every group.
                if done % 1000 == 0:
                    out.flush()
                if done % 250 == 0 or done == len(todo):
                    rate = done / max(time.time() - start, 1e-6)
                    eta = (len(todo) - done) / max(rate, 1e-6)
                    print(f"\r{done}/{len(todo)} ({rate:.0f}/s, eta {eta/60:.1f} min)", end="", flush=True)
        # Shard files skip the stamp: only the merged main cache the dataloader
        # reads carries the split table (written by --merge).
        if args.num_shards == 1:
            print()
            _stamp_split_lists(out, hdf5_path, args.dataset, args.out_dataset)
    if args.out_dataset is not None and args.num_shards == 1:
        _write_sidecars(args.data_root, args.dataset, args.out_dataset, out_path)
    if failed:
        print(f"\n{failed} fragments failed; names + tracebacks in {failed_path}. "
              f"Rerun to retry them (consider fewer --workers).")
    print(f"\nDone: {out_path}")


if __name__ == "__main__":
    main()
