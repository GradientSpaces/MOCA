"""Precompute per-fragment raw mesh surface areas for token-budget batching (the area cache).

The point-budget batch sampler needs every sample's token count before any sample
is loaded. Token counts are area-proportional, so this script scans
a dataset's meshes once and stores per-part surface areas in *raw mesh units*
plus each fragment's observable extent. The datamodule converts these to m² at
sampler-build time using the current real-world CSV and density knobs, so the
cache never needs rebuilding when those settings change.

Usage:
    python scripts/build_hunyuan_area_cache.py \
        --data-root <data_root> --dataset gso

Output: {data_root}/hunyuan_area_cache/{dataset}_part_areas.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moca.data.dataset import (  # noqa: E402
    _get_fragment_part_group,
    _load_mesh_from_h5,
    _numeric_key,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build hunyuan area cache for point budgeting.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name, e.g. gso")
    parser.add_argument("--splits", type=str, default="train,val")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    h5_path = args.data_root / f"{args.dataset}.hdf5"
    if not h5_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {h5_path}")
    out_dir = args.data_root / "hunyuan_area_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset}_part_areas.npz"

    fragments: list[str] = []
    seen: set[str] = set()
    with h5py.File(h5_path, "r", libver="latest", swmr=True) as f:
        for split in args.splits.split(","):
            names = f["data_split"][args.dataset][split.strip()][:]
            for raw in names:
                name = raw.decode() if isinstance(raw, bytes) else str(raw)
                if name not in seen:
                    seen.add(name)
                    fragments.append(name)

        areas_list: list[np.ndarray] = []
        extents: list[float] = []
        start = time.time()
        for i, name in enumerate(fragments):
            group = _get_fragment_part_group(f[name])
            part_names = sorted(group.keys(), key=_numeric_key)
            part_areas = []
            lo = np.full(3, np.inf)
            hi = np.full(3, -np.inf)
            for part in part_names:
                mesh = _load_mesh_from_h5(group, part)
                part_areas.append(float(mesh.area))
                verts = np.asarray(mesh.vertices)
                if len(verts):
                    lo = np.minimum(lo, verts.min(axis=0))
                    hi = np.maximum(hi, verts.max(axis=0))
            areas_list.append(np.asarray(part_areas, dtype=np.float64))
            extents.append(float(np.max(hi - lo)) if np.isfinite(lo).all() else 0.0)
            if (i + 1) % 500 == 0 or i + 1 == len(fragments):
                rate = (i + 1) / max(time.time() - start, 1e-6)
                eta = (len(fragments) - i - 1) / max(rate, 1e-6)
                print(f"\r{i + 1}/{len(fragments)} fragments ({rate:.0f}/s, eta {eta/60:.1f} min)",
                      end="", flush=True)
    print()

    np.savez_compressed(
        out_path,
        fragments=np.asarray(fragments, dtype=object),
        areas=np.asarray(areas_list, dtype=object),
        extents=np.asarray(extents, dtype=np.float64),
    )
    print(f"Wrote {len(fragments)} fragments to {out_path}")


if __name__ == "__main__":
    main()
