"""Run MOCA on a folder of fragment meshes.

The folder holds one mesh file per fragment (PLY, OBJ, STL, GLB or OFF), in any pose and
any order. Nothing else is needed: no object count, no grouping, no reference pose.
MOCA returns the grouping of the fragments into objects and a rigid pose for every
fragment.

    python demo.py --input examples/collection_1 --output output/demo_1

Output folder:

    result.json          for every fragment: its group and its pose
    input.glb            the fragments as given
    output.glb           the fragments at their predicted poses (all objects on one spot)
    output_spread.glb    the same, with the predicted objects moved apart on a floor
    preview.png          the three GLB scenes rendered side by side

The GLB files are in metres, y up. Every fragment has its own colour, the same in all
files and the same as in the figures of the paper; the predicted grouping is what
output_spread.glb shows and what result.json lists. A pose (R, t) in result.json maps a
vertex v of the input mesh to v @ R.T + t.

Meshes must be in metres; use --unit-scale otherwise (for example 0.001 for
millimetres). MOCA was trained on objects between a few centimetres and about one metre.
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import json
import logging
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh

from moca.eval import benchmark as B
from moca.eval.layout import ground_and_layout
from moca.eval.render import write_preview
from moca.utils.checkpoint import download_moca_checkpoint

REPO_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("Demo")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MESH_SUFFIXES = {".ply", ".obj", ".stl", ".glb", ".off"}
DATASET = "demo"                       # name of the temporary one-collection dataset
PILE = f"{DATASET}/pile/fractured_0"   # its only entry: all fragments of the folder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="folder with one mesh file per fragment")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--unit-scale", type=float, default=1.0, help="factor from mesh units to metres")
    p.add_argument("--seed", type=int, default=0, help="seed of the sampling noise")
    p.add_argument("--ckpt", type=Path, default=None,
                   help="MOCA checkpoint (default: the released checkpoint, downloaded to ./weights)")
    p.add_argument("--config-name", type=str, default="MOCA_main")
    p.add_argument("--config-dir", type=Path, default=REPO_ROOT / "config")
    p.add_argument("--hunyuan-root", type=str, default=str(REPO_ROOT / "third_party" / "Hunyuan3D-2"),
                   help="clone of the Hunyuan3D-2 repository (provides the frozen ShapeVAE)")
    p.add_argument("--hunyuan-vae", type=str, default=None,
                   help="ShapeVAE weights (default: <hunyuan-root>/weights/hunyuan3d-vae-v2-0-withencoder/model.fp16.safetensors)")
    p.add_argument("--sampling-steps", type=int, default=50, help="Euler steps")
    p.add_argument("--group-threshold", type=float, default=B.GROUP_THRESHOLD,
                   help="same-object probability at which the average-linkage clustering is cut")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


# --------------------------------------------------------------------------- input

def load_fragments(folder: Path, unit_scale: float) -> list[tuple[str, trimesh.Trimesh]]:
    """One triangle mesh per file, in metres, sorted by file name."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in MESH_SUFFIXES)
    if len(files) < 2:
        raise SystemExit(f"{folder} holds {len(files)} mesh files; MOCA needs at least two fragments")
    fragments = []
    for path in files:
        mesh = trimesh.load(str(path), force="mesh", process=False)
        if len(mesh.faces) == 0:
            raise SystemExit(f"{path.name} has no faces; fragments must be surface meshes")
        mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices, dtype=np.float64) * float(unit_scale),
                               faces=np.asarray(mesh.faces, dtype=np.int64), process=False)
        fragments.append((path.name, mesh))
    return fragments


def write_dataset(root: Path, fragments: list[tuple[str, trimesh.Trimesh]]) -> list[np.ndarray]:
    """The fragments as a one-entry dataset in the layout of dataset_process/README.md.
    Returns the centre that was subtracted from every fragment.

    The data pipeline starts from fractured objects, so the whole folder is stored as
    one entry. Every fragment is moved to the origin first: its position carries no
    information for the model (the loader centres and randomly rotates each fragment
    before it is encoded), and the surface cache stores points in half precision, which
    is only fine close to the origin."""
    centres = [0.5 * (np.asarray(m.vertices).min(axis=0) + np.asarray(m.vertices).max(axis=0)) for _, m in fragments]
    centred = [np.asarray(m.vertices, dtype=np.float64) - c for (_, m), c in zip(fragments, centres)]
    with h5py.File(root / f"{DATASET}.hdf5", "w") as f:
        split = f.create_group("data_split").create_group(DATASET)
        for name in ("train", "val"):
            split.create_dataset(name, data=[PILE.encode("utf-8")])
        group = f.create_group(PILE)
        for i, (_, mesh) in enumerate(fragments):
            part = group.create_group(str(i))
            part.create_dataset("vertices", data=centred[i].astype(np.float32))
            part.create_dataset("faces", data=np.asarray(mesh.faces, dtype=np.int64))
    # Metric size of the entry = its extent, so that the pipeline's scale factor is 1.
    verts = np.concatenate(centred, axis=0)
    extent = float(np.max(verts.max(axis=0) - verts.min(axis=0)))
    with open(root / f"{DATASET}_real_world_sizes.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "object_longest_dim_m"])
        writer.writerow([PILE, repr(extent)])
    return centres


def build_caches(root: Path, config_name: str) -> None:
    """Fragment areas and surface samples, with the builders used for the benchmark."""
    for script, extra in (("build_hunyuan_area_cache.py", []),
                          ("build_surface_cache.py", ["--workers", "1", "--config-name", config_name])):
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / script), "--data-root", str(root), "--dataset", DATASET] + extra
        done = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"{script} failed:\n{done.stdout[-2000:]}\n{done.stderr[-4000:]}")


# --------------------------------------------------------------------------- poses

def similarity_fit(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Least-squares s, R, t with dst ~ s * src @ R.T + t (Umeyama), and the RMS residual."""
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / src.shape[0])
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / (xs ** 2).sum() * src.shape[0])
    t = mu_d - s * mu_s @ R.T
    rms = float(np.sqrt((((s * src @ R.T + t) - dst) ** 2).sum(axis=1).mean()))
    return s, R, t, rms


def mesh_to_input_frame(root: Path, scene: B.Scene, centres: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per fragment, (R, t) with x_input_metres = v_mesh @ R.T + t, for the mesh as given.

    The cached surface samples are points on the mesh in mesh coordinates; the loader
    hands the same rows to the model after centring and rotating the fragment. Fitting
    one onto the other gives the transform exactly, whatever the loader did."""
    counts = scene.surf_counts
    offs = np.concatenate([[0], np.cumsum(counts)])
    u = scene.coord_unscale
    out = []
    with h5py.File(root / "surface_cache" / f"{DATASET}_surface_cache.h5", "r") as f:
        group = f[PILE]
        cached = np.asarray(group["points"][:], dtype=np.float64)
        cached_counts = np.asarray(group["points_per_part"][:], dtype=np.int64)
    if cached_counts.tolist() != counts.tolist():
        raise RuntimeError("the loader reordered or dropped fragments")
    for i in range(scene.n_parts):
        src = cached[offs[i]:offs[i + 1]]
        dst = scene.surf[i].astype(np.float64) * u          # the frame the predicted pose applies to
        s, R, t, rms = similarity_fit(src, dst)
        extent = float(np.max(src.max(axis=0) - src.min(axis=0)))
        if abs(s - 1.0) > 5e-3 or rms > 2e-3 * max(extent, 1e-6):
            raise RuntimeError(f"fragment {i}: mesh and model input do not correspond (scale {s:.4f}, residual {rms:.2e} m)")
        out.append((R, t - R @ centres[i]))                 # the cache holds v_mesh - centre
    return out


# --------------------------------------------------------------------------- output

# Kelly's colours of maximum contrast (without white, black and the greys), the fragment
# colours of the figures in the paper.
FRAGMENT_PALETTE = ["#F3C300", "#875692", "#F38400", "#A1CAF1", "#BE0032", "#008856", "#E68FAC", "#0067A5",
                    "#F99379", "#604E97", "#F6A600", "#B3446C", "#DCD300", "#882D17", "#8DB600", "#E25822",
                    "#2B3D26", "#C2B280", "#654522", "#848482"]


def fragment_colors(areas: list[float]) -> np.ndarray:
    """One sRGB colour per fragment, ``(P, 3)`` uint8, by the rule of the paper's figures:
    the palette is handed out by decreasing surface area, so the largest fragments
    contrast most; beyond the palette, hues follow the golden angle."""
    colors = np.zeros((len(areas), 3), dtype=np.uint8)
    for rank, i in enumerate(np.argsort(-np.asarray(areas, dtype=np.float64))):
        if rank < len(FRAGMENT_PALETTE):
            colors[i] = [int(FRAGMENT_PALETTE[rank][c:c + 2], 16) for c in (1, 3, 5)]
            continue
        j = rank - len(FRAGMENT_PALETTE)
        rgb = colorsys.hls_to_rgb((j * 0.618033988749895 + 0.1) % 1.0, (0.45, 0.6, 0.72)[j % 3], (0.9, 0.6)[(j // 3) % 2])
        colors[i] = [round(c * 255) for c in rgb]
    return colors


def write_glb(path: Path, fragments, poses: list[tuple[np.ndarray, np.ndarray]], colors: np.ndarray) -> None:
    scene = trimesh.Scene()
    for (name, mesh), (R, t), rgb in zip(fragments, poses, colors):
        placed = trimesh.Trimesh(vertices=np.asarray(mesh.vertices) @ R.T + t, faces=mesh.faces, process=False)
        # glTF vertex colours are linear; the palette is sRGB.
        c = np.asarray(rgb, dtype=np.float64) / 255.0
        linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        rgba = np.append(np.round(linear * 255.0), 255).astype(np.uint8)
        placed.visual.vertex_colors = np.tile(rgba, (len(placed.vertices), 1))
        scene.add_geometry(placed, node_name=Path(name).stem, geom_name=Path(name).stem)
    scene.export(str(path))


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s] %(message)s")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", module="lightning")
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    hunyuan_vae = args.hunyuan_vae or str(
        Path(args.hunyuan_root) / "weights" / "hunyuan3d-vae-v2-0-withencoder" / "model.fp16.safetensors")

    fragments = load_fragments(args.input.expanduser().resolve(), args.unit_scale)
    n = len(fragments)
    logger.info("%d fragments from %s", n, args.input)

    with tempfile.TemporaryDirectory(prefix="moca_demo_") as tmp:
        root = Path(tmp)
        centres = write_dataset(root, fragments)
        build_caches(root, args.config_name)
        cfg = B.load_cfg(
            args.config_dir, args.config_name, data_root=str(root), dataset=DATASET, objects_per_collection=1,
            hunyuan_root=args.hunyuan_root, hunyuan_vae=hunyuan_vae, max_parts=max(100, n),
            # the given pose is not a resting pose; keep it as it is
            extra_overrides=["data.stable_poses.apply_to_val=false"],
        )
        pack = B.build_or_load_collections(cfg, root / "collections.pt", dataset=DATASET, objects_per_collection=1,
                                           num_collections=1, seed=args.seed)
        scenes = B.unpack_collections(pack)
        (key, scene), = scenes.items()
        if scene.n_parts != n:
            raise RuntimeError(f"{n} fragments given, {scene.n_parts} reached the model")
        to_input = mesh_to_input_frame(root, scene, centres)

    model = B.load_model(cfg, args.ckpt if args.ckpt is not None else download_moca_checkpoint(), device,
                         sampling_steps=args.sampling_steps)
    res = B.run_moca(model, pack, scenes, device, seed=args.seed, group_threshold=args.group_threshold)[key]
    _, labels = np.unique(np.asarray(res["labels"]), return_inverse=True)

    # Poses in metres, for the meshes as given: v @ R.T + t.
    u = scene.coord_unscale
    given = [(np.eye(3), np.zeros(3)) for _ in range(n)]
    raw = []
    for i, (R_in, t_in) in enumerate(to_input):
        R_m = res["R_raw"][i].astype(np.float64)
        raw.append((R_m @ R_in, R_m @ t_in + res["t_raw"][i].astype(np.float64) * u))
    # Move the predicted objects apart: one rigid motion per group, from the surface samples.
    placed = [(scene.surf[i] @ res["R_raw"][i].T + res["t_raw"][i]) * u for i in range(n)]
    G_R, G_t = ground_and_layout(placed, labels, units_per_meter=1.0, keep_pose=True)
    spread = [(G_R[labels[i]] @ R, G_R[labels[i]] @ t + G_t[labels[i]]) for i, (R, t) in enumerate(raw)]

    colors = fragment_colors([float(mesh.area) for _, mesh in fragments])
    write_glb(out / "input.glb", fragments, given, colors)
    write_glb(out / "output.glb", fragments, raw, colors)
    write_glb(out / "output_spread.glb", fragments, spread, colors)
    result = {
        "num_fragments": n,
        "num_objects": int(labels.max()) + 1,
        "fragments": [{
            "file": fragments[i][0],
            "group": int(labels[i]),
            "rotation": np.round(raw[i][0], 6).tolist(),
            "translation": np.round(raw[i][1], 6).tolist(),
            "rotation_spread": np.round(spread[i][0], 6).tolist(),
            "translation_spread": np.round(spread[i][1], 6).tolist(),
        } for i in range(n)],
    }
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")

    def placed_meshes(poses):
        return [np.asarray(mesh.vertices) @ R.T + t for (_, mesh), (R, t) in zip(fragments, poses)]
    faces = [np.asarray(mesh.faces) for _, mesh in fragments]
    k = result["num_objects"]
    if device.type == "cuda":
        write_preview(out / "preview.png", [
            (f"input: {n} fragments", placed_meshes(given), faces, colors),
            (f"output: {k} objects on one spot", placed_meshes(raw), faces, colors),
            (f"output_spread: the {k} objects moved apart", placed_meshes(spread), faces, colors),
        ], device)
    else:
        logger.warning("preview.png skipped: rasterising the meshes takes minutes without a GPU")
    logger.info("%d fragments -> %d objects; results in %s", n, result["num_objects"], out)


if __name__ == "__main__":
    main()
