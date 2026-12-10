"""PLY export of a collection: the input, the prediction and the ground truth.

All files hold the same surface samples in metres with one colour per fragment, so a
fragment can be followed across the three files.

  input.ply          the fragments as given: centred, randomly rotated, superimposed
  prediction.ply     predicted poses; the predicted groups are spread on a floor
  ground_truth.ply   ground-truth poses; the true objects are spread on a floor
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .layout import ground_and_layout


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Binary PLY with per-vertex RGB (x y z r g b)."""
    pts = np.asarray(points, dtype=np.float32)
    col = np.asarray(colors, dtype=np.uint8)
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec = np.empty(pts.shape[0], dtype=dtype)
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {pts.shape[0]}",
              "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue", "end_header"]
    with path.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        handle.write(rec.tobytes())


def fragment_colors(n: int) -> np.ndarray:
    """n visually distinct RGB colours (golden-ratio hue steps)."""
    import colorsys

    return np.asarray([[int(255 * c) for c in colorsys.hsv_to_rgb((0.11 + 0.618034 * i) % 1.0, 0.65, 0.95)]
                       for i in range(n)], dtype=np.uint8)


def _spread(placed: list[np.ndarray], labels: np.ndarray, units_per_meter: float) -> list[np.ndarray]:
    """Drop every group onto the floor and spread the groups out (orientation kept)."""
    _, labels = np.unique(np.asarray(labels), return_inverse=True)     # contiguous from 0
    G_R, G_t = ground_and_layout(placed, labels, units_per_meter=units_per_meter, keep_pose=True)
    return [p @ G_R[labels[i]].T + G_t[labels[i]] for i, p in enumerate(placed)]


def export_collection(out_dir: Path, scene, res: dict) -> None:
    """`scene`: moca.eval.benchmark.Scene; `res`: its entry in the results of a row."""
    out_dir.mkdir(parents=True, exist_ok=True)
    u = scene.coord_unscale                                             # metres per collection unit
    colors = fragment_colors(scene.n_parts)
    rgb = np.concatenate([np.tile(colors[i], (scene.surf[i].shape[0], 1)) for i in range(scene.n_parts)])
    R, t = res["R_raw"], res["t_raw"]
    predicted = [scene.surf[i] @ R[i].T + t[i] for i in range(scene.n_parts)]
    write_ply(out_dir / "input.ply", np.concatenate(scene.surf) * u, rgb)
    write_ply(out_dir / "prediction.ply",
              np.concatenate(_spread(predicted, np.asarray(res["labels"]), 1.0 / u)) * u, rgb)
    write_ply(out_dir / "ground_truth.ply",
              np.concatenate(_spread(scene.surf_gt, scene.obj_labels, 1.0 / u)) * u, rgb)
