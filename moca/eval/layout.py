"""Stand assembled objects on a floor and spread them out, for visualisation.

MOCA assembles every object of a collection on one spot (all objects superimposed
at the origin) and returns a group label per fragment. This post-process separates
the predicted groups for display, from the predicted geometry alone:

  * up: with ``keep_pose=True`` the model's orientation is kept (MOCA already places
    objects in a resting pose); otherwise each group is laid on its most stable
    resting face (``moca.data.stable_poses``), y up;
  * place: each group is dropped onto the floor (lowest point at y = 0) and the groups
    are packed around the largest one, every pair spaced by its own two footprints.

No ground truth enters. Rotations follow the ``points @ R.T + t`` convention.
"""

from __future__ import annotations

import numpy as np

from moca.data.stable_poses import area_weighted_centroid, rotation_to_floor, stable_poses


def pack_footprints(diameters: np.ndarray, *, min_spacing: float, spacing_factor: float) -> np.ndarray:
    """Floor positions ``(C, 2)`` for discs of the given diameters, packed compactly.

    Two objects are kept ``spacing_factor`` times the sum of their footprint radii apart
    (centre to centre), and at least ``min_spacing``, so a large object does not push
    small ones away from each other. The largest object is placed first; every further
    one takes the free spot next to a placed object that is closest to their middle.
    Deterministic; the layout is centred on the origin."""
    radii = 0.5 * np.asarray(diameters, dtype=np.float64)
    count = int(radii.shape[0])
    centers = np.zeros((count, 2))
    if count <= 1:
        return centers
    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    placed: list[int] = []
    for i in np.argsort(-radii, kind="stable"):
        if placed:
            done = centers[placed]
            need = np.maximum(float(min_spacing), float(spacing_factor) * (radii[i] + radii[placed]))
            candidates = (done[:, None, :] + need[:, None, None] * ring[None]).reshape(-1, 2)
            free = (np.linalg.norm(candidates[:, None, :] - done[None], axis=2) >= need[None] - 1e-9).all(axis=1)
            middle = done.mean(axis=0)
            if free.any():
                candidates = candidates[free]
                centers[i] = candidates[np.argmin(np.linalg.norm(candidates - middle, axis=1))]
            else:   # no spot on the rings: beside everything placed so far
                centers[i] = [float((done[:, 0] + need).max()), middle[1]]
        placed.append(int(i))
    lo, hi = (centers - radii[:, None]).min(axis=0), (centers + radii[:, None]).max(axis=0)
    return centers - 0.5 * (lo + hi)


def ground_and_layout(
    part_points: list[np.ndarray],
    labels: np.ndarray,
    *,
    units_per_meter: float = 1.0,
    min_spacing_m: float = 0.20,
    spacing_factor: float = 1.5,
    max_hull_points: int = 5000,
    seed: int = 0,
    keep_pose: bool = False,
    part_sharp_flags: list[np.ndarray] | None = None,
    part_areas: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-object rigid transforms that ground and lay out an assembled scene.

    Args:
        part_points: per-part clouds as assembled by the model, ``(n_i, 3)`` each.
        labels: ``(P,)`` object label of every part, contiguous from 0.
        part_sharp_flags: per-part ``(n_i,)`` sharp-edge flags of ``part_points`` and
            part_areas: ``(P,)`` surface areas; given together, the resting face is
            ranked with the area-weighted centre of mass the training target uses.
        units_per_meter: coordinate units per metre (1 / coord_unscale for scene units).
        min_spacing_m: smallest centre distance between two objects, in metres.
        spacing_factor: centre distance of two objects as a multiple of the sum of their
            footprint radii (1.0 = the footprint circles touch).
        keep_pose: the objects already stand in a resting pose: keep their orientation,
            only drop each onto the floor and spread them out.

    Returns:
        ``(G_R (C, 3, 3), G_t (C, 3))`` indexed by label: ``x_scene = x @ G_R[c].T + G_t[c]``.
    """
    labels = np.asarray(labels, dtype=np.int64)
    num_objects = int(labels.max()) + 1 if labels.size else 0
    rng = np.random.default_rng(seed)
    G_R = np.tile(np.eye(3), (num_objects, 1, 1))
    G_t = np.zeros((num_objects, 3))
    diameters = np.zeros(num_objects)
    for c in range(num_objects):
        members = np.flatnonzero(labels == c)
        if members.size == 0:
            continue
        points = np.concatenate([np.asarray(part_points[i], dtype=np.float64) for i in members], axis=0)
        if not keep_pose:
            center_of_mass = None
            if part_sharp_flags is not None and part_areas is not None:
                # Same centre of mass as the training target (stable_poses.center_of_mass=
                # area_weighted_uniform): the sharp-edge samples would skew the centroid.
                center_of_mass = area_weighted_centroid(
                    points,
                    np.concatenate([np.asarray(part_sharp_flags[i]).reshape(-1) for i in members]),
                    np.asarray([int(np.asarray(part_points[i]).shape[0]) for i in members]),
                    np.asarray([float(part_areas[i]) for i in members]),
                )
            downs, _ = stable_poses(points, center_of_mass=center_of_mass, max_hull_points=max_hull_points, rng=rng)
            if int(downs.shape[0]) > 0:
                G_R[c] = rotation_to_floor(downs[0])     # most stable face; else keep the model's frame
        stood = points @ G_R[c].T
        lo, hi = stood.min(axis=0), stood.max(axis=0)
        # footprint centre on the origin, lowest point on the floor
        G_t[c] = -np.array([0.5 * (lo[0] + hi[0]), lo[1], 0.5 * (lo[2] + hi[2])])
        diameters[c] = float(np.hypot(hi[0] - lo[0], hi[2] - lo[2]))
    if num_objects > 1:
        centers = pack_footprints(diameters, min_spacing=float(min_spacing_m) * float(units_per_meter),
                                  spacing_factor=float(spacing_factor))
        G_t[:, 0] += centers[:, 0]
        G_t[:, 2] += centers[:, 1]
    return G_R.astype(np.float32), G_t.astype(np.float32)
