"""Stable resting poses of an object, computed online from its point cloud.

A pose is a face of the convex hull laid flat on the floor; it is stable iff the
centre of mass projects inside the contact polygon formed by every hull vertex on
that face's plane. How far the object must be tilted before the projection leaves
the polygon is the *tip angle*, a unit-free stability margin used both to reject
knife-edge equilibria and to weight sampling.

Centre of mass is the point centroid, i.e. the exact CoM of a uniform thin shell.
Measured against the uniform-solid centroid on gso, the two disagree by ~2.6% of
the bounding-box diagonal and agree on 91% of poses above a 5 degree margin; the
shell model is the better assumption here anyway, since none of the assembled
meshes in these datasets are watertight.

Conventions: y is up. A pose is identified by its *down vector*, the object-frame
direction that faces the floor when the object rests, and is applied as
``points @ rotation.T``. Yaw about the vertical is left to the loader.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

DOWN_AXIS = np.array([0.0, -1.0, 0.0])


def rotation_to_floor(down: np.ndarray) -> np.ndarray:
    """Rotation matrix taking `down` onto -y (apply as ``points @ matrix.T``)."""
    down = np.asarray(down, dtype=np.float64)
    down = down / max(float(np.linalg.norm(down)), 1e-12)
    dot = float(np.clip(np.dot(down, DOWN_AXIS), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.eye(3)
    if dot < -1.0 + 1e-12:
        return Rotation.from_rotvec(np.array([np.pi, 0.0, 0.0])).as_matrix()
    axis = np.cross(down, DOWN_AXIS)
    axis = axis / np.linalg.norm(axis)
    return Rotation.from_rotvec(axis * np.arccos(dot)).as_matrix()


def _polygon_margin(polygon: np.ndarray, point: np.ndarray) -> float:
    """Signed distance from `point` to a convex CCW polygon; positive inside."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-12
    if not keep.any():
        return -np.inf
    outward = np.stack([edges[keep, 1], -edges[keep, 0]], axis=1) / lengths[keep, None]
    return -float(np.max(np.einsum("ij,ij->i", point - polygon[keep], outward)))


def stable_poses(
    points: np.ndarray,
    *,
    center_of_mass: np.ndarray | None = None,
    min_tip_angle_deg: float = 5.0,
    dedupe_deg: float = 5.0,
    coplanar_tol: float = 1e-3,
    max_hull_points: int = 20000,
    rng: np.random.Generator | None = None,
    drop_rolling: bool | str = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Stable resting poses of the object described by `points`.

    Returns (down_vectors (K, 3), tip_angles_deg (K,)), sorted most stable first.
    An empty result means no face survived the margin filter. With
    ``drop_rolling`` the facets of round bodies are removed first: True (or
    "graph") walks the hull face graph (rolling_faces, ~2.5x the cost), "fast"
    runs the same energy test on the candidate faces only (_rolling_by_chain,
    no measurable cost). A low-poly bottle then stands on its base instead of
    tying with the facets of its side.
    """
    points = np.asarray(points, dtype=np.float64)
    if int(points.shape[0]) < 4:
        return np.zeros((0, 3)), np.zeros((0,))

    com = points.mean(axis=0) if center_of_mass is None else np.asarray(center_of_mass, dtype=np.float64)
    hull_input = points
    if int(points.shape[0]) > int(max_hull_points):
        # The hull only needs extreme points; a subsample keeps the cost bounded
        # for dense clouds without changing which faces come out on top.
        draw = rng if rng is not None else np.random
        index = draw.choice(int(points.shape[0]), size=int(max_hull_points), replace=False)
        hull_input = points[index]

    try:
        hull = ConvexHull(hull_input)
    except Exception:  # degenerate (planar or collinear) clouds have no resting face
        return np.zeros((0, 3)), np.zeros((0,))

    vertices = hull_input[hull.vertices]
    normals = hull.equations[:, :3]
    offsets = hull.equations[:, 3]
    diagonal = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    if diagonal <= 0.0:
        return np.zeros((0, 3)), np.zeros((0,))

    # Faces that share a plane share a contact polygon, so keep one face per plane.
    plane_key = np.round(np.concatenate([normals, (offsets / diagonal)[:, None]], axis=1), 3)
    _, unique_faces = np.unique(plane_key, axis=0, return_index=True)

    # Every hull vertex sitting on a face's plane belongs to its contact polygon;
    # this subsumes coplanar-triangle merging without clustering the facets.
    distances = vertices @ normals[unique_faces].T + offsets[unique_faces][None, :]
    on_plane = np.abs(distances) <= coplanar_tol * diagonal

    face_normals = normals[unique_faces]
    com_heights = -(face_normals @ com + offsets[unique_faces])

    # In-plane basis per face, and every hull vertex projected into it. Vectorised:
    # a sampled cloud has hundreds of hull faces and almost all of them are rejected
    # by the bounding-box test below, so only the survivors reach the 2D hull.
    helper = np.where(
        np.abs(face_normals[:, :1]) < 0.9,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    axis_u = np.cross(face_normals, helper)
    axis_u /= np.linalg.norm(axis_u, axis=1, keepdims=True)
    axis_v = np.cross(face_normals, axis_u)
    projected_u = vertices @ axis_u.T
    projected_v = vertices @ axis_v.T
    com_u = axis_u @ com
    com_v = axis_v @ com

    support_counts = on_plane.sum(axis=0)
    masked_u = np.where(on_plane, projected_u, np.inf)
    masked_v = np.where(on_plane, projected_v, np.inf)
    candidates = (
        (com_heights > 1e-9)
        & (support_counts >= 3)
        & (com_u >= masked_u.min(axis=0))
        & (com_u <= np.where(on_plane, projected_u, -np.inf).max(axis=0))
        & (com_v >= masked_v.min(axis=0))
        & (com_v <= np.where(on_plane, projected_v, -np.inf).max(axis=0))
    )

    down_vectors: list[np.ndarray] = []
    tip_angles: list[float] = []
    for column in np.flatnonzero(candidates):
        support = on_plane[:, column]
        flat = np.stack([projected_u[support, column], projected_v[support, column]], axis=1)
        com_flat = np.array([float(com_u[column]), float(com_v[column])])
        try:
            polygon = flat[ConvexHull(flat).vertices]
        except Exception:
            continue
        margin = _polygon_margin(polygon, com_flat)
        if margin <= 0.0:
            continue
        tip_angle = float(np.rad2deg(np.arctan2(margin, float(com_heights[column]))))
        if tip_angle < float(min_tip_angle_deg):
            continue
        normal = face_normals[column]
        down_vectors.append(normal / np.linalg.norm(normal))
        tip_angles.append(tip_angle)

    if not down_vectors:
        return np.zeros((0, 3)), np.zeros((0,))

    down = np.stack(down_vectors)
    tips = np.asarray(tip_angles)
    if drop_rolling == "fast":
        keep_mask = ~_rolling_by_chain(hull_input, com, down)
        down, tips = down[keep_mask], tips[keep_mask]
        if int(down.shape[0]) == 0:
            return np.zeros((0, 3)), np.zeros((0,))
    elif drop_rolling:
        rolling = rolling_faces(hull_input, com, coplanar_tol=coplanar_tol, query_normals=down)
        if rolling is not None:
            is_rolling, roll_normals = rolling
            if is_rolling.any():
                nearest = np.argmax(down @ roll_normals.T, axis=1)   # same face, by normal
                keep_mask = ~is_rolling[nearest]
                down, tips = down[keep_mask], tips[keep_mask]
                if int(down.shape[0]) == 0:
                    return np.zeros((0, 3)), np.zeros((0,))
    order = np.argsort(-tips)
    down, tips = down[order], tips[order]

    # Symmetric objects produce many clones of the same placement.
    cos_tol = np.cos(np.deg2rad(dedupe_deg))
    keep: list[int] = []
    for i in range(len(down)):
        if all(float(np.dot(down[i], down[j])) <= cos_tol for j in keep):
            keep.append(i)
    return down[keep], tips[keep]


def _rolling_by_chain(
    points: np.ndarray,
    center_of_mass: np.ndarray,
    down: np.ndarray,
    *,
    neighbour_deg: float = 30.0,
    energy_tol: float = 0.02,
    span_deg: float = 20.0,
) -> np.ndarray:
    """Candidate faces that sit on a round body, judged on the candidate list alone.

    Resting on a face puts the centre of mass at a height; rolling onto a
    neighbouring face passes over their shared edge, i.e. rests on the midpoint
    direction. From each face, flood to candidates within ``neighbour_deg`` whose
    own height and the pass height both stay within ``energy_tol`` of the SEED
    face's height (seed-relative, so a chain cannot creep across a domed base in
    small steps). A patch spanning more than ``span_deg`` of direction is a round
    body: the object rolls there instead of resting. Returns a (K,) bool mask.
    Same criterion as rolling_faces, without the hull face graph.
    """
    n = int(down.shape[0])
    if n < 3:
        return np.zeros(n, dtype=bool)
    com = np.asarray(center_of_mass, dtype=np.float64)

    def height(direction: np.ndarray) -> float:
        return float((points @ direction).max() - com @ direction)

    heights = np.array([height(d) for d in down])
    angles = np.degrees(np.arccos(np.clip(down @ down.T, -1.0, 1.0)))
    near = angles < float(neighbour_deg)
    rolling = np.zeros(n, dtype=bool)
    pass_cache: dict[tuple[int, int], float] = {}

    def pass_height(i: int, j: int) -> float:
        key = (min(i, j), max(i, j))
        if key not in pass_cache:
            mid = down[i] + down[j]
            pass_cache[key] = height(mid / np.linalg.norm(mid))
        return pass_cache[key]

    for seed in range(n):
        high = (1.0 + float(energy_tol)) * heights[seed]
        low = (1.0 - float(energy_tol)) * heights[seed]
        patch = {seed}
        stack = [seed]
        while stack and not rolling[seed]:
            k = stack.pop()
            for j in np.flatnonzero(near[k]):
                if j in patch or not (low <= heights[j] <= high) or pass_height(k, j) > high:
                    continue
                patch.add(j)
                stack.append(j)
                if angles[seed, j] > float(span_deg):
                    rolling[seed] = True
                    break
    return rolling


def _ranked_poses(points, ranking, *, center_of_mass, min_tip_angle_deg, max_hull_points, rng,
                  coplanar_tol=1e-3):
    """Resting poses by the chosen ranking: 'tip' (per-face tip angle) or 'barrier'
    (energy basins, stable_poses_energy); both return (downs, degrees) best first.
    ``coplanar_tol`` (fraction of the bounding-box diagonal) decides how far off a
    face's plane a hull point may sit and still count as floor contact."""
    if ranking == "tip":
        return stable_poses(points, center_of_mass=center_of_mass, min_tip_angle_deg=min_tip_angle_deg,
                            max_hull_points=max_hull_points, rng=rng, coplanar_tol=coplanar_tol)
    if ranking == "tip_norolling":
        return stable_poses(points, center_of_mass=center_of_mass, min_tip_angle_deg=min_tip_angle_deg,
                            max_hull_points=max_hull_points, rng=rng, drop_rolling=True, coplanar_tol=coplanar_tol)
    if ranking == "tip_norolling_fast":
        return stable_poses(points, center_of_mass=center_of_mass, min_tip_angle_deg=min_tip_angle_deg,
                            max_hull_points=max_hull_points, rng=rng, drop_rolling="fast", coplanar_tol=coplanar_tol)
    if ranking == "barrier":
        return stable_poses_energy(points, center_of_mass=center_of_mass, min_barrier_deg=min_tip_angle_deg,
                                   max_hull_points=max_hull_points, rng=rng, coplanar_tol=coplanar_tol)
    raise ValueError(f"ranking must be 'tip', 'tip_norolling', 'tip_norolling_fast' or 'barrier', got {ranking!r}.")


def sample_pose_rotation(
    points: np.ndarray,
    *,
    min_tip_angle_deg: float = 5.0,
    temperature: float = 1.0,
    canonical_prob: float = 0.3,
    max_poses: int = 8,
    max_hull_points: int = 20000,
    rng: np.random.Generator | None = None,
    center_of_mass: np.ndarray | None = None,
    ranking: str = "tip",
    coplanar_tol: float = 1e-3,
) -> np.ndarray | None:
    """Draw one resting placement for an object already standing in its canonical pose.

    Returns the rotation to apply (``points @ matrix.T``), or None to keep the
    canonical pose. Poses within 5 degrees of canonical are excluded from the
    alternatives so `canonical_prob` alone controls how often it is kept. With
    ``canonical_prob=0`` the canonical orientation has no special status — it is
    never kept outright, so its face stays in the pool and can be sampled on its
    geometric merits like any other.
    """
    draw = rng if rng is not None else np.random
    if float(canonical_prob) >= 1.0 or draw.random() < float(canonical_prob):
        return None

    down, tips = _ranked_poses(
        points, ranking, center_of_mass=center_of_mass, min_tip_angle_deg=min_tip_angle_deg,
        max_hull_points=max_hull_points, rng=rng, coplanar_tol=coplanar_tol,
    )
    if len(down) == 0:
        return None
    if float(canonical_prob) > 0.0:
        alternative = down @ DOWN_AXIS <= np.cos(np.deg2rad(5.0))
        down, tips = down[alternative], tips[alternative]
    down, tips = down[: int(max_poses)], tips[: int(max_poses)]
    if len(down) == 0:
        return None

    temperature = max(float(temperature), 1e-3)
    weights = np.power(tips, 1.0 / temperature)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        weights = np.ones_like(tips)
        total = float(weights.sum())
    index = int(draw.choice(len(down), p=weights / total))
    return rotation_to_floor(down[index])


def area_weighted_centroid(
    points: np.ndarray,
    sharp_flags: np.ndarray | None,
    counts_per_part: np.ndarray,
    areas_per_part: np.ndarray,
) -> np.ndarray:
    """Thin-shell centre of mass estimated from a mixed surface stream.

    The surface stream carries two kinds of samples per part: uniform ones,
    drawn in proportion to area, and sharp-edge ones, drawn along creases. The
    plain centroid of the whole stream is pulled toward rims, caps and handles,
    where the sharp samples pile up, and that moves the resting-face ranking for a
    third of the objects. This weights each part's uniform samples by
    ``area_p / n_uniform_p`` so every part contributes in proportion to its area,
    which is the centroid of a uniform shell. Parts without uniform samples fall
    back to all their samples; if nothing carries weight, the plain centroid.
    """
    points = np.asarray(points, dtype=np.float64)
    counts = np.asarray(counts_per_part, dtype=np.int64).reshape(-1)
    areas = np.asarray(areas_per_part, dtype=np.float64).reshape(-1)[: counts.shape[0]]
    if int(points.shape[0]) == 0:
        return np.zeros(3)
    uniform = (
        np.ones(int(points.shape[0]), dtype=bool)
        if sharp_flags is None
        else np.asarray(sharp_flags).reshape(-1)[: int(points.shape[0])] < 0.5
    )
    weights = np.zeros(int(points.shape[0]), dtype=np.float64)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    for part, (st, ed) in enumerate(zip(offsets[:-1], offsets[1:])):
        st, ed = int(st), int(min(ed, points.shape[0]))
        if ed <= st:
            continue
        area = float(areas[part]) if part < areas.shape[0] and np.isfinite(areas[part]) else 0.0
        if area <= 0.0:
            continue
        sel = uniform[st:ed]
        if not sel.any():
            sel = np.ones(ed - st, dtype=bool)
        weights[st:ed][sel] = area / float(sel.sum())
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return points.mean(axis=0)
    return (points * weights[:, None]).sum(axis=0) / total


def most_stable_pose(
    points: np.ndarray,
    *,
    center_of_mass: np.ndarray | None = None,
    min_tip_angle_deg: float = 5.0,
    alternative_tol_deg: float = 3.0,
    max_poses: int = 8,
    max_hull_points: int = 20000,
    rng: np.random.Generator | None = None,
    ranking: str = "tip",
    coplanar_tol: float = 1e-3,
    alternative_min_tip_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The object's most stable resting face, plus the faces that nearly tie with it.

    Returns ``(down_vectors (K, 3), tip_angles (K,))`` sorted most stable first:
    index 0 is the pose to use as the target, the rest are the alternatives whose
    tip angle is within ``alternative_tol_deg`` of the best, or, with
    ``alternative_min_tip_deg`` set, at least that large (at most ``max_poses`` in
    total). Returns None when no resting face survives the margin filter, in
    which case the caller keeps the object as it is.

    A fixed count of alternatives would hand every object a second correct
    answer, including a bottle lying on its side. A tolerance only admits faces
    the physics itself cannot separate, which on the everyday set is mostly the
    flip pairs of mirrors, plates and rim/foot ties of vessels. The absolute
    threshold admits every face that is solid on its own (a bowl either way up,
    a mirror flat or on its base) while a slim bottle, whose best face is well
    below it, keeps its single target.
    """
    down, tips = _ranked_poses(
        points, ranking, center_of_mass=center_of_mass, min_tip_angle_deg=min_tip_angle_deg,
        max_hull_points=max_hull_points, rng=rng, coplanar_tol=coplanar_tol,
    )
    if len(down) == 0:
        return None
    keep = tips >= tips[0] - float(alternative_tol_deg)
    if alternative_min_tip_deg is not None:
        keep |= tips >= float(alternative_min_tip_deg)
    keep[0] = True
    down, tips = down[keep][: int(max_poses)], tips[keep][: int(max_poses)]
    return down, tips


# --------------------------------------------------------------------------- energy basins

def _hull_face_graph(points: np.ndarray, coplanar_tol: float):
    """Merged planar faces of the convex hull and their edge adjacency.

    Returns (face_normals (G,3) outward unit, face_offsets (G,), hull_vertices (V,3),
    on_plane (V,G) bool, edges dict {(g,h): (p0, direction)} for faces sharing a hull edge).
    """
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    normals = hull.equations[:, :3]
    offsets = hull.equations[:, 3]
    diagonal = float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)))
    plane_key = np.round(np.concatenate([normals, (offsets / diagonal)[:, None]], axis=1), 3)
    _, representative, group = np.unique(plane_key, axis=0, return_index=True, return_inverse=True)
    group = group.reshape(-1)
    face_normals = normals[representative]
    face_normals = face_normals / np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_offsets = offsets[representative]
    distances = vertices @ face_normals.T + face_offsets[None, :]
    on_plane = np.abs(distances) <= coplanar_tol * diagonal
    edges: dict = {}
    simplices = hull.simplices
    for s_idx, nbrs in enumerate(hull.neighbors):
        g = int(group[s_idx])
        for t_idx in nbrs:
            if t_idx < 0:
                continue
            h = int(group[t_idx])
            if h == g:
                continue
            key = (g, h) if g < h else (h, g)
            if key in edges:
                continue
            shared = np.intersect1d(simplices[s_idx], simplices[t_idx])
            if shared.shape[0] < 2:
                continue
            p0, p1 = points[shared[0]], points[shared[1]]
            direction = p1 - p0
            length = float(np.linalg.norm(direction))
            if length <= 1e-12:
                continue
            edges[key] = (p0, direction / length)
    return face_normals, face_offsets, vertices, on_plane, edges, diagonal


def rolling_faces(
    points: np.ndarray,
    center_of_mass: np.ndarray,
    *,
    flat_tol: float = 0.02,
    flat_span_deg: float = 20.0,
    coplanar_tol: float = 1e-3,
    query_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Hull faces that belong to a rolling surface, with the face normals.

    A face whose neighbours within ``flat_tol`` (relative) of its own energy, over
    passes within the same tolerance, spread more than ``flat_span_deg`` in normal
    direction sits on a round body: resting there is neutral and the object rolls.
    A regular n-gon prism climbs 1 - cos(pi/n) of its energy between facets, so
    flat_tol = 0.02 reads more than ~16 facets per revolution as round; coarser
    polygons (an octagonal bottle) keep their facets. Returns (rolling (G,) bool,
    face_normals (G, 3)) for the merged hull faces, or None for a degenerate hull.
    With ``query_normals`` (Q, 3) only the faces nearest to those normals are
    tested (the rest stay False), which is all a caller ranking resting faces needs.
    """
    try:
        face_normals, face_offsets, _v, _o, edges, _d = _hull_face_graph(np.asarray(points, dtype=np.float64), coplanar_tol)
    except Exception:
        return None
    com = np.asarray(center_of_mass, dtype=np.float64)
    energy = -(face_normals @ com + face_offsets)
    num_faces = int(face_normals.shape[0])
    adjacency: list[list[int]] = [[] for _ in range(num_faces)]
    pass_energy = {}
    for (g, h), (p0, direction) in edges.items():
        pass_energy[(g, h)] = _pass_energy(com, p0, direction, face_normals[g], face_normals[h], float(energy[g]), float(energy[h]))
        adjacency[g].append(h)
        adjacency[h].append(g)
    rolling = np.zeros(num_faces, dtype=bool)
    faces = range(num_faces)
    if query_normals is not None and int(np.asarray(query_normals).shape[0]) > 0:
        faces = np.unique(np.argmax(np.asarray(query_normals, dtype=np.float64) @ face_normals.T, axis=1))
    for face in faces:
        e_min = float(energy[face])
        tol = float(flat_tol) * e_min
        seen = {face}
        stack = [face]
        while stack and not rolling[face]:
            f = stack.pop()
            for h in adjacency[f]:
                key = (f, h) if f < h else (h, f)
                if h in seen or abs(float(energy[h]) - e_min) > tol or pass_energy[key] - e_min > tol:
                    continue
                seen.add(h)
                stack.append(h)
                if float(face_normals[face] @ face_normals[h]) < np.cos(np.deg2rad(flat_span_deg)):
                    rolling[face] = True
                    break
    return rolling, face_normals


def _pass_energy(com, p0, direction, n_g, n_h, e_g, e_h):
    """Highest centre-of-mass height while tipping over the edge (p0, direction)
    from face g to face h: the distance to the edge line if the line passes under
    the centre of mass on the way, else the higher of the two faces (no climb)."""
    v = com - p0
    v_perp = v - float(v @ direction) * direction
    dist = float(np.linalg.norm(v_perp))
    top = max(e_g, e_h)
    if dist > top + 1e-12:
        n_top = -v_perp / dist
        sweep = np.arccos(np.clip(float(n_g @ n_h), -1.0, 1.0))
        a = np.arccos(np.clip(float(n_g @ n_top), -1.0, 1.0))
        b = np.arccos(np.clip(float(n_h @ n_top), -1.0, 1.0))
        if a <= sweep + 1e-6 and b <= sweep + 1e-6:
            top = dist
    return top


def stable_poses_energy(
    points: np.ndarray,
    *,
    center_of_mass: np.ndarray | None = None,
    min_barrier_deg: float = 5.0,
    flat_tol: float = 0.02,
    flat_span_deg: float = 20.0,
    dedupe_deg: float = 5.0,
    coplanar_tol: float = 1e-3,
    max_hull_points: int = 20000,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resting poses as basins of the centre-of-mass energy over the hull faces.

    Resting on a hull face puts the centre of mass at height E_face. Tipping over
    the edge shared with a neighbouring face lifts it to the pass energy, the
    distance from the centre of mass to the edge line when that line passes under
    it on the way (else the higher of the two faces: no climb). The hull faces and
    these passes form a landscape; a resting pose is a basin, its stability the
    barrier to leave it (the lowest pass into a deeper basin, i.e. persistence).
    A basin whose faces within ``flat_tol`` (relative) of its minimum energy span
    more than ``flat_span_deg`` in normal direction is a rolling surface (a round
    body on its side), not a rest, and is dropped. A regular n-gon prism on its
    side climbs 1 - cos(pi/n) of its energy between facets, so ``flat_tol`` = 0.02
    reads bodies with more than ~16 facets per revolution as round; coarser
    polygons (an octagonal bottle) keep their facets as genuine faces.

    The barrier is reported as an equivalent tip angle, acos(1 / (1 + barrier / E)),
    which equals the tip angle of ``stable_poses`` for an isolated flat face, so
    thresholds and tolerances keep their meaning. Returns (down_vectors (K, 3),
    equivalent_tip_deg (K,)), most stable first.
    """
    points = np.asarray(points, dtype=np.float64)
    if int(points.shape[0]) < 4:
        return np.zeros((0, 3)), np.zeros((0,))
    com = points.mean(axis=0) if center_of_mass is None else np.asarray(center_of_mass, dtype=np.float64)
    hull_input = points
    if int(points.shape[0]) > int(max_hull_points):
        draw = rng if rng is not None else np.random
        index = draw.choice(int(points.shape[0]), size=int(max_hull_points), replace=False)
        hull_input = points[index]
    try:
        face_normals, face_offsets, _vertices, _on_plane, edges, _diag = _hull_face_graph(hull_input, coplanar_tol)
    except Exception:
        return np.zeros((0, 3)), np.zeros((0,))
    num_faces = int(face_normals.shape[0])
    energy = -(face_normals @ com + face_offsets)  # CoM height when resting on each face
    if num_faces == 0 or not np.all(energy > 0):
        return np.zeros((0, 3)), np.zeros((0,))

    # Pass energy over each shared edge.
    pass_energy = {}
    for (g, h), (p0, direction) in edges.items():
        v = com - p0
        v_perp = v - float(v @ direction) * direction
        dist = float(np.linalg.norm(v_perp))
        top = max(float(energy[g]), float(energy[h]))
        if dist > top + 1e-12:
            # The floor normal at the top of the climb is -v_perp/dist; it lies within the
            # sweep from n_g to n_h iff it is inside their angular cone (all three are
            # perpendicular to the edge).
            n_top = -v_perp / dist
            sweep = np.arccos(np.clip(float(face_normals[g] @ face_normals[h]), -1.0, 1.0))
            a = np.arccos(np.clip(float(face_normals[g] @ n_top), -1.0, 1.0))
            b = np.arccos(np.clip(float(face_normals[h] @ n_top), -1.0, 1.0))
            if a <= sweep + 1e-6 and b <= sweep + 1e-6:
                top = dist
        pass_energy[(g, h)] = top

    # Local minima: faces you must climb to leave, i.e. every pass is above the
    # face's own energy (the centre of mass projects inside the contact polygon).
    # Other faces can be left without climbing over at least one edge and drain
    # over it; following these drains leads to a minimum.
    eps = 1e-9
    adjacency: list[list[int]] = [[] for _ in range(num_faces)]
    drains: list[list[int]] = [[] for _ in range(num_faces)]
    for (g, h), p in pass_energy.items():
        adjacency[g].append(h)
        adjacency[h].append(g)
        if p <= energy[g] * (1.0 + eps):
            drains[g].append(h)
        if p <= energy[h] * (1.0 + eps):
            drains[h].append(g)
    minima = np.flatnonzero([len(d) == 0 for d in drains])
    if minima.shape[0] == 0:
        return np.zeros((0, 3)), np.zeros((0,))

    basin = -np.ones(num_faces, dtype=np.int64)
    basin[minima] = np.arange(minima.shape[0])
    order = np.argsort(energy)
    for f in order:
        if basin[f] >= 0:
            continue
        # drain over the no-climb edge to the lowest neighbour that is already placed
        placed = [h for h in drains[f] if basin[h] >= 0]
        if placed:
            basin[f] = basin[min(placed, key=lambda h: energy[h])]
    for f in order:  # anything left (degenerate ties): nearest placed neighbour
        if basin[f] < 0:
            placed = [h for h in adjacency[f] if basin[h] >= 0]
            basin[f] = basin[placed[0]] if placed else 0

    # Persistence by merging basins over passes in increasing order (Kruskal).
    num_basins = int(minima.shape[0])
    parent = list(range(num_basins))
    min_energy = energy[minima].astype(np.float64)
    barrier = np.full(num_basins, np.inf)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = sorted(
        ((p, int(basin[g]), int(basin[h])) for (g, h), p in pass_energy.items() if basin[g] != basin[h]),
        key=lambda item: item[0],
    )
    for p, a, b in merges:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        shallow, deep = (ra, rb) if min_energy[ra] >= min_energy[rb] else (rb, ra)
        barrier[shallow] = min(barrier[shallow], p - min_energy[shallow])
        barrier[deep] = min(barrier[deep], p - min_energy[deep])
        parent[shallow] = deep
    # Surviving roots (deepest basins) keep the lowest pass anything merged into
    # them at; a single untouched basin has no barrier to measure: treat as large.

    downs, tips = [], []
    for b_idx, face in enumerate(minima):
        e_min = float(min_energy[b_idx])
        bar = float(barrier[b_idx])
        if not np.isfinite(bar):
            bar = 1e6 * e_min
        equivalent = float(np.degrees(np.arccos(1.0 / (1.0 + bar / e_min))))
        if equivalent < float(min_barrier_deg):
            continue
        # Flatness: faces reachable from the minimum through passes and energies
        # within flat_tol of e_min; their normal spread is the free rolling range.
        tol = float(flat_tol) * e_min
        seen = {int(face)}
        stack = [int(face)]
        span = 0.0
        while stack:
            f = stack.pop()
            for h in adjacency[f]:
                key = (f, h) if f < h else (h, f)
                if h in seen or abs(float(energy[h]) - e_min) > tol or pass_energy[key] - e_min > tol:
                    continue
                seen.add(h)
                stack.append(h)
                span = max(span, float(np.degrees(np.arccos(np.clip(float(face_normals[face] @ face_normals[h]), -1.0, 1.0)))))
        if span > float(flat_span_deg):
            continue
        downs.append(face_normals[face])
        tips.append(equivalent)
    if not downs:
        return np.zeros((0, 3)), np.zeros((0,))
    downs = np.stack(downs)
    tips = np.asarray(tips)
    order = np.argsort(-tips)
    downs, tips = downs[order], tips[order]
    cos_tol = np.cos(np.deg2rad(dedupe_deg))
    keep: list[int] = []
    for i in range(len(downs)):
        if all(float(np.dot(downs[i], downs[j])) <= cos_tol for j in keep):
            keep.append(i)
    return downs[keep], tips[keep]
