import os
import logging
import csv
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

from .stable_poses import area_weighted_centroid, most_stable_pose, rotation_to_floor, sample_pose_rotation
from .transform import sample_points_poisson, center_pcd, rotate_pcd, pad_data

logger = logging.getLogger("Data")


def _numeric_key(value):
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _sample_tilt_rotation(max_deg: float, rng: np.random.Generator | None = None) -> Rotation:
    """Rotation about a random horizontal (xz) axis: tilts the part without changing its yaw."""
    r = rng if rng is not None else np.random
    phi = r.uniform(0.0, 2.0 * np.pi)
    theta = r.uniform(0.0, np.deg2rad(max_deg))
    axis = np.array([np.cos(phi), 0.0, np.sin(phi)])
    return Rotation.from_rotvec(axis * theta)


def _apply_part_transform(points, pivot, rot, shift):
    """Rotate points about `pivot` and place that pivot at `shift`."""
    if np.array_equal(pivot, shift) and np.array_equal(rot, np.eye(3)):
        # Identity placement (a 'keep' anchor standing on its footprint): pass the
        # points straight through, so the observation stays bit-for-bit equal to GT
        # instead of picking up a rounding step from (p - pivot) + pivot.
        return points
    return (points - pivot) @ rot + shift


def _part_translation(pivot, rot, shift):
    """Translation keeping gt == input @ rot.T + trans for a part placed that way."""
    return pivot - shift @ rot.T


def _load_mesh_from_h5(group, part_name):
    """Load one mesh part from an HDF5 group."""
    sub_grp = group[part_name]
    verts = np.array(sub_grp["vertices"][:])
    norms = np.array(sub_grp["normals"][:]) if "normals" in sub_grp else None
    faces = np.array(sub_grp["faces"][:]) if "faces" in sub_grp else np.array([])
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=norms, process=False)

def _hunyuan_sharp_edges(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if vertices.size == 0 or faces.size == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)

    face_normals = np.asarray(mesh.face_normals)
    vertex_normals = np.asarray(mesh.vertex_normals)
    if face_normals.size == 0 or vertex_normals.size == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)

    vertex_scores = np.ones(vertices.shape[0], dtype=np.float64)
    for i in range(3):
        dot = np.stack(
            (
                vertex_scores[faces[:, i]],
                np.sum(vertex_normals[faces[:, i]] * face_normals, axis=-1),
            ),
            axis=-1,
        )
        vertex_scores[faces[:, i]] = np.min(dot, axis=-1)

    sharp_mask = vertex_scores < 0.985
    edge_a = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2]))
    edge_b = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0]))
    sharp_edge = sharp_mask[edge_a] & sharp_mask[edge_b]
    return edge_a[sharp_edge], edge_b[sharp_edge]


def _hunyuan_sharp_edge_length(mesh: trimesh.Trimesh) -> float:
    edge_a, edge_b = _hunyuan_sharp_edges(mesh)
    if edge_a.size == 0:
        return 0.0
    vertices = np.asarray(mesh.vertices)
    lengths = np.linalg.norm(vertices[edge_b] - vertices[edge_a], axis=-1)
    return float(np.sum(lengths[np.isfinite(lengths)]))


def _sample_hunyuan_uniform_surface(
    mesh: trimesh.Trimesh,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    count = int(count)
    if count <= 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)
    if not hasattr(mesh, "faces") or int(mesh.faces.shape[0]) == 0:
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        if vertices.shape[0] == 0:
            return np.zeros((count, 3), dtype=np.float32), np.zeros((count, 3), dtype=np.float32)
        rng = np.random.default_rng(seed)
        idx = rng.choice(vertices.shape[0], count, replace=True)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        if normals.shape != vertices.shape:
            normals = np.zeros_like(vertices, dtype=np.float32)
        return vertices[idx].astype(np.float32, copy=False), normals[idx].astype(np.float32, copy=False)

    pts, face_idx = trimesh.sample.sample_surface_even(mesh, count=count, seed=seed)
    if len(pts) < count:
        extra, extra_face_idx = trimesh.sample.sample_surface(mesh, count - len(pts), seed=seed + 1)
        pts = np.vstack((pts, extra))
        face_idx = np.concatenate((face_idx, extra_face_idx))
    normals = np.asarray(mesh.face_normals[face_idx[:count]], dtype=np.float32)
    return np.asarray(pts[:count], dtype=np.float32), normals


def _sample_hunyuan_sharp_surface(
    mesh: trimesh.Trimesh,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    count = int(count)
    if count <= 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

    edge_a, edge_b = _hunyuan_sharp_edges(mesh)
    if edge_a.size == 0:
        return _sample_hunyuan_uniform_surface(mesh, count, seed)

    vertices = np.asarray(mesh.vertices)
    vertex_normals = np.asarray(mesh.vertex_normals)
    sharp_a = vertices[edge_a]
    sharp_b = vertices[edge_b]
    normal_a = vertex_normals[edge_a]
    normal_b = vertex_normals[edge_b]

    lengths = np.linalg.norm(sharp_b - sharp_a, axis=-1)
    valid = np.isfinite(lengths) & (lengths > 1e-12)
    if not np.any(valid):
        return _sample_hunyuan_uniform_surface(mesh, count, seed)
    sharp_a = sharp_a[valid]
    sharp_b = sharp_b[valid]
    normal_a = normal_a[valid]
    normal_b = normal_b[valid]
    weights = lengths[valid]
    weights = weights / np.sum(weights)

    rng = np.random.default_rng(seed)
    edge_idx = rng.choice(weights.shape[0], size=count, replace=True, p=weights)
    w = rng.random((count, 1))
    points = w * sharp_a[edge_idx] + (1.0 - w) * sharp_b[edge_idx]
    normals = w * normal_a[edge_idx] + (1.0 - w) * normal_b[edge_idx]
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norm, 1e-8)
    return points.astype(np.float32, copy=False), normals.astype(np.float32, copy=False)


def _allocate_point_counts(
    areas: np.ndarray,
    num_points_to_sample: int,
    min_points_per_part: int,
) -> np.ndarray:
    n_parts = int(areas.shape[0])
    if n_parts <= 0:
        raise ValueError("n_parts must be > 0")
    if num_points_to_sample < n_parts:
        raise ValueError(
            f"num_points_to_sample ({num_points_to_sample}) must be >= number of parts ({n_parts})"
        )

    base = int(min_points_per_part)
    if base * n_parts > num_points_to_sample:
        base = max(1, num_points_to_sample // n_parts)

    counts = np.full(n_parts, base, dtype=np.int64)
    remaining = int(num_points_to_sample - counts.sum())
    if remaining > 0:
        if float(areas.sum()) > 0.0:
            extra = np.floor(remaining * (areas / areas.sum())).astype(np.int64)
        else:
            extra = np.zeros(n_parts, dtype=np.int64)
        counts += extra
        diff = int(num_points_to_sample - counts.sum())
        if diff > 0:
            order = np.argsort(-areas)
            for i in range(diff):
                counts[order[i % n_parts]] += 1
        elif diff < 0:
            order = np.argsort(-counts)
            for i in range(-diff):
                counts[order[i % n_parts]] -= 1

    counts = np.maximum(counts, 1)
    diff = int(num_points_to_sample - counts.sum())
    if diff != 0:
        order = np.argsort(-areas)
        step = 1 if diff > 0 else -1
        for i in range(abs(diff)):
            idx = order[i % n_parts]
            if step < 0 and counts[idx] <= 1:
                continue
            counts[idx] += step
    if int(counts.sum()) != num_points_to_sample:
        raise RuntimeError("Point count allocation failed to match requested total.")
    return counts


try:
    from numba import njit as _njit

    @_njit(cache=True, fastmath=True)
    def _fps_select(points: np.ndarray, unique_k: int, start: int) -> np.ndarray:
        # Fused greedy FPS: one pass per iteration updates the running min
        # squared distance and tracks its argmax simultaneously.
        n = points.shape[0]
        selected = np.empty(unique_k, dtype=np.int64)
        selected[0] = start
        min_dist2 = np.full(n, np.float32(np.inf), dtype=np.float32)
        cur = start
        for i in range(1, unique_k):
            cx, cy, cz = points[cur, 0], points[cur, 1], points[cur, 2]
            best = 0
            best_val = np.float32(-1.0)
            for j in range(n):
                dx = points[j, 0] - cx
                dy = points[j, 1] - cy
                dz = points[j, 2] - cz
                d = dx * dx + dy * dy + dz * dz
                if d < min_dist2[j]:
                    min_dist2[j] = d
                if min_dist2[j] > best_val:
                    best_val = min_dist2[j]
                    best = j
            cur = best
            selected[i] = cur
        return selected

except ImportError:  # pragma: no cover - numba is optional
    _fps_select = None


def _farthest_point_sample(
    points: np.ndarray,
    k: int,
    rng: np.random.Generator,
    return_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    n = int(points.shape[0])
    if n == 0:
        sampled = np.zeros((k, 3), dtype=np.float32)
        if return_indices:
            return sampled, np.zeros((k,), dtype=np.int64)
        return sampled
    if k <= 0:
        sampled = np.empty((0, 3), dtype=np.float32)
        if return_indices:
            return sampled, np.empty((0,), dtype=np.int64)
        return sampled

    unique_k = min(k, n)
    start = int(rng.integers(0, n))

    if _fps_select is not None:
        selected = _fps_select(np.ascontiguousarray(points, dtype=np.float32), unique_k, start)
    else:
        selected = np.zeros(unique_k, dtype=np.int64)
        selected[0] = start

        diff = points - points[start]
        min_dist2 = np.einsum("ij,ij->i", diff, diff)

        for i in range(1, unique_k):
            next_idx = int(np.argmax(min_dist2))
            selected[i] = next_idx
            diff = points - points[next_idx]
            dist2 = np.einsum("ij,ij->i", diff, diff)
            min_dist2 = np.minimum(min_dist2, dist2)

    sampled = points[selected]
    if unique_k < k:
        repeat_idx = rng.integers(0, unique_k, size=k - unique_k)
        sampled = np.concatenate([sampled, sampled[repeat_idx]], axis=0)
        selected = np.concatenate([selected, selected[repeat_idx]], axis=0)
    sampled = sampled.astype(np.float32, copy=False)
    selected = selected.astype(np.int64, copy=False)
    if return_indices:
        return sampled, selected
    return sampled


def _get_fragment_part_group(group):
    if "fractured_original" in group:
        return group["fractured_original"]
    return group


class PointCloudDataset(Dataset):
    """Dataset class for multi-part point clouds and apply part-level augmentation."""

    def __init__(
        self,
        split: str = "train",
        data_path: str = "data.hdf5",
        dataset_name: str = "",
        up_axis: str = "y",
        min_parts: int = 2,
        max_parts: int = 64,
        first_p_parts: int = 0,
        first_p_parts_source: str = "auto",
        scale_mode: str = "object_bbox",
        robust_part_union_weight: float = 1.0,
        coordinate_scale_multiplier: float = 1.0,
        real_world_scale_enabled: bool = False,
        real_world_scale_csv_path: str | None = None,
        real_world_scale_datasets: tuple[str, ...] | list[str] = ("everyday",),
        anchor_free: bool = True,
        num_points_to_sample: int | None = 5000,
        min_points_per_part: int | None = 20,
        random_scale_range: tuple[float, float] | None = None,
        multi_anchor: bool = False,
        limit_val_samples: int = 0,
        min_dataset_size: int = 0,
        num_threads: int = 2,
        surface_points: bool = False,
        surface_points_mode: str = "per_object",
        surface_num_uniform_points: int = 5120,
        surface_num_sharp_points: int = 5120,
        surface_min_points_per_part: int = 1,
        surface_uniform_density_per_m2: float = 0.0,
        surface_sharp_density_per_m2: float = 0.0,
        surface_max_points_per_object: int = 131072,
        surface_max_points_per_part: int = 0,
        use_online_hunyuan_tokens: bool = False,
        hunyuan_latents_per_m2: float = 2048.0,
        hunyuan_min_latents_per_part: int = 16,
        hunyuan_max_latents_per_part: int = 512,
        hunyuan_latent_quantum: int = 8,
        hunyuan_token_radius_margin: float = 1.0,
        hunyuan_fps_candidate_pool_size: int = 0,
        use_surface_cache: bool = False,
        surface_cache_root: str | None = None,
        common_floor_enabled: bool = False,
        floor_edges: bool = True,
        anchor_selection: dict | None = None,
        anchor_orientation: str = "keep",
        anchor_tilt_max_deg: float = 180.0,
        stable_poses: dict | None = None,
    ):
        super().__init__()
        self.split = split
        self.data_path = data_path
        self.dataset_name = dataset_name
        self.up_axis = up_axis.lower()
        self.min_parts = min_parts
        self.max_parts = max_parts
        self.first_p_parts = int(first_p_parts)
        if self.first_p_parts < 0:
            raise ValueError(f"first_p_parts must be >= 0, got {self.first_p_parts}.")
        self.first_p_parts_source = str(first_p_parts_source)
        if self.first_p_parts_source not in {"auto", "part_index"}:
            raise ValueError(
                "first_p_parts_source must be one of {'auto', 'part_index'}, "
                f"got '{self.first_p_parts_source}'."
            )
        self.scale_mode = str(scale_mode)
        valid_scale_modes = {"object_bbox", "largest_part_bbox", "robust_part_bbox", "real_world"}
        if self.scale_mode not in valid_scale_modes:
            raise ValueError(
                "scale_mode must be one of "
                "{'object_bbox', 'largest_part_bbox', 'robust_part_bbox', 'real_world'}, "
                f"got '{self.scale_mode}'."
            )
        self.robust_part_union_weight = float(robust_part_union_weight)
        if not np.isfinite(self.robust_part_union_weight) or self.robust_part_union_weight < 0.0:
            raise ValueError(
                "robust_part_union_weight must be finite and >= 0, "
                f"got {self.robust_part_union_weight}."
            )
        self.coordinate_scale_multiplier = float(coordinate_scale_multiplier)
        if not np.isfinite(self.coordinate_scale_multiplier) or self.coordinate_scale_multiplier <= 0.0:
            raise ValueError(
                "coordinate_scale_multiplier must be finite and > 0, "
                f"got {self.coordinate_scale_multiplier}."
            )
        self.real_world_scale_enabled = bool(real_world_scale_enabled)
        self.real_world_scale_csv_path = None if real_world_scale_csv_path is None else str(real_world_scale_csv_path)
        self.real_world_scale_datasets = {str(name) for name in real_world_scale_datasets}
        self._real_world_scale_by_name = self._load_real_world_scale_map()
        if self.scale_mode == "real_world" and not self._real_world_scale_by_name:
            raise ValueError(
                f"scale_mode='real_world' requires real_world_scale.enabled=true and a valid CSV "
                f"for dataset '{dataset_name}'. Ensure this dataset is listed in "
                f"real_world_scale.datasets and the CSV file exists."
            )
        self.anchor_free = anchor_free
        self.num_points_to_sample = 5000 if num_points_to_sample is None else int(num_points_to_sample)
        self.min_points_per_part = 20 if min_points_per_part is None else int(min_points_per_part)
        self.random_scale_range = random_scale_range
        self.multi_anchor = multi_anchor
        self.limit_val_samples = limit_val_samples
        self.min_dataset_size = min_dataset_size
        self.surface_points = bool(surface_points)
        self.surface_points_mode = str(surface_points_mode)
        self.surface_num_uniform_points = int(surface_num_uniform_points)
        self.surface_num_sharp_points = int(surface_num_sharp_points)
        self.surface_min_points_per_part = int(surface_min_points_per_part)
        self.surface_uniform_density_per_m2 = float(surface_uniform_density_per_m2)
        self.surface_sharp_density_per_m2 = float(surface_sharp_density_per_m2)
        self.surface_max_points_per_object = int(surface_max_points_per_object)
        self.surface_max_points_per_part = int(surface_max_points_per_part)
        self.common_floor_enabled = bool(common_floor_enabled)
        self.floor_edges = bool(floor_edges)
        self.anchor_orientation = str(anchor_orientation)
        self.anchor_tilt_max_deg = float(anchor_tilt_max_deg)
        if self.anchor_orientation not in {"keep", "tilt_only", "free", "unposed"}:
            raise ValueError(
                "anchor_orientation must be 'keep', 'tilt_only', 'free', or 'unposed', "
                f"got {self.anchor_orientation!r}."
            )
        if self.anchor_orientation != "keep":
            if not self.anchor_free:
                raise ValueError(
                    "anchor_orientation != 'keep' requires anchor_free=True "
                    "(anchor-fixed mode pins anchor points to GT during sampling)."
                )
            # 'unposed' observes the anchor like any other part (centred, randomly
            # rotated), so it needs no gravity-aligned frame.
            if not self.common_floor_enabled and self.anchor_orientation != "unposed":
                raise ValueError(
                    "anchor_orientation != 'keep' requires common_floor.enabled=true "
                    "(the yaw/tilt split needs a gravity-aligned frame)."
                )
            if self.multi_anchor:
                raise ValueError("anchor_orientation != 'keep' is not supported with multi_anchor.")
        # Stable-pose placement: instead of always presenting the object in its
        # canonical y-up pose, stand it on one of the resting faces it actually has.
        # Computed online from the point cloud, so no cache and no mesh is needed.
        self.stable_poses = dict(stable_poses or {})
        self.stable_poses_enabled = bool(self.stable_poses.get("enabled", False))
        self.stable_pose_min_tip_angle_deg = float(self.stable_poses.get("min_tip_angle_deg", 5.0))
        self.stable_pose_temperature = float(self.stable_poses.get("temperature", 1.0))
        canonical_prob = self.stable_poses.get("canonical_prob", 0.3)
        if isinstance(canonical_prob, Mapping):
            # Per-dataset map like `up_axis`; datasets not listed use the default.
            canonical_prob = canonical_prob.get(self.dataset_name, 0.3)
        self.stable_pose_canonical_prob = float(canonical_prob)
        self.stable_pose_max_poses = int(self.stable_poses.get("max_poses", 8))
        self.stable_pose_max_hull_points = int(self.stable_poses.get("max_hull_points", 20000))
        self.stable_pose_apply_to_val = bool(self.stable_poses.get("apply_to_val", True))
        # 'sampled' draws one resting face per sample (augmentation; the anchor shows
        # the model which one). 'most_stable' always stands the object on its most
        # stable face and also emits the faces that nearly tie with it, so a loss
        # without an anchor has one deterministic target plus a small set of
        # physically equivalent alternatives (see most_stable_pose).
        self.stable_pose_mode = str(self.stable_poses.get("mode", "sampled"))
        if self.stable_pose_mode not in {"sampled", "most_stable"}:
            raise ValueError(
                f"stable_poses.mode must be 'sampled' or 'most_stable', got {self.stable_pose_mode!r}."
            )
        # Centre of mass for the tip-angle ranking. The plain centroid of the surface
        # stream is pulled toward rims and caps by its sharp-edge half and ranks the
        # wrong face for ~30% of objects; 'area_weighted_uniform' weights each part's
        # uniform samples by part area (a uniform shell), which matches mesh-exact
        # poses for 95% of the everyday headline objects.
        self.stable_pose_center_of_mass = str(self.stable_poses.get("center_of_mass", "centroid"))
        if self.stable_pose_center_of_mass not in {"centroid", "area_weighted_uniform"}:
            raise ValueError(
                "stable_poses.center_of_mass must be 'centroid' or 'area_weighted_uniform', "
                f"got {self.stable_pose_center_of_mass!r}."
            )
        # 'tip' ranks faces by their own tip angle; 'tip_norolling' / 'tip_norolling_fast'
        # first drop the facets of round bodies (hull face graph / candidate chain), so a
        # bottle stands on its base instead of tying with its side; 'barrier' ranks by
        # the energy needed to leave the face's basin (stable_poses_energy).
        self.stable_pose_ranking = str(self.stable_poses.get("ranking", "tip"))
        if self.stable_pose_ranking not in {"tip", "tip_norolling", "tip_norolling_fast", "barrier"}:
            raise ValueError(
                "stable_poses.ranking must be 'tip', 'tip_norolling', 'tip_norolling_fast' or 'barrier', "
                f"got {self.stable_pose_ranking!r}."
            )
        self.stable_pose_alternative_tol_deg = float(self.stable_poses.get("alternative_tol_deg", 3.0))
        if not np.isfinite(self.stable_pose_alternative_tol_deg) or self.stable_pose_alternative_tol_deg < 0.0:
            raise ValueError(
                "stable_poses.alternative_tol_deg must be a finite value >= 0, "
                f"got {self.stable_pose_alternative_tol_deg}."
            )
        # Faces with at least this tip angle are accepted alternatives regardless of
        # the gap to the best face (None = off). A bowl either way up or a mirror flat
        # or on its base are all solid poses; a slim bottle whose best face is below
        # the threshold keeps its single target.
        alt_min = self.stable_poses.get("alternative_min_tip_deg", None)
        self.stable_pose_alternative_min_tip_deg = None if alt_min is None else float(alt_min)
        if self.stable_pose_alternative_min_tip_deg is not None and not (
            np.isfinite(self.stable_pose_alternative_min_tip_deg) and self.stable_pose_alternative_min_tip_deg > 0.0
        ):
            raise ValueError(
                "stable_poses.alternative_min_tip_deg must be null or a finite value > 0, "
                f"got {self.stable_pose_alternative_min_tip_deg}."
            )
        # Floor-contact tolerance of the resting-face ranking, as a fraction of the
        # bounding-box diagonal: hull points this close to a face's plane count as
        # touching the floor. 1e-3 (~0.3 mm on a 30 cm object) is strict three-point
        # contact, so a rim uneven by a millimetre supports only half a ring; 5e-3
        # lets such a rim, or a slightly bowed slab, rest on the whole face.
        self.stable_pose_coplanar_tol = float(self.stable_poses.get("coplanar_tol", 1e-3))
        if not np.isfinite(self.stable_pose_coplanar_tol) or self.stable_pose_coplanar_tol <= 0.0:
            raise ValueError(
                f"stable_poses.coplanar_tol must be a finite value > 0, got {self.stable_pose_coplanar_tol}."
            )
        if self.stable_poses_enabled and not self.common_floor_enabled:
            raise ValueError(
                "stable_poses.enabled=true requires common_floor.enabled=true "
                "(resting faces are only defined against a gravity-aligned floor)."
            )
        if not 0.0 <= self.stable_pose_canonical_prob <= 1.0:
            raise ValueError(
                "stable_poses.canonical_prob must be in [0, 1], "
                f"got {self.stable_pose_canonical_prob}."
            )
        self.anchor_selection = dict(anchor_selection or {})
        self.anchor_selection_mode = str(self.anchor_selection.get("mode", "largest_part"))
        if self.anchor_selection_mode not in {"largest_part", "largest_floor_adjacent", "largest_area"}:
            raise ValueError(
                "anchor_selection.mode must be one of "
                "{'largest_part', 'largest_floor_adjacent', 'largest_area'}, "
                f"got {self.anchor_selection_mode!r}."
            )
        # Lock the reference part: re-centre the object on the anchor's centroid so the
        # target frame is the anchor's (orientation AND origin) and the anchor's stored
        # pose is the identity (its input equals its target exactly). Only meaningful
        # when the anchor is observed unrotated and nothing else fixes the origin.
        self.center_on_anchor = bool(self.anchor_selection.get("center_on_anchor", False))
        if self.center_on_anchor and (
            not self.anchor_free
            or self.anchor_orientation != "keep"
            or self.common_floor_enabled
            or self.multi_anchor
        ):
            raise ValueError(
                "anchor_selection.center_on_anchor=true requires anchor_free=True, "
                "anchor_orientation='keep', common_floor.enabled=false and no multi_anchor "
                "(with a common floor the anchor stands on its footprint instead)."
            )
        if self.surface_num_uniform_points <= 0:
            raise ValueError(
                "surface_num_uniform_points must be > 0, "
                f"got {self.surface_num_uniform_points}."
            )
        if self.surface_num_sharp_points <= 0:
            raise ValueError(
                "surface_num_sharp_points must be > 0, "
                f"got {self.surface_num_sharp_points}."
            )
        if self.surface_min_points_per_part <= 0:
            raise ValueError(
                "surface_min_points_per_part must be > 0, "
                f"got {self.surface_min_points_per_part}."
            )
        if self.surface_max_points_per_part < 0:
            raise ValueError(
                "surface_max_points_per_part must be >= 0 (0 disables the cap), "
                f"got {self.surface_max_points_per_part}."
            )
        if 0 < self.surface_max_points_per_part < self.surface_min_points_per_part:
            raise ValueError(
                "surface_max_points_per_part must be >= surface_min_points_per_part, "
                f"got cap {self.surface_max_points_per_part} < floor "
                f"{self.surface_min_points_per_part}."
            )
        if self.surface_points_mode not in {"per_object", "per_part", "absolute"}:
            raise ValueError(
                "surface_points_mode must be 'per_object', 'per_part', or 'absolute', "
                f"got {self.surface_points_mode!r}."
            )
        self.use_online_hunyuan_tokens = bool(use_online_hunyuan_tokens)
        self.hunyuan_latents_per_m2 = float(hunyuan_latents_per_m2)
        self.hunyuan_min_latents_per_part = int(hunyuan_min_latents_per_part)
        self.hunyuan_max_latents_per_part = int(hunyuan_max_latents_per_part)
        self.hunyuan_latent_quantum = int(hunyuan_latent_quantum)
        self.hunyuan_token_radius_margin = float(hunyuan_token_radius_margin)
        self.hunyuan_fps_candidate_pool_size = int(hunyuan_fps_candidate_pool_size)
        self.use_surface_cache = bool(use_surface_cache)
        self._surface_cache_file = None
        if self.use_surface_cache:
            if not self.use_online_hunyuan_tokens:
                raise ValueError("use_surface_cache requires use_online_hunyuan_tokens=true.")
            cache_root = surface_cache_root or os.path.join(
                os.path.dirname(str(data_path)), "surface_cache"
            )
            self._surface_cache_path = os.path.join(
                cache_root, f"{dataset_name}_surface_cache.h5"
            )
            if not os.path.exists(self._surface_cache_path):
                raise FileNotFoundError(
                    f"surface cache not found: {self._surface_cache_path}. "
                    f"Build it with scripts/build_surface_cache.py --dataset {dataset_name}."
                )
            with h5py.File(self._surface_cache_path, "r", libver="latest", swmr=True) as cache:
                expected = self._surface_cache_attrs()
                for key, value in expected.items():
                    stored = cache.attrs.get(key, None)
                    if stored is None or not np.isclose(float(stored), float(value)):
                        raise ValueError(
                            f"surface cache knob mismatch for '{key}': cache has {stored}, "
                            f"config wants {value}. Rebuild with scripts/build_surface_cache.py."
                        )
        if self.use_online_hunyuan_tokens:
            if not self.surface_points or self.surface_points_mode != "absolute":
                raise ValueError(
                    "use_online_hunyuan_tokens requires surface_points=true with "
                    "surface_points_mode='absolute'."
                )
            if self.scale_mode != "real_world" and not self.real_world_scale_enabled:
                raise ValueError(
                    "use_online_hunyuan_tokens requires real-world sizes: either "
                    "scale_mode='real_world', or real_world_scale.enabled=true so latent "
                    "budgets stay metric while coordinates are normalized."
                )
            if not np.isfinite(self.hunyuan_latents_per_m2) or self.hunyuan_latents_per_m2 <= 0.0:
                raise ValueError(
                    f"hunyuan_latents_per_m2 must be finite and > 0, got {self.hunyuan_latents_per_m2}."
                )
            if self.hunyuan_latent_quantum <= 0:
                raise ValueError(f"hunyuan_latent_quantum must be > 0, got {self.hunyuan_latent_quantum}.")
            if (
                self.hunyuan_min_latents_per_part <= 0
                or self.hunyuan_max_latents_per_part < self.hunyuan_min_latents_per_part
            ):
                raise ValueError(
                    "hunyuan latent clamps must satisfy 0 < min <= max, got "
                    f"min={self.hunyuan_min_latents_per_part} max={self.hunyuan_max_latents_per_part}."
                )
            if (
                self.hunyuan_min_latents_per_part % self.hunyuan_latent_quantum
                or self.hunyuan_max_latents_per_part % self.hunyuan_latent_quantum
            ):
                raise ValueError(
                    "hunyuan_min_latents_per_part and hunyuan_max_latents_per_part must be "
                    f"multiples of hunyuan_latent_quantum ({self.hunyuan_latent_quantum})."
                )
            if not np.isfinite(self.hunyuan_token_radius_margin) or self.hunyuan_token_radius_margin <= 0.0:
                raise ValueError(
                    f"hunyuan_token_radius_margin must be finite and > 0, got {self.hunyuan_token_radius_margin}."
                )
        self.pool = ThreadPoolExecutor(max_workers=num_threads)
        self._h5_file = None
        # Set by _build_fragment_list: True when the stamped surface cache
        # supplies the split table, so no code path reads the main hdf5 and
        # worker_init_fn must not open it (it need not exist).
        self._h5_unused = False

        self.min_part_count = self.max_parts + 1
        self.max_part_count = 0
        self.fragments = self._build_fragment_list()
        logger.info(
            f"| {self.dataset_name:16s} | {self.split:8s} | {len(self.fragments):8d} "
            f"| [{int(self.min_part_count):2d}, {int(self.max_part_count):2d}] |"
        )

    def __len__(self):
        return len(self.fragments)

    def __getitem__(self, index):
        """Get a sample from the dataset.
        
        Returns:
            A dictionary containing:
            - index (int): the index of the fragment
            - name (str): the name of the fragment
            - overlap_threshold (float): the overlap threshold
            - dataset_name (str): the name of the dataset
            - num_parts (int): the number of parts

            - pointclouds (N, 3) float32: Transformed point clouds.
            - pointclouds_gt (N, 3) float32: Assembled point clouds (ground truth).
            - pointclouds_normals (N, 3) float32: Transformed point cloud normals.
            - pointclouds_normals_gt (N, 3) float32: Assembled point cloud normals (ground truth).
            - rotations (P, 3, 3) float32: Rotation matrices.
            - translations (P, 3) float32: Translation vectors.
            - points_per_part (P) int64: Number of points per part.
            - scales (1, ) float32: Scale of the point clouds.
            - anchor_parts (P) bool: Boolean array indicating anchor parts.
            - anchor_indices (N, ) bool: Boolean array indicating anchor points.
            - init_rotation (3, 3) float32: Initial rotation matrix of the pointclouds_gt, used for recovering the original data.

        Note:
            - For arrays rotations, translations, points_per_part, scale, anchor_part:
               - The first dimension is the maximum number of parts P.
               - We pad zeros to the array to make it of shape (P, ...).
               
            - For arrays pointclouds, pointclouds_gt, pointclouds_normals, pointclouds_normals_gt:
               - The first dimension is the number of points N.
               - We stack all parts into a single array.
               - The points_per_part can be used to unpack them.
               
            - The rotations and translations are followed by:
                pointclouds_gt[st:ed] = pointclouds[st:ed] @ rotations[i].T + translations[i]
        """
        
        frag = self.fragments[index]
        if self.use_online_hunyuan_tokens:
            sample = self._load_online_hunyuan(frag, index)
        else:
            sample = self._load_from_h5(frag, index)
        if self.surface_points and "surface_points_gt" not in sample:
            sample = self._attach_surface_points(sample, frag)
        sample = self._transform(sample)
        sample.pop("selected_part_ids", None)
        return sample

    def _get_h5_file(self):
        if self._h5_file is None:
            self._h5_file = h5py.File(self.data_path, "r", libver='latest', swmr=True)
        return self._h5_file

    def _effective_first_p_parts_source(self) -> str:
        if self.first_p_parts_source == "auto":
            return "part_index"
        return self.first_p_parts_source

    def _resolve_selected_part_ids(self, fragment_name: str, num_parts: int) -> np.ndarray:
        """Resolve selected part ids according to configured first_p_parts policy."""
        all_ids = np.arange(num_parts, dtype=np.int64)
        if self.first_p_parts <= 0 or num_parts <= self.first_p_parts:
            return all_ids

        source = self._effective_first_p_parts_source()
        if source == "part_index":
            return all_ids[: self.first_p_parts]
        raise ValueError(f"Unsupported first_p_parts_source: {source}")

    def _build_fragment_list(self) -> list[str]:
        """Read and filter fragment keys from the stamped cache or the hdf5."""
        fragments = []
        split_table = self._surface_cache_split_table() if self.use_surface_cache else None
        self._h5_unused = split_table is not None
        if split_table is not None:
            # Split table stamped into the surface cache at build time: the same
            # names, order, and part counts the hdf5 branch would read, so the
            # main hdf5 is not needed at all.
            names, counts = split_table
            for name, count in zip(names, counts.tolist()):
                if self.min_parts <= count <= self.max_parts:
                    self.min_part_count = min(self.min_part_count, count)
                    self.max_part_count = max(self.max_part_count, count)
                    fragments.append(name)
        elif self.data_path.endswith('.hdf5'):
            h5 = self._get_h5_file()
            raw = h5["data_split"][self.dataset_name][self.split]
            frags = [r.decode() for r in raw[:]]
            for name in frags:
                try:
                    count = len(_get_fragment_part_group(h5[name]).keys())
                    if self.min_parts <= count <= self.max_parts:
                        self.min_part_count = min(self.min_part_count, count)
                        self.max_part_count = max(self.max_part_count, count)
                        fragments.append(name)
                except KeyError:
                    continue

        else:
            raise ValueError(
                f"Invalid data path: {self.data_path}. Please provide a .hdf5 file."
            )

        # limit or upsample
        if self.limit_val_samples > 0 and len(fragments) > self.limit_val_samples:
            step = len(fragments) // self.limit_val_samples
            fragments = fragments[::step]

        if split_table is not None:
            self._check_surface_cache_covers(fragments)

        if self.min_dataset_size > 0 and len(fragments) == 0:
            raise RuntimeError(
                f"No fragments found for dataset='{self.dataset_name}' split='{self.split}'. "
                "Check the dataset paths."
            )
        if self.min_dataset_size > 0 and len(fragments) < self.min_dataset_size:
            reps = -(-self.min_dataset_size // len(fragments))
            fragments = fragments * reps

        return fragments

    @staticmethod
    def _eval_mesh_seed(sample_index: int, part_index: int) -> int:
        return int((int(sample_index) * 1_000_003 + int(part_index) * 97_003 + 0xE5A15) % (2**32 - 1))

    def _load_selected_meshes(
        self,
        fragment_name: str,
        selected_part_ids: np.ndarray,
    ) -> list[trimesh.Trimesh]:
        ids = np.asarray(selected_part_ids, dtype=np.int64).reshape(-1)
        group = _get_fragment_part_group(self._get_h5_file()[fragment_name])
        all_parts = sorted(list(group.keys()), key=_numeric_key)
        if ids.size == 0 or ids.min() < 0 or ids.max() >= len(all_parts):
            raise ValueError(
                "Eval mesh part index out of range for HDF5 fragment "
                f"'{fragment_name}': ids={ids.tolist()} num_parts={len(all_parts)}."
            )
        return list(self.pool.map(lambda p: _load_mesh_from_h5(group, p), [all_parts[int(i)] for i in ids.tolist()]))

    def _surface_cache_attrs(self) -> dict:
        """Sampling knobs baked into a surface cache; validated at load time."""
        return {
            "surface_uniform_density_per_m2": float(self.surface_uniform_density_per_m2),
            "surface_sharp_density_per_m2": float(self.surface_sharp_density_per_m2),
            "surface_min_points_per_part": float(self.surface_min_points_per_part),
            "surface_max_points_per_object": float(self.surface_max_points_per_object),
            "surface_max_points_per_part": float(self.surface_max_points_per_part),
        }

    def _get_surface_cache(self):
        if self._surface_cache_file is None:
            self._surface_cache_file = h5py.File(
                self._surface_cache_path, "r", libver="latest", swmr=True
            )
        return self._surface_cache_file

    def _surface_cache_split_table(self) -> "tuple[list[str], np.ndarray] | None":
        """Split table stamped into the surface cache, or None on old caches.

        Stamped by scripts/build_surface_cache.py (--stamp-splits-only for
        existing caches); lets _build_fragment_list run without the main hdf5.
        Opened transiently: a handle kept open here would be inherited by
        forked loader workers, defeating worker_init_fn's per-worker reopen.
        """
        with h5py.File(self._surface_cache_path, "r", libver="latest", swmr=True) as cache:
            group = cache.get(f"data_split/{self.split}")
            if group is None:
                return None
            names = [n.decode() for n in group["names"][:]]
            counts = np.asarray(group["part_counts"][:], dtype=np.int64)
        return names, counts

    def _check_surface_cache_covers(self, fragments: list[str]) -> None:
        """Fail at init, not mid-epoch, if the cache lacks a selected fragment."""
        with h5py.File(self._surface_cache_path, "r", libver="latest", swmr=True) as cache:
            missing = [f for f in fragments if f not in cache or "points" not in cache[f]]
        if missing:
            raise RuntimeError(
                f"surface cache {self._surface_cache_path} is missing "
                f"{len(missing)}/{len(fragments)} fragments selected by its stamped "
                f"split table (first: {missing[:3]}). The cache build is incomplete "
                f"for this config — rebuild with scripts/build_surface_cache.py."
            )

    def _load_cached_surface(self, fragment_name: str, selected_part_ids) -> tuple:
        """Read the precomputed surface stream (stored in metres, fp16).

        Coordinates are rescaled by rws_now / rws_built so a CSV update does not
        require rebuilding the cache; only the sampled point count stays at
        build-time density.
        """
        cache = self._get_surface_cache()
        if fragment_name not in cache:
            raise KeyError(
                f"Fragment '{fragment_name}' not found in surface cache: "
                f"{self._surface_cache_path}"
            )
        group = cache[fragment_name]
        counts_all = np.asarray(group["points_per_part"][:], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts_all)])
        points = np.asarray(group["points"][:], dtype=np.float32)
        normals = np.asarray(group["normals"][:], dtype=np.float32)
        sharp = np.asarray(group["sharp"][:], dtype=np.float32).reshape(-1, 1)
        areas_all = np.asarray(group["part_areas_m2"][:], dtype=np.float64)
        rws_built = float(group.attrs["rws_built"])
        rws_now = float(self._real_world_scale_for_sample(fragment_name))
        ratio = rws_now / max(rws_built, 1e-12)
        if not np.isclose(ratio, 1.0):
            points = points * ratio
            areas_all = areas_all * ratio**2
        sel = [int(i) for i in np.asarray(selected_part_ids).reshape(-1)]
        points_list = [points[offsets[i] : offsets[i + 1]] for i in sel]
        normals_list = [normals[offsets[i] : offsets[i + 1]] for i in sel]
        flags_list = [sharp[offsets[i] : offsets[i + 1]] for i in sel]
        counts = counts_all[sel]
        areas = areas_all[sel].astype(np.float32)
        return points_list, normals_list, flags_list, counts, areas

    def _sample_surface_points(
        self,
        meshes: list[trimesh.Trimesh],
        sample_index: int,
        fragment_name: str | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
        areas = np.asarray([float(getattr(mesh, "area", 0.0)) for mesh in meshes], dtype=np.float32)
        if self.surface_points_mode == "absolute":
            # Absolute density: budgets proportional to real-world surface area
            # (points per square metre), independent of the object's share
            # structure.  Requires the real-world scale CSV so mesh areas can
            # be converted to metres.
            if fragment_name is None:
                raise ValueError("absolute surface mode needs the fragment name")
            real_world_scale = self._real_world_scale_for_sample(fragment_name)
            if real_world_scale == 1.0 and fragment_name.split("/")[0] in self.real_world_scale_datasets \
                    and not self._real_world_scale_by_name:
                raise ValueError(
                    "absolute surface mode requires real_world_scale.enabled with a valid CSV"
                )
            all_vertices = np.concatenate([mesh.vertices for mesh in meshes], axis=0)
            observable_extent = max(float(np.max(all_vertices.max(axis=0) - all_vertices.min(axis=0))), 1e-8)
            to_meters = real_world_scale / observable_extent
            areas_m2 = areas * (to_meters ** 2)
            uniform_counts = np.maximum(
                np.round(areas_m2 * self.surface_uniform_density_per_m2).astype(np.int64),
                self.surface_min_points_per_part,
            )
            sharp_counts = np.maximum(
                np.round(areas_m2 * self.surface_sharp_density_per_m2).astype(np.int64),
                self.surface_min_points_per_part,
            )
            per_part_cap = int(self.surface_max_points_per_part)
            if per_part_cap > 0:
                # Per-part ceiling (per pool, like the floor): bounds each part's
                # context on its own, so a large part saturates instead of the
                # per-object cap shrinking every part of a many-part object.
                uniform_counts = np.minimum(uniform_counts, per_part_cap)
                sharp_counts = np.minimum(sharp_counts, per_part_cap)
            total = int(uniform_counts.sum() + sharp_counts.sum())
            cap = int(self.surface_max_points_per_object)
            if cap > 0 and total > cap:
                shrink = cap / total
                uniform_counts = np.maximum(
                    (uniform_counts * shrink).astype(np.int64), self.surface_min_points_per_part
                )
                sharp_counts = np.maximum(
                    (sharp_counts * shrink).astype(np.int64), self.surface_min_points_per_part
                )
        elif self.surface_points_mode == "per_part":
            uniform_counts = np.full(len(meshes), self.surface_num_uniform_points, dtype=np.int64)
            sharp_counts = np.full(len(meshes), self.surface_num_sharp_points, dtype=np.int64)
        else:
            uniform_counts = _allocate_point_counts(
                areas=areas,
                num_points_to_sample=self.surface_num_uniform_points,
                min_points_per_part=self.surface_min_points_per_part,
            )
            sharp_lengths = np.asarray([_hunyuan_sharp_edge_length(mesh) for mesh in meshes], dtype=np.float64)
            sharp_weights = sharp_lengths if float(sharp_lengths.sum()) > 0.0 else areas
            sharp_counts = _allocate_point_counts(
                areas=sharp_weights,
                num_points_to_sample=self.surface_num_sharp_points,
                min_points_per_part=self.surface_min_points_per_part,
            )

        def _proc_mesh(args):
            part_idx, mesh, uniform_count, sharp_count = args
            uniform_seed = self._eval_mesh_seed(sample_index, 60_000 + int(part_idx))
            sharp_seed = self._eval_mesh_seed(sample_index, 70_000 + int(part_idx))
            uniform_points, uniform_normals = _sample_hunyuan_uniform_surface(mesh, int(uniform_count), uniform_seed)
            sharp_points, sharp_normals = _sample_hunyuan_sharp_surface(mesh, int(sharp_count), sharp_seed)
            points = np.concatenate([uniform_points, sharp_points], axis=0)
            normals = np.concatenate([uniform_normals, sharp_normals], axis=0)
            flags = np.concatenate(
                [
                    np.zeros((int(uniform_points.shape[0]), 1), dtype=np.float32),
                    np.ones((int(sharp_points.shape[0]), 1), dtype=np.float32),
                ],
                axis=0,
            )
            return points.astype(np.float32, copy=False), normals.astype(np.float32, copy=False), flags

        sampled = list(
            self.pool.map(
                _proc_mesh,
                zip(range(len(meshes)), meshes, uniform_counts.tolist(), sharp_counts.tolist()),
            )
        )
        points, normals, flags = zip(*sampled)
        counts = (uniform_counts + sharp_counts).astype(np.int64, copy=False)
        return list(points), list(normals), list(flags), counts, areas.astype(np.float32, copy=False)

    def _attach_surface_points(self, sample: dict, fragment_name: str) -> dict:
        selected_part_ids = sample.get("selected_part_ids", None)
        if selected_part_ids is None:
            selected_part_ids = self._resolve_selected_part_ids(fragment_name, int(sample["num_parts"]))
        selected_part_ids = np.asarray(selected_part_ids, dtype=np.int64).reshape(-1)
        meshes = self._load_selected_meshes(fragment_name, selected_part_ids)
        if len(meshes) != int(sample["num_parts"]):
            raise ValueError(
                f"Surface part count mismatch for fragment '{fragment_name}': "
                f"meshes={len(meshes)} sample_num_parts={int(sample['num_parts'])}."
            )
        surface_points, surface_normals, surface_flags, surface_counts, surface_areas = self._sample_surface_points(
            meshes,
            int(sample["index"]),
            fragment_name=fragment_name,
        )
        sample["surface_points_gt"] = surface_points
        sample["surface_normals_gt"] = surface_normals
        sample["surface_sharp_flags_gt"] = surface_flags
        sample["surface_points_per_part_gt"] = surface_counts
        sample["surface_area_per_part_gt"] = surface_areas
        return sample

    def _hunyuan_token_budget(
        self,
        areas_m2: np.ndarray,
        fragment_name: str | None = None,
        part_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Per-part latent budget from metric surface areas.

        Single source of truth for the token allocation; the loader additionally
        caps the result by the available surface points, while the point-budget
        batch sampler uses it uncapped as a (slightly conservative) per-sample
        count estimate.

        K is proportional to the surface area (hunyuan_latents_per_m2), rounded to the
        latent quantum and clamped to [min, max] latents per part.
        """
        quantum = self.hunyuan_latent_quantum
        budget = (
            np.round(np.asarray(areas_m2, dtype=np.float64) * self.hunyuan_latents_per_m2 / quantum)
            * quantum
        )
        return np.clip(
            budget, self.hunyuan_min_latents_per_part, self.hunyuan_max_latents_per_part
        ).astype(np.int64)

    def _load_online_hunyuan(self, fragment_name: str, index: int) -> dict:
        """Build a varlen sample whose tokens are FPS anchors of the surface stream.

        The tokens double as the frozen ShapeVAE's injected latent queries: each
        token row ``k`` satisfies ``pointclouds[k] ==
        surface_points[token_surface_indices[k]]`` after ``_transform``
        (both streams receive identical global and per-part transforms; the
        per-part shuffle permutes the index array alongside the tokens).

        Meshes are pre-scaled to metres so the area-proportional latent budget
        and the emitted radius/threshold are metric, matching the emb-cache
        coordinate convention under ``scale_mode='real_world'``.
        """
        if self.use_surface_cache:
            cache_group = self._get_surface_cache()[fragment_name]
            total_parts = int(cache_group.attrs["total_parts"])
        else:
            group = _get_fragment_part_group(self._get_h5_file()[fragment_name])
            total_parts = len(group.keys())
        selected_part_ids = self._resolve_selected_part_ids(fragment_name, total_parts)

        if self.use_surface_cache:
            surface_points, surface_normals, surface_flags, surface_counts, surface_areas = (
                self._load_cached_surface(fragment_name, selected_part_ids)
            )
        else:
            meshes = self._load_selected_meshes(fragment_name, selected_part_ids)
            if len(meshes) == 0:
                raise ValueError(f"Fragment '{fragment_name}' has no parts after selection.")

            real_world_scale = self._real_world_scale_for_sample(fragment_name)
            all_verts = np.concatenate([mesh.vertices for mesh in meshes], axis=0)
            observable_extent = max(float(np.max(all_verts.max(axis=0) - all_verts.min(axis=0))), 1e-8)
            scale_to_meters = real_world_scale / observable_extent
            for mesh in meshes:
                mesh.vertices *= scale_to_meters

            surface_points, surface_normals, surface_flags, surface_counts, surface_areas = (
                self._sample_surface_points(meshes, index, fragment_name=fragment_name)
            )
        # Meshes are already metric, so the sampler's internal to-metres factor
        # is 1 and the returned per-part areas are m².
        areas_m2 = np.asarray(surface_areas, dtype=np.float64)
        total_area_m2 = float(areas_m2.sum())
        if not np.isfinite(total_area_m2) or total_area_m2 <= 0.0:
            raise ValueError(
                "Online Hunyuan tokens require positive surface area for fragment "
                f"'{fragment_name}', got total area {total_area_m2}."
            )

        token_budget = self._hunyuan_token_budget(areas_m2, fragment_name, selected_part_ids)
        counts_arr = np.asarray(surface_counts, dtype=np.int64)
        # Never request more unique tokens than surface points, so FPS returns
        # duplicate-free indices.
        token_budget = np.minimum(token_budget, counts_arr)
        if np.any(token_budget <= 0):
            raise ValueError(
                f"Empty token budget for a part of fragment '{fragment_name}': "
                f"budgets={token_budget.tolist()} surface_counts={counts_arr.tolist()}."
            )

        rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))

        token_points: list[np.ndarray] = []
        token_normals: list[np.ndarray] = []
        token_indices: list[np.ndarray] = []
        offset = 0
        pool_size = self.hunyuan_fps_candidate_pool_size
        for pts, normals, k in zip(surface_points, surface_normals, token_budget.tolist()):
            pts = np.asarray(pts, dtype=np.float32)
            normals = np.asarray(normals, dtype=np.float32)
            n = int(pts.shape[0])
            k = int(k)
            candidate_idx = None
            fps_points = pts
            if 0 < pool_size < n:
                candidate_idx = rng.permutation(n)[: max(pool_size, k)]
                fps_points = pts[candidate_idx]
            _, local_idx = _farthest_point_sample(fps_points, k, rng, return_indices=True)
            if candidate_idx is not None:
                local_idx = candidate_idx[local_idx]
            token_points.append(pts[local_idx])
            token_normals.append(normals[local_idx])
            token_indices.append((offset + local_idx).astype(np.int64))
            offset += n

        total_surface = int(counts_arr.sum())
        overlap_threshold = np.sqrt(2.0 * total_area_m2 / float(total_surface) + 1e-4)
        total_tokens = int(token_budget.sum())
        hex_cell_denominator = 3.0 * np.sqrt(3.0)
        # Mean inter-token spacing under hexagonal packing of the surface (metres).
        dynamic_radius = self.hunyuan_token_radius_margin * np.sqrt(
            2.0 * total_area_m2 / (hex_cell_denominator * max(total_tokens, 1))
        )
        if not np.isfinite(dynamic_radius) or dynamic_radius <= 0.0:
            raise ValueError(f"Computed invalid Hunyuan token radius: {dynamic_radius}.")

        return {
            "index": index,
            "name": fragment_name,
            "num_parts": len(surface_points),
            "selected_part_ids": selected_part_ids.astype(np.int64),
            "pointclouds_gt": token_points,
            "pointclouds_normals_gt": token_normals,
            "token_surface_indices_gt": np.concatenate(token_indices).astype(np.int64),
            "surface_points_gt": surface_points,
            "surface_normals_gt": surface_normals,
            "surface_sharp_flags_gt": surface_flags,
            "surface_points_per_part_gt": counts_arr,
            "surface_area_per_part_gt": np.asarray(surface_areas, dtype=np.float32),
            "overlap_threshold": np.array(overlap_threshold, dtype=np.float32),
            "token_radius": np.array(dynamic_radius, dtype=np.float32),
        }

    def _load_from_h5(self, name: str, index: int) -> dict:
        group = _get_fragment_part_group(self._get_h5_file()[name])
        all_parts = sorted(list(group.keys()), key=_numeric_key)
        selected_part_ids = self._resolve_selected_part_ids(name, len(all_parts))
        parts = [all_parts[int(i)] for i in selected_part_ids.tolist()]
        meshes = list(self.pool.map(lambda p: _load_mesh_from_h5(group, p), parts))
        pcs, pns, thr = self._sample_points(meshes)
        return {
            "index": index,
            "name": name,
            "num_parts": len(parts),
            "selected_part_ids": selected_part_ids.astype(np.int64),
            "pointclouds_gt": pcs,
            "pointclouds_normals_gt": pns,
            "overlap_threshold": thr,
        }

    def _sample_points(self, meshes: list[trimesh.Trimesh]) -> tuple[list[np.ndarray], list[np.ndarray], float]:
        """Sample points (and normals) from meshes."""

        # Handle non-mesh dataset (e.g., ModelNet)
        if not hasattr(meshes[0], "faces") or any(m.faces.shape[0] == 0 for m in meshes):
            pcs, pns = [], []
            n_parts = len(meshes)
            for m in meshes:
                cnt = self.num_points_to_sample // n_parts
                idx = np.random.choice(len(m.vertices), cnt, replace=True)
                pcs.append(m.vertices[idx])
                pns.append(
                    m.vertex_normals[idx] if m.vertex_normals is not None else np.zeros((cnt, 3))
                )
            overlap_thr = 0.05  # TODO: move to config
            return pcs, pns, overlap_thr

        # Allocate sampling counts by area
        areas = np.array([m.area for m in meshes])
        total_area = areas.sum()
        base = self.min_points_per_part

        remaining_points = self.num_points_to_sample - base * len(meshes)
        counts = (base + (remaining_points * (areas / total_area)).astype(int)).tolist()
        diff = self.num_points_to_sample - sum(counts)
        counts[np.argmax(counts)] += diff

        def _proc_mesh(args):
            mesh, cnt = args
            pts, fidx = sample_points_poisson(mesh, cnt)
            if len(pts) < cnt:
                extra, eidx = trimesh.sample.sample_surface(mesh, cnt - len(pts))
                pts = np.vstack((pts, extra))
                fidx = np.concatenate((fidx, eidx))
            return pts[:cnt], mesh.face_normals[fidx[:cnt]]

        sampled = list(self.pool.map(_proc_mesh, zip(meshes, counts)))
        pcs, pns = zip(*sampled)
        overlap_thr = np.sqrt(2 * total_area / self.num_points_to_sample + 1e-4)
        return list(pcs), list(pns), overlap_thr
    
    def _make_y_up(self, pts_gt: np.ndarray, pns_gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A simple transform to change the up axis of the point cloud. 

        Args:
            pts_gt: Point cloud coordinates of shape (N, 3).
            pns_gt: Point cloud normals of shape (N, 3).

        Returns:
            pts_gt: Point cloud coordinates of shape (N, 3).
            pns_gt: Point cloud normals of shape (N, 3).
        """
        if self.up_axis == "y":
            return pts_gt, pns_gt
        elif self.up_axis == "z":
            return pts_gt[:, [0, 2, 1]], pns_gt[:, [0, 2, 1]]
        elif self.up_axis == "x":
            return pts_gt[:, [1, 0, 2]], pns_gt[:, [1, 0, 2]]
        else:
            raise ValueError(f"Invalid up axis: {self.up_axis}")

    @staticmethod
    def _bbox_extent(points: np.ndarray) -> float:
        points = np.asarray(points)
        if int(points.shape[0]) == 0:
            return 0.0
        return float(np.max(points.max(axis=0) - points.min(axis=0)))

    @classmethod
    def _part_observable_scale(
        cls,
        points: np.ndarray,
        counts: np.ndarray,
        *,
        mode: str,
        robust_part_union_weight: float = 1.0,
    ) -> float:
        if mode == "object_bbox":
            return float(np.max(np.abs(points)))

        counts = np.asarray(counts, dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        parts = [
            points[int(offsets[i]) : int(offsets[i + 1])]
            for i in range(int(counts.shape[0]))
            if int(counts[i]) > 0
        ]
        if not parts:
            return 1.0

        largest_part_extent = max(cls._bbox_extent(part) for part in parts)
        if mode == "largest_part_bbox":
            return float(largest_part_extent)
        if mode == "robust_part_bbox":
            centered_parts = []
            for part in parts:
                center = 0.5 * (part.min(axis=0) + part.max(axis=0))
                centered_parts.append(part - center)
            centered_union_extent = cls._bbox_extent(np.concatenate(centered_parts, axis=0))
            return float(max(largest_part_extent, float(robust_part_union_weight) * centered_union_extent))
        raise ValueError(f"Unsupported scale mode: {mode}")

    def _load_real_world_scale_map(self) -> dict[str, float]:
        if not self.real_world_scale_enabled:
            return {}
        if self.dataset_name not in self.real_world_scale_datasets:
            return {}
        if not self.real_world_scale_csv_path:
            raise ValueError("real_world_scale.enabled=true requires real_world_scale.csv_path.")
        # "{dataset}" in csv_path resolves per dataset (e.g. .../{dataset}_real_world_sizes.csv),
        # so multi-dataset runs don't need a manually merged CSV.
        csv_path = Path(str(self.real_world_scale_csv_path).replace("{dataset}", self.dataset_name))
        if not csv_path.exists():
            raise FileNotFoundError(f"Real-world scale CSV not found: {csv_path}")
        scale_by_name: dict[str, float] = {}
        with csv_path.open("r", newline="") as handle:
            reader = csv.DictReader(handle)
            if "name" not in (reader.fieldnames or []) or "object_longest_dim_m" not in (reader.fieldnames or []):
                raise ValueError(
                    "Real-world scale CSV must contain columns 'name' and 'object_longest_dim_m'. "
                    f"Found columns: {reader.fieldnames}."
                )
            for row in reader:
                name = str(row["name"])
                value = float(row["object_longest_dim_m"])
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(f"Invalid object_longest_dim_m={value} for sample {name!r}.")
                scale_by_name[name] = value
        logger.info(
            "Loaded %d real-world scale entries for dataset '%s' from %s.",
            len(scale_by_name),
            self.dataset_name,
            csv_path,
        )
        return scale_by_name

    def _real_world_scale_for_sample(self, sample_name: str) -> float:
        if not self._real_world_scale_by_name:
            if self.scale_mode == "real_world":
                raise ValueError(
                    "scale_mode='real_world' requires real_world_scale.enabled=true and this "
                    f"dataset ({self.dataset_name!r}) to be listed in real_world_scale.datasets."
                )
            return 1.0
        if sample_name not in self._real_world_scale_by_name:
            raise KeyError(
                f"Missing real-world scale for sample {sample_name!r} in {self.real_world_scale_csv_path}."
            )
        return float(self._real_world_scale_by_name[sample_name])

    @staticmethod
    def _scale_coordinate_arrays(factor: float, *arrays: np.ndarray | None) -> None:
        for arr in arrays:
            if arr is not None:
                arr *= factor

    @staticmethod
    def _shift_coordinate_arrays(offset: np.ndarray, *arrays: np.ndarray | None) -> None:
        for arr in arrays:
            if arr is not None and int(arr.shape[0]) > 0:
                arr += offset

    @staticmethod
    def _rotate_coordinate_arrays(matrix: np.ndarray, *arrays: np.ndarray | None) -> None:
        """Right-multiply every stream by `matrix` in place (points @ matrix)."""
        for arr in arrays:
            if arr is not None and int(arr.shape[0]) > 0:
                arr[:] = arr @ matrix

    def _sample_stable_pose_matrix(
        self,
        sample_index: int,
        *clouds: np.ndarray | None,
        surface_stream: tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray | None, list[np.ndarray]]:
        """Choose a resting placement for this object.

        Returns ``(M, alternatives)``: ``M`` is the matrix for ``points @ M`` (None keeps
        the object as it is) and ``alternatives`` the rotations ``R_k`` (``points @ R_k.T``
        convention, same as ``rotation_to_floor``) of the other resting faces that tie
        with the chosen one; empty in 'sampled' mode.

        The hull comes from the densest stream available: a sampled cloud can only
        under-estimate the contact polygon, so the placements it proposes are always
        real resting faces (measured precision 1.00 on gso) -- it just misses some,
        and a fresh point sample each epoch misses different ones.

        ``surface_stream`` = (points, sharp_flags, counts_per_part, areas_per_part)
        of the surface stream, used for the area-weighted centre of mass when the
        stream is the hull source.
        """
        source = None
        for cloud in clouds:
            if cloud is not None and int(cloud.shape[0]) >= 4:
                if source is None or int(cloud.shape[0]) > int(source.shape[0]):
                    source = cloud
        if source is None:
            return None, []
        rng = (
            np.random.default_rng(self._eval_mesh_seed(sample_index, 40_000))
            if self.split != "train"
            else None
        )
        center_of_mass = None
        if self.stable_pose_center_of_mass == "area_weighted_uniform":
            if surface_stream is None or surface_stream[0] is not source:
                raise ValueError(
                    "stable_poses.center_of_mass='area_weighted_uniform' needs the surface "
                    "stream (points, sharp flags, per-part counts and areas) as the hull source."
                )
            center_of_mass = area_weighted_centroid(*surface_stream)
        if self.stable_pose_mode == "most_stable":
            poses = most_stable_pose(
                source,
                center_of_mass=center_of_mass,
                min_tip_angle_deg=self.stable_pose_min_tip_angle_deg,
                alternative_tol_deg=self.stable_pose_alternative_tol_deg,
                max_poses=self.stable_pose_max_poses,
                max_hull_points=self.stable_pose_max_hull_points,
                rng=rng,
                ranking=self.stable_pose_ranking,
                coplanar_tol=self.stable_pose_coplanar_tol,
                alternative_min_tip_deg=self.stable_pose_alternative_min_tip_deg,
            )
            if poses is None:
                return None, []
            downs, _tips = poses
            rotations = [rotation_to_floor(down) for down in downs]
            return rotations[0].T, rotations[1:]
        rotation = sample_pose_rotation(
            source,
            min_tip_angle_deg=self.stable_pose_min_tip_angle_deg,
            temperature=self.stable_pose_temperature,
            canonical_prob=self.stable_pose_canonical_prob,
            max_poses=self.stable_pose_max_poses,
            max_hull_points=self.stable_pose_max_hull_points,
            rng=rng,
            center_of_mass=center_of_mass,
            ranking=self.stable_pose_ranking,
            coplanar_tol=self.stable_pose_coplanar_tol,
        )
        return (None if rotation is None else rotation.T), []

    @staticmethod
    def _support_floor_distance(points: np.ndarray, counts: np.ndarray, max_parts: int) -> np.ndarray:
        distances = np.full((int(max_parts),), np.inf, dtype=np.float32)
        if int(points.shape[0]) == 0:
            return distances
        floor_y = float(np.min(points[:, 1]))
        offsets = np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])
        for part_idx in range(min(int(counts.shape[0]), int(max_parts))):
            st, ed = int(offsets[part_idx]), int(offsets[part_idx + 1])
            if ed <= st:
                continue
            distances[part_idx] = float(np.min(points[st:ed, 1]) - floor_y)
        return distances

    @staticmethod
    def _largest_floor_adjacent_part(
        counts: np.ndarray,
        support_floor_distance: np.ndarray,
        floor_tolerance: float = 0.0,
    ) -> int:
        counts = np.asarray(counts, dtype=np.int64)
        distances = np.asarray(support_floor_distance, dtype=np.float32)[: int(counts.shape[0])]
        finite = np.isfinite(distances)
        if not finite.any():
            return int(np.argmax(counts))
        floor_distance = float(distances[finite].min())
        # Every part whose lowest point is within the tolerance band of the floor
        # counts as floor-adjacent; without it, exact float equality would almost
        # always leave a single candidate (the part that happens to dangle lowest).
        floor_candidates = finite & (distances <= floor_distance + max(float(floor_tolerance), 0.0))
        if not floor_candidates.any():
            return int(np.argmax(counts))
        candidate_ids = np.flatnonzero(floor_candidates)
        return int(candidate_ids[np.argmax(counts[candidate_ids])])

    def _select_anchor_idx(
        self,
        counts: np.ndarray,
        support_floor_distance: np.ndarray,
        object_height: float = 0.0,
        areas: np.ndarray | None = None,
    ) -> int:
        if self.anchor_selection_mode == "largest_area" and areas is not None:
            # Point counts saturate at the token cap, so large parts tie and argmax
            # falls back to the part index. Surface area ranks them the way the
            # model sees them (part-extent embedding = sqrt(area)).
            areas = np.asarray(areas, dtype=np.float64)[: int(np.asarray(counts).shape[0])]
            if int(areas.shape[0]) == int(np.asarray(counts).shape[0]) and float(areas.max(initial=0.0)) > 0.0:
                return int(np.argmax(areas))
        if self.anchor_selection_mode == "largest_floor_adjacent":
            # Scale-invariant band: 2% of the object's height, valid in any
            # coordinate regime (meters or normalized units).
            return self._largest_floor_adjacent_part(
                counts, support_floor_distance, floor_tolerance=0.02 * max(float(object_height), 0.0)
            )
        return int(np.argmax(counts))

    def _transform(self, data: dict) -> dict:
        """Apply scaling, rotation, centering, shuffling, and padding."""

        pcs_gt = data["pointclouds_gt"]
        pns_gt = data["pointclouds_normals_gt"]
        surface_points_gt = data.get("surface_points_gt", None)
        surface_normals_gt = data.get("surface_normals_gt", None)
        surface_sharp_flags_gt = data.get("surface_sharp_flags_gt", None)
        surface_points_per_part_gt = data.get("surface_points_per_part_gt", None)
        surface_area_per_part_gt = data.get("surface_area_per_part_gt", None)
        token_surface_indices_gt = data.get("token_surface_indices_gt", None)
        n_parts = data["num_parts"]

        counts = np.array([len(pc) for pc in pcs_gt])
        offsets = np.concatenate([[0], np.cumsum(counts)])
        pts_gt = np.concatenate(pcs_gt)
        normals_gt = np.concatenate(pns_gt)
        surface_points = (
            np.concatenate(surface_points_gt, axis=0).astype(np.float32, copy=False)
            if surface_points_gt is not None
            else None
        )
        surface_normals = (
            np.concatenate(surface_normals_gt, axis=0).astype(np.float32, copy=False)
            if surface_normals_gt is not None
            else None
        )
        surface_sharp_flags = (
            np.concatenate(surface_sharp_flags_gt, axis=0).astype(np.float32, copy=False)
            if surface_sharp_flags_gt is not None
            else None
        )
        surface_counts = (
            np.asarray(surface_points_per_part_gt, dtype=np.int64)
            if surface_points_per_part_gt is not None
            else None
        )
        surface_areas = (
            np.asarray(surface_area_per_part_gt, dtype=np.float32)
            if surface_area_per_part_gt is not None
            else None
        )
        token_surface_indices = (
            np.asarray(token_surface_indices_gt, dtype=np.int64).copy()
            if token_surface_indices_gt is not None
            else None
        )
        if surface_counts is not None:
            if int(surface_counts.shape[0]) != int(n_parts):
                raise ValueError(
                    "Surface part count mismatch: "
                    f"keypoints={n_parts}, surface={int(surface_counts.shape[0])}."
                )
            surface_total = int(surface_counts.sum())
            if surface_points is None or int(surface_points.shape[0]) != surface_total:
                raise ValueError(
                    "Surface point count mismatch with surface_points_per_part: "
                    f"points={0 if surface_points is None else int(surface_points.shape[0])}, "
                    f"sum={surface_total}."
                )
            if surface_normals is None or surface_normals.shape != surface_points.shape:
                raise ValueError(
                    "Surface normals must match surface point shape, got "
                    f"{None if surface_normals is None else surface_normals.shape} vs "
                    f"{surface_points.shape}."
                )
            if (
                surface_sharp_flags is None
                or int(surface_sharp_flags.shape[0]) != surface_total
                or int(surface_sharp_flags.shape[-1]) != 1
            ):
                raise ValueError(
                    "Surface sharp flags must have shape (N, 1), got "
                    f"{None if surface_sharp_flags is None else surface_sharp_flags.shape}."
                )
            if surface_areas is None or int(surface_areas.shape[0]) != int(n_parts):
                raise ValueError(
                    "surface areas must have shape (num_parts,), got "
                    f"{None if surface_areas is None else surface_areas.shape}."
                )
        if token_surface_indices is not None:
            if surface_counts is None:
                raise ValueError("token_surface_indices_gt requires the surface_* side channel.")
            if int(token_surface_indices.shape[0]) != int(counts.sum()):
                raise ValueError(
                    "token_surface_indices_gt count mismatch with keypoints: "
                    f"{int(token_surface_indices.shape[0])} vs {int(counts.sum())}."
                )
            if (
                int(token_surface_indices.min(initial=0)) < 0
                or int(token_surface_indices.max(initial=-1)) >= int(surface_counts.sum())
            ):
                raise ValueError(
                    "token_surface_indices_gt out of bounds for the surface stream: "
                    f"max={int(token_surface_indices.max(initial=-1))} vs "
                    f"total={int(surface_counts.sum())}."
                )

        radius_scale_factor = 1.0
        pre_normalized = bool(data.get("pre_normalized", False))
        if not pre_normalized:
            # Global centering
            _, global_center = center_pcd(pts_gt)
            pts_gt = pts_gt - global_center
            if surface_points is not None:
                surface_points = surface_points - global_center

            # Rotate point clouds to y-up
            pts_gt, normals_gt = self._make_y_up(pts_gt, normals_gt)
            if surface_points is not None:
                surface_points, surface_normals = self._make_y_up(
                    surface_points,
                    surface_normals,
                )

            # Scale point clouds and apply random scaling.
            real_world_scale = self._real_world_scale_for_sample(str(data["name"]))
            if self.scale_mode == "real_world":
                # Coordinates are already in meters.
                radius_scale_factor = 1.0
                scale = real_world_scale
            else:
                scale = self._part_observable_scale(
                    pts_gt,
                    counts,
                    mode=self.scale_mode,
                    robust_part_union_weight=self.robust_part_union_weight,
                )
                scale = max(float(scale), 1e-8)
                if self.random_scale_range is not None:
                    scale *= np.random.uniform(*self.random_scale_range)
                if not self.use_online_hunyuan_tokens:
                    # Online hunyuan consumes the real-world size at load time
                    # (metric budgets/radii); dividing here would cancel the
                    # normalization and leave coordinates in meters.
                    scale /= real_world_scale
                radius_scale_factor = 1.0 / scale
                self._scale_coordinate_arrays(
                    radius_scale_factor,
                    pts_gt,
                    surface_points,
                )
        else:
            real_world_scale = self._real_world_scale_for_sample(str(data["name"]))
            if self.scale_mode == "real_world":
                radius_scale_factor = 1.0
                scale = real_world_scale
            else:
                scale = 1.0
                if self.random_scale_range is not None:
                    scale *= np.random.uniform(*self.random_scale_range)
                scale /= real_world_scale
                radius_scale_factor = 1.0 / scale
            self._scale_coordinate_arrays(
                radius_scale_factor,
                pts_gt,
                surface_points,
            )

        coordinate_scale_multiplier = float(self.coordinate_scale_multiplier)
        if coordinate_scale_multiplier != 1.0:
            self._scale_coordinate_arrays(
                coordinate_scale_multiplier,
                pts_gt,
                surface_points,
            )
        geometry_scale_factor = float(radius_scale_factor) * float(coordinate_scale_multiplier)

        common_floor_enabled = bool(getattr(self, "common_floor_enabled", False))

        # Stand the object on one of its stable resting faces. This has to happen
        # before the floor shift and before anchor selection: it changes which parts
        # touch the floor, and therefore which part becomes the anchor. It also lands
        # after normalisation, so the same object normalises identically in every pose.
        pose_matrix = None
        pose_alternatives: list[np.ndarray] = []
        pose_active = self.stable_poses_enabled and (
            self.split == "train" or self.stable_pose_apply_to_val
        )
        if pose_active and int(pts_gt.shape[0]) > 0:
            pose_matrix, pose_alternatives = self._sample_stable_pose_matrix(
                int(data["index"]),
                pts_gt,
                surface_points,
                surface_stream=(
                    (surface_points, surface_sharp_flags, surface_counts, surface_areas)
                    if surface_points is not None and surface_counts is not None
                    else None
                ),
            )
            if pose_matrix is not None:
                self._rotate_coordinate_arrays(
                    pose_matrix,
                    pts_gt,
                    normals_gt,
                    surface_points,
                    surface_normals,
                )

        floor_y = 0.0
        if common_floor_enabled and int(pts_gt.shape[0]) > 0:
            floor_y = float(np.min(pts_gt[:, 1]))
            floor_offset = np.asarray([0.0, -floor_y, 0.0], dtype=pts_gt.dtype)
            self._shift_coordinate_arrays(
                floor_offset,
                pts_gt,
                surface_points,
            )

        support_floor_distance = self._support_floor_distance(pts_gt, counts, self.max_parts)
        if not bool(getattr(self, "floor_edges", True)):
            # Scenes without a floor (common_floor.floor_edges=false): the distance to
            # the object's own lowest point is not a contact with anything, so emit no
            # floor edges (non-finite = invalid in the structural targets).
            floor_edge_distance = np.full_like(support_floor_distance, np.inf)
        else:
            floor_edge_distance = support_floor_distance
        anchor = np.zeros(self.max_parts, bool)
        object_height = float(pts_gt[:, 1].max() - pts_gt[:, 1].min()) if int(pts_gt.shape[0]) > 0 else 0.0
        anchor_idx = self._select_anchor_idx(
            counts, support_floor_distance, object_height, areas=surface_areas
        )
        anchor[anchor_idx] = True

        if self.center_on_anchor:
            # Reference part locked: shift every stream so the anchor's centroid is the
            # origin. The global rotation below is about the origin, so it stays there,
            # and the per-part step then finds pivot == shift for the anchor and stores
            # the identity pose (rotation I, translation 0).
            st_a, ed_a = int(offsets[anchor_idx]), int(offsets[anchor_idx + 1])
            if ed_a > st_a:
                _, anchor_center = center_pcd(pts_gt[st_a:ed_a])
                self._shift_coordinate_arrays(
                    -np.asarray(anchor_center, dtype=pts_gt.dtype),
                    pts_gt,
                    surface_points,
                )

        # Initial global rotation to remove the pose prior (e.g., y-up) during training.
        # With common_floor, a yaw-only rotation optionally removes the dataset's
        # canonical heading while keeping gravity alignment (and the floor) intact.
        yaw_matrix = np.eye(3)
        if self.split == "train" and not common_floor_enabled:
            pts_gt, normals_gt, init_rot = rotate_pcd(pts_gt, normals_gt)
        elif self.split == "train" and common_floor_enabled:
            yaw_rot = Rotation.from_rotvec([0.0, np.random.uniform(0.0, 2.0 * np.pi), 0.0])
            pts_gt = yaw_rot.apply(pts_gt)
            normals_gt = yaw_rot.apply(normals_gt)
            init_rot = yaw_rot.inv().as_matrix()
            yaw_matrix = yaw_rot.as_matrix()
        else:
            init_rot = None
        if init_rot is not None:
            if surface_points is not None:
                surface_points = surface_points @ init_rot
                surface_normals = surface_normals @ init_rot
        else:
            init_rot = np.eye(3)
        if pose_matrix is not None:
            # Streams were rotated by the pose first, then by init_rot.
            init_rot = pose_matrix @ init_rot

        # Alternative resting poses, expressed in the final (floored, yawed) frame so a
        # loss can rebuild them from pointclouds_gt alone: with the chosen pose R_0,
        # alternative R_k, train yaw Y and the pre-floor origin at pivot p, the object
        # in pose k is (x_gt - p) @ Q_k.T + p re-floored, Q_k = Y R_k R_0^T Y^T.
        # Scene composition drops init_rotation, so this is the only place that
        # knows R_0 and Y. Emitted only in 'most_stable' mode.
        if self.stable_pose_mode == "most_stable":
            # pose_matrix is R_0^T (applied as points @ M); without a pose R_0 = I.
            rotation_0 = np.eye(3) if pose_matrix is None else pose_matrix.T
            q_list = [
                yaw_matrix @ rotation_k @ rotation_0.T @ yaw_matrix.T for rotation_k in pose_alternatives
            ]
            pose_alternative_rotations = np.zeros((self.stable_pose_max_poses, 3, 3), dtype=np.float32)
            for k, q in enumerate(q_list[: self.stable_pose_max_poses]):
                pose_alternative_rotations[k] = q
            pose_alternative_count = int(min(len(q_list), self.stable_pose_max_poses))
            pose_pivot = np.asarray([0.0, -floor_y, 0.0], dtype=np.float32)
        else:
            pose_alternative_rotations = None
            pose_alternative_count = 0
            pose_pivot = None

        pts, normals = pts_gt.copy(), normals_gt.copy()
        surface_points_transformed = surface_points.copy() if surface_points is not None else None
        surface_normals_transformed = surface_normals.copy() if surface_normals is not None else None
        surface_offsets = (
            np.concatenate([[0], np.cumsum(surface_counts)]) if surface_counts is not None else None
        )

        def _tilt_source_part(part: np.ndarray, norms: np.ndarray):
            rot = _sample_tilt_rotation(self.anchor_tilt_max_deg, None)
            return rot.apply(part), rot.apply(norms), rot.inv().as_matrix()

        def _proc_part(i):
            """Process one part: place, rotate, and shuffle."""
            st, ed = offsets[i], offsets[i+1]

            # Each part is expressed relative to a pivot, rotated about it, and placed
            # with that pivot at `shift`; `trans` inverts that, so the invariant
            # pointclouds_gt == pointclouds @ rot.T + trans holds for any pivot.
            #
            # In anchor-free mode (default):
            #     - Non-anchor parts pivot on their centroid and land at the origin
            #       (centered), plus a random rotation.
            #     - The anchor pivots on its footprint on the common floor and stays
            #       there, so it is observed at the object's true place on the y=0
            #       plane. anchor_orientation picks its rotation about that footprint:
            #       'keep' leaves it at the GT pose, 'tilt_only'/'free' rotate it, which
            #       may push part of it through the floor. 'unposed' treats it like a
            #       non-anchor part instead (centred at the origin, random rotation).
            #
            # In anchor-fixed mode (align with GARF):
            #     - Only center and additionally randomly rotate the non-anchor parts. 
            #     * Note: In anchor-fixed mode, the anchor part's pose in the CoM frame of the GT point cloud is given.

            shift = np.zeros(3)
            if self.anchor_free:
                part, pivot = center_pcd(pts_gt[st:ed])
                if i != anchor_idx or self.anchor_orientation == "unposed":
                    # 'unposed': nothing about the anchor is observed, not even where
                    # it stands; it stays flagged only as the gauge part for metrics.
                    part, norms, rot = rotate_pcd(part, normals_gt[st:ed])
                else:
                    if common_floor_enabled:
                        # Re-express the anchor about its floor footprint instead of
                        # its centroid, and leave it standing there.
                        shift = np.array([pivot[0], 0.0, pivot[2]])
                        part = part + (pivot - shift)
                        pivot = shift
                    if self.anchor_orientation == "tilt_only":
                        part, norms, rot = _tilt_source_part(part, normals_gt[st:ed])
                        part = part + shift
                    elif self.anchor_orientation == "free":
                        part, norms, rot = rotate_pcd(part, normals_gt[st:ed])
                        part = part + shift
                    else:
                        rot = np.eye(3)
                        norms = normals_gt[st:ed]
                        # Same identity shortcut as _apply_part_transform: a kept anchor
                        # standing on its footprint is the GT anchor, exactly.
                        part = pts_gt[st:ed] if np.array_equal(pivot, shift) else part + shift
            else:
                if i != anchor_idx:
                    part, pivot = center_pcd(pts_gt[st:ed])
                    part, norms, rot = rotate_pcd(part, normals_gt[st:ed])
                else:
                    part = pts_gt[st:ed]
                    pivot = np.zeros(3)
                    rot = np.eye(3)
                    norms = normals_gt[st:ed]
            trans = _part_translation(pivot, rot, shift)

            # Random shuffle point order
            _order = np.random.permutation(len(part))
            pts[st: ed] = part[_order]
            normals[st: ed] = norms[_order]
            pts_gt[st:ed] = pts_gt[st:ed][_order]
            normals_gt[st:ed] = normals_gt[st:ed][_order]
            if token_surface_indices is not None:
                token_surface_indices[st:ed] = token_surface_indices[st:ed][_order]
            if surface_offsets is not None:
                ss_st, ss_ed = surface_offsets[i], surface_offsets[i + 1]
                surface_points_transformed[ss_st:ss_ed] = _apply_part_transform(
                    surface_points_transformed[ss_st:ss_ed], pivot, rot, shift)
                surface_normals_transformed[ss_st:ss_ed] = (
                    surface_normals_transformed[ss_st:ss_ed] @ rot)
            return rot, trans

        results = list(self.pool.map(_proc_part, range(n_parts)))
        rots, trans = zip(*results)

        # Padding to max_parts
        pts_per_part = pad_data(counts, self.max_parts)
        rots = pad_data(np.stack(rots), self.max_parts)
        trans = pad_data(np.stack(trans), self.max_parts)

        # In anchor-fixed mode (align with GARF), the anchor's motion is fixed.
        if not self.anchor_free:
            assert np.allclose(rots[anchor_idx], np.eye(3)), f"rots[anchor_idx] is not the identity matrix: {rots[anchor_idx]}"
            assert np.allclose(trans[anchor_idx], np.zeros(3)), f"trans[anchor_idx] is not the zero vector: {trans[anchor_idx]}"

            # Select extra parts if multi_anchor is enabled
            multi_anchor_draw = np.random.rand()
            if self.multi_anchor and n_parts > 2 and multi_anchor_draw > 1 / n_parts:
                total_point_count = int(counts.sum())
                candidates = counts[:n_parts] > total_point_count * 0.05
                candidates[anchor_idx] = False
                if candidates.any():
                    high = min(candidates.sum() + 1, n_parts - 1)
                    extra_n = np.random.randint(1, high)
                    extra_idx = np.random.choice(np.where(candidates)[0], extra_n, replace=False)
                    anchor[extra_idx] = True
                    rots[extra_idx] = np.eye(3)
                    trans[extra_idx] = np.zeros(3)

        # Broadcast anchor flag to a per-point boolean mask
        total_point_count = int(counts.sum())
        anchor_mask = np.zeros(total_point_count, bool)
        for i in range(n_parts):
            if anchor[i]:
                st, ed = offsets[i], offsets[i + 1]
                anchor_mask[st:ed] = True
        
        results = {}
        for key in ["index", "name"]:
            results[key] = data[key]
        results["overlap_threshold"] = (
            np.asarray(data["overlap_threshold"], dtype=np.float32) * geometry_scale_factor
        ).astype(np.float32)
        if "selected_part_ids" in data:
            results["selected_part_ids"] = np.asarray(data["selected_part_ids"], dtype=np.int64)

        results["dataset_name"] = self.dataset_name
        results["num_parts"] = n_parts
        results["pointclouds"] = pts.astype(np.float32)
        results["pointclouds_gt"] = pts_gt.astype(np.float32)
        results["pointclouds_normals"] = normals.astype(np.float32)
        results["pointclouds_normals_gt"] = normals_gt.astype(np.float32)
        results["rotations"] = rots.astype(np.float32)
        results["translations"] = trans.astype(np.float32)
        results["points_per_part"] = pts_per_part.astype(np.int64)
        results["support_floor_distance"] = floor_edge_distance.astype(np.float32)
        results["scales"] = np.array(scale / coordinate_scale_multiplier, dtype=np.float32)
        # Coordinate-unnormalize factor: multiplying pointclouds_gt (as stored above) by
        # this recovers real/comparable meters. Unlike `scales` (an absolute-size signal
        # fed to the model's scale embedding, which for scale_mode='real_world' equals
        # real_world_scale even though coordinates were never rescaled), this is derived
        # directly from the factor actually applied to the coordinate arrays, so it is
        # correct for every scale_mode without special-casing.
        results["coord_unscale"] = np.array(1.0 / geometry_scale_factor, dtype=np.float32)
        results["coordinate_scale_multiplier"] = np.array(coordinate_scale_multiplier, dtype=np.float32)
        if self._real_world_scale_by_name:
            results["real_world_scale_m"] = np.array(
                self._real_world_scale_for_sample(str(data["name"])),
                dtype=np.float32,
            )
        results["anchor_parts"] = anchor.astype(bool)
        results["anchor_indices"] = anchor_mask.astype(bool)
        results["init_rotation"] = init_rot.astype(np.float32)
        if pose_alternative_rotations is not None:
            results["pose_alternatives"] = pose_alternative_rotations.astype(np.float32)
            results["pose_alternative_count"] = np.array(pose_alternative_count, dtype=np.int64)
            results["pose_pivot"] = pose_pivot.astype(np.float32)
        if surface_counts is not None:
            results["surface_points"] = surface_points_transformed.astype(np.float32)
            results["surface_normals"] = surface_normals_transformed.astype(np.float32)
            results["surface_sharp_flags"] = surface_sharp_flags.astype(np.float32)
            results["surface_points_per_part"] = pad_data(surface_counts, self.max_parts).astype(np.int64)
            results["surface_area_per_part"] = pad_data(surface_areas, self.max_parts).astype(np.float32)
        if token_surface_indices is not None:
            results["token_surface_indices"] = token_surface_indices.astype(np.int64)
        if data.get("token_radius", None) is not None:
            token_radius = float(np.asarray(data["token_radius"]).reshape(-1)[0])
            token_radius *= geometry_scale_factor
            results["token_radius"] = np.array(token_radius, dtype=np.float32)
        return results

    def __del__(self):
        h5_file = getattr(self, "_h5_file", None)
        if h5_file is not None:
            h5_file.close()
        surface_cache_file = getattr(self, "_surface_cache_file", None)
        if surface_cache_file is not None:
            surface_cache_file.close()
        pool = getattr(self, "pool", None)
        if pool is not None:
            pool.shutdown()


if __name__ == "__main__":
    ds = PointCloudDataset(
        split="train",
        data_path="../dataset/ikea.hdf5",
        dataset_name="ikea",
    )
    sample = ds[0]
    for key, val in sample.items():
        if isinstance(val, np.ndarray):
            print(f"{key:<20} {val.shape}, {val.dtype}")
        else:
            print(f"{key:<20} {val}")

    # Sanity check for transformations
    n_parts = sample["num_parts"]
    pts_gt = sample["pointclouds_gt"]
    pts = sample["pointclouds"]
    pts_per_part = sample["points_per_part"]
    offsets = np.cumsum(pts_per_part)
    for i in range(n_parts):
        if not sample["anchor_parts"][i]:
            st, ed = offsets[i], offsets[i + 1]
            rot, trans = sample["rotations"][i], sample["translations"][i]
            pts_recovered = (pts[st:ed] @ rot.T) + trans
            assert np.allclose(pts_recovered, pts_gt[st:ed], atol=1e-6)
    print("Sanity check passed!")
