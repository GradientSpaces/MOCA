import logging
import math
from typing import List, Optional
import os
import hashlib

import h5py
import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from scipy.spatial.distance import cdist as scipy_cdist
from torch.utils.data import BatchSampler, ConcatDataset, DataLoader, Dataset, RandomSampler, Sampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data._utils.collate import default_collate

from .dataset import PointCloudDataset

logger = logging.getLogger("Data")


class _ChunkLengthRandomSampler(Sampler[int]):
    def __init__(self, data_source, chunk_size: int, seed: int | None = None):
        self.data_source = data_source
        self.chunk_size = max(1, int(chunk_size))
        self.seed = seed

    def __iter__(self):
        n = len(self.data_source)
        usable = n - (n % self.chunk_size)
        generator = torch.Generator().manual_seed(self.seed) if self.seed is not None else None
        yield from torch.randperm(n, generator=generator).tolist()[:usable]

    def __len__(self):
        n = len(self.data_source)
        return n - (n % self.chunk_size)


class _ChunkLengthSequentialSampler(Sampler[int]):
    def __init__(self, data_source, chunk_size: int):
        self.data_source = data_source
        self.chunk_size = max(1, int(chunk_size))

    def __iter__(self):
        usable = len(self)
        yield from range(usable)

    def __len__(self):
        n = len(self.data_source)
        return n - (n % self.chunk_size)


class _PointBudgetBatchSampler(BatchSampler):
    def __init__(
        self,
        sampler,
        point_counts: list[int] | None = None,
        max_points: int = 1,
        *,
        min_items_per_batch: int = 1,
        batch_size: int = 1,
        drop_last: bool = False,
    ):
        if not isinstance(sampler, Sampler):
            raise TypeError(
                "_PointBudgetBatchSampler expects a Sampler instance as first argument. "
                "Use the class method from_dataset() for convenience construction."
            )
        if point_counts is not None:
            self.point_counts = [max(1, int(count)) for count in point_counts]
        self.max_points = max(1, int(max_points))
        self.min_items_per_batch = max(1, int(min_items_per_batch))
        super().__init__(sampler, batch_size=1, drop_last=False)
        self._epoch_batches: list[list[int]] | None = None
        self._planned_epoch_batch_count: int | None = None
        self._effective_epoch_batch_count: int | None = None
        self._pinned_len: int | None = None
        # Tell Lightning how to reconstruct this with a new sampler.
        # Use object.__setattr__ to avoid Python's name mangling on dunder attrs.
        object.__setattr__(self, "__pl_saved_args", (sampler, point_counts, max_points))
        object.__setattr__(self, "__pl_saved_kwargs", {"min_items_per_batch": min_items_per_batch})
        object.__setattr__(self, "__pl_saved_default_kwargs", {"batch_size": 1, "drop_last": False})
        object.__setattr__(self, "__pl_saved_arg_names", ("sampler", "point_counts", "max_points"))
        self._debug_iter_index = 0

    @classmethod
    def from_dataset(
        cls,
        data_source,
        point_counts: list[int],
        max_points: int,
        *,
        shuffle: bool = False,
        min_items_per_batch: int = 1,
        seed: int | None = None,
    ):
        if len(point_counts) != len(data_source):
            raise ValueError(
                "Point-budget sampler expected one point count per dataset sample, "
                f"got {len(point_counts)} counts for dataset length {len(data_source)}."
            )
        if shuffle:
            generator = torch.Generator().manual_seed(seed) if seed is not None else None
            sampler = RandomSampler(data_source, generator=generator)
        else:
            sampler = SequentialSampler(data_source)
        return cls(sampler, point_counts, max_points, min_items_per_batch=min_items_per_batch)

    def _batches_for_order(self, order) -> list[list[int]]:
        batches: list[list[int]] = []
        batch: list[int] = []
        point_total = 0
        for idx in order:
            idx = int(idx)
            count = self.point_counts[idx]
            if batch and point_total + count > self.max_points:
                if len(batch) >= self.min_items_per_batch:
                    batches.append(batch)
                batch = []
                point_total = 0
            batch.append(idx)
            point_total += count
        if batch and len(batch) >= self.min_items_per_batch:
            batches.append(batch)
        return batches

    @staticmethod
    def _distributed_ready() -> bool:
        return dist.is_available() and dist.is_initialized()

    @staticmethod
    def _distributed_count_device() -> torch.device:
        backend = dist.get_backend()
        if str(backend).lower() == "nccl":
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @staticmethod
    def _distributed_rank() -> int:
        return dist.get_rank() if _PointBudgetBatchSampler._distributed_ready() else 0

    def _simulate_distributed_min_batch_count(self) -> int | None:
        """Compute the per-rank min batch count without a collective when possible."""
        if not isinstance(self.sampler, DistributedSampler):
            return None

        counts: list[int] = []
        epoch = int(getattr(self.sampler, "epoch", 0))
        for rank in range(int(self.sampler.num_replicas)):
            sampler = DistributedSampler(
                self.sampler.dataset,
                num_replicas=int(self.sampler.num_replicas),
                rank=rank,
                shuffle=bool(self.sampler.shuffle),
                seed=int(self.sampler.seed),
                drop_last=bool(self.sampler.drop_last),
            )
            sampler.set_epoch(epoch)
            counts.append(len(self._batches_for_order(sampler)))
        if not counts:
            return 0
        return min(counts)

    def _distributed_min_batch_count(self, local_count: int) -> int:
        simulated_count = self._simulate_distributed_min_batch_count()
        if simulated_count is not None:
            return int(simulated_count)
        if not self._distributed_ready():
            return int(local_count)

        count = torch.tensor(
            int(local_count),
            dtype=torch.int64,
            device=self._distributed_count_device(),
        )
        dist.all_reduce(count, op=dist.ReduceOp.MIN)
        return int(count.item())

    def _get_epoch_batches(self) -> list[list[int]]:
        if self._epoch_batches is None:
            batches = self._batches_for_order(self.sampler)
            planned_count = len(batches)
            effective_count = self._distributed_min_batch_count(planned_count)
            effective_count = max(0, min(int(effective_count), planned_count))
            self._planned_epoch_batch_count = planned_count
            self._effective_epoch_batch_count = effective_count

            truncated = batches[:effective_count]

            if self._pinned_len is None:
                self._pinned_len = len(truncated)

            if len(truncated) < self._pinned_len:
                deficit = self._pinned_len - len(truncated)
                padding = (truncated * ((deficit // len(truncated)) + 1))[:deficit] if truncated else []
                truncated = truncated + padding
                logger.warning(
                    "PointBudgetBatchSampler: rank=%d padded %d -> %d batches (deficit=%d)",
                    self._distributed_rank(), len(truncated) - deficit, self._pinned_len, deficit,
                )
            elif len(truncated) > self._pinned_len:
                excess = len(truncated) - self._pinned_len
                truncated = truncated[:self._pinned_len]
                logger.warning(
                    "PointBudgetBatchSampler: rank=%d truncated %d -> %d batches (dropped=%d)",
                    self._distributed_rank(), self._pinned_len + excess, self._pinned_len, excess,
                )

            self._epoch_batches = truncated
        return self._epoch_batches

    def __iter__(self):
        batches = self._get_epoch_batches()
        planned_count = (
            len(batches)
            if self._planned_epoch_batch_count is None
            else self._planned_epoch_batch_count
        )
        self._debug_iter_index += 1
        logger.info(
            "PointBudgetBatchSampler iter start: rank=%d iter=%d planned_batches=%d "
            "effective_batches=%d max_points=%d min_items_per_batch=%d",
            self._distributed_rank(),
            self._debug_iter_index,
            planned_count,
            len(batches),
            self.max_points,
            self.min_items_per_batch,
        )
        yielded = 0
        try:
            for batch in batches:
                yielded += 1
                yield batch
        finally:
            logger.info(
                "PointBudgetBatchSampler iter end: rank=%d iter=%d planned_batches=%d "
                "effective_batches=%d yielded_batches=%d exhausted=%s",
                self._distributed_rank(),
                self._debug_iter_index,
                planned_count,
                len(batches),
                yielded,
                yielded == len(batches),
            )
            self._epoch_batches = None
            self._planned_epoch_batch_count = None
            self._effective_epoch_batch_count = None

    def __len__(self):
        if self._pinned_len is not None:
            return self._pinned_len
        return len(self._get_epoch_batches())


def _pad_part_data(values: np.ndarray, max_parts: int, *, fill_value=0) -> np.ndarray:
    values = np.asarray(values)
    if int(values.shape[0]) > int(max_parts):
        raise ValueError(
            "Composed scene has more valid parts than data.max_parts. "
            f"Got {int(values.shape[0])} valid parts but max_parts={int(max_parts)}. "
            "Increase data.max_parts, e.g. data.max_parts=128 for Everyday scene-composition training."
        )
    out_shape = (int(max_parts), *values.shape[1:])
    out = np.full(out_shape, fill_value, dtype=values.dtype)
    out[: int(values.shape[0])] = values
    return out


def _pad_packed_point_arrays(batch: list[dict], key: str) -> torch.Tensor:
    arrays = [np.asarray(sample[key]) for sample in batch]
    max_len = max(int(array.shape[0]) for array in arrays)
    out_shape = (len(arrays), max_len, *arrays[0].shape[1:])
    out = np.zeros(out_shape, dtype=arrays[0].dtype)
    for idx, array in enumerate(arrays):
        out[idx, : int(array.shape[0])] = array
    return torch.from_numpy(out)


def dense_surface_collate_fn(batch: list[dict]):
    """default_collate for the dense pipeline plus padded surface_* keys.

    The per-sample surface arrays have variable total length
    (points-per-part x number of parts), so they cannot go through torch's
    default stacking; every other key collates as usual."""
    packed_keys = ("surface_points", "surface_normals", "surface_sharp_flags")
    rest = [{k: v for k, v in sample.items() if k not in packed_keys} for sample in batch]
    out = default_collate(rest)
    for key in packed_keys:
        if key in batch[0]:
            out[key] = _pad_packed_point_arrays(batch, key)
    return out


def _compute_structural_targets_numpy(
    pointclouds_gt: np.ndarray,
    points_per_part: np.ndarray,
    cu_seqlens: np.ndarray,
    *,
    target_source: str = "token_radius",
    radius_factor: float = 2.0,
    overlap_threshold: np.ndarray | None = None,
    token_radius: np.ndarray | None = None,
    object_parts: np.ndarray | None = None,
    support_floor_distance: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute structural targets (contact, adjacency, same-object) in numpy.

    This replicates the logic of _build_structural_targets from the model but runs
    entirely on CPU without GPU sync points, suitable for dataloader workers.
    """
    batch_size = int(points_per_part.shape[0])
    max_parts = int(points_per_part.shape[1])
    num_nodes = max_parts + 1
    floor_idx = max_parts
    total_points = int(pointclouds_gt.shape[0])

    # Resolve thresholds
    thresholds = np.zeros(batch_size, dtype=np.float32)
    for b in range(batch_size):
        if target_source == "token_radius":
            val = float(np.asarray(token_radius).reshape(-1)[b] if np.asarray(token_radius).ndim > 0 else token_radius)
            thresholds[b] = radius_factor * val
        else:
            val = float(np.asarray(overlap_threshold).reshape(-1)[b] if np.asarray(overlap_threshold).ndim > 0 else overlap_threshold)
            thresholds[b] = val

    contact_target = np.zeros(total_points, dtype=np.float32)
    adjacency_target = np.zeros((batch_size, num_nodes, num_nodes), dtype=np.float32)
    adjacency_valid_mask = np.zeros((batch_size, num_nodes, num_nodes), dtype=bool)
    same_object_target = np.zeros((batch_size, max_parts, max_parts), dtype=np.float32)
    same_object_valid_mask = np.zeros((batch_size, max_parts, max_parts), dtype=bool)

    for b in range(batch_size):
        sample_start = int(cu_seqlens[b])
        # Build part ranges
        ranges = []
        cursor = sample_start
        for part_idx in range(max_parts):
            count = int(points_per_part[b, part_idx])
            if count <= 0:
                continue
            ranges.append((part_idx, cursor, cursor + count))
            cursor += count

        threshold = float(thresholds[b])
        object_parts_b = object_parts[b] if object_parts is not None else None
        threshold_sq = threshold * threshold

        for i, (part_i, st_i, ed_i) in enumerate(ranges):
            # Floor adjacency
            if support_floor_distance is not None:
                floor_dist = float(support_floor_distance[b, part_i])
                if np.isfinite(floor_dist):
                    adjacency_valid_mask[b, part_i, floor_idx] = True
                    adjacency_valid_mask[b, floor_idx, part_i] = True
                    if floor_dist <= threshold:
                        adjacency_target[b, part_i, floor_idx] = 1.0
                        adjacency_target[b, floor_idx, part_i] = 1.0

            # Pairwise part adjacency
            for part_j, st_j, ed_j in ranges[i + 1:]:
                adjacency_valid_mask[b, part_i, part_j] = True
                adjacency_valid_mask[b, part_j, part_i] = True

                if object_parts_b is not None:
                    obj_i = int(object_parts_b[part_i])
                    obj_j = int(object_parts_b[part_j])
                    if obj_i >= 0 and obj_j >= 0 and obj_i != obj_j:
                        continue

                pts_i = pointclouds_gt[st_i:ed_i]
                pts_j = pointclouds_gt[st_j:ed_j]
                dists = scipy_cdist(pts_i, pts_j, metric="sqeuclidean")
                near = dists <= threshold_sq
                if near.any():
                    adjacency_target[b, part_i, part_j] = 1.0
                    adjacency_target[b, part_j, part_i] = 1.0
                    contact_target[st_i:ed_i] = np.maximum(
                        contact_target[st_i:ed_i],
                        near.any(axis=1).astype(np.float32),
                    )
                    contact_target[st_j:ed_j] = np.maximum(
                        contact_target[st_j:ed_j],
                        near.any(axis=0).astype(np.float32),
                    )

        # Same-object targets
        if object_parts_b is not None:
            valid_parts_b = points_per_part[b] > 0
            unique_objs = object_parts_b[valid_parts_b]
            unique_objs = unique_objs[unique_objs >= 0]
            if len(np.unique(unique_objs)) > 1:
                for i in range(max_parts):
                    if not valid_parts_b[i]:
                        continue
                    obj_i = int(object_parts_b[i])
                    if obj_i < 0:
                        continue
                    for j in range(i + 1, max_parts):
                        if not valid_parts_b[j]:
                            continue
                        obj_j = int(object_parts_b[j])
                        if obj_j < 0:
                            continue
                        same_object_valid_mask[b, i, j] = True
                        same_object_valid_mask[b, j, i] = True
                        if obj_i == obj_j:
                            same_object_target[b, i, j] = 1.0
                            same_object_target[b, j, i] = 1.0

    return {
        "contact_region_target": contact_target,
        "adjacency_target": adjacency_target,
        "adjacency_valid_mask": adjacency_valid_mask,
        "structural_target_threshold": thresholds,
        "same_object_target": same_object_target,
        "same_object_valid_mask": same_object_valid_mask,
    }


def _sample_timesteps_numpy(
    batch_size: int,
    sampling: str = "u_shaped",
    a: float = 4.0,
    eps: float = 0.01,
) -> np.ndarray:
    """Sample timesteps in numpy, matching the model's _sample_timesteps."""
    if sampling == "u_shaped":
        u = np.random.uniform(-1, 1, size=batch_size).astype(np.float32)
        u = np.arcsinh(u * math.sinh(a)) / a
        u = (u + 1) / 2
    elif sampling == "uniform":
        u = np.random.uniform(0, 1, size=batch_size).astype(np.float32)
    elif sampling == "logit_normal":
        u = np.random.normal(0, 1, size=batch_size).astype(np.float32)
        u = 1.0 / (1.0 + np.exp(-u))
    else:
        u = np.random.uniform(0, 1, size=batch_size).astype(np.float32)
    return np.clip(u, eps, 1.0)


def _prepare_unified_tensors_numpy(
    batch: dict,
    targets: dict[str, np.ndarray],
    *,
    prior_std: float = 0.04699928,
    timestep_sampling: str = "u_shaped",
    clamp_anchor: bool = False,
    emit_point_indices: bool = False,
) -> dict[str, np.ndarray]:
    """Prepare the unified-attention tensors: every fragment of a collection is a query
    slot at one shared timestep, and the whole collection is supervised together.

    Returns a dict of numpy arrays to be added to the collated output.
    """
    pointclouds_gt = batch["pointclouds_gt"]
    pointclouds = batch["pointclouds"]
    anchor_indices_flat = batch.get("anchor_indices", None)
    points_per_part = batch["points_per_part"]
    cu_seqlens = batch["cu_seqlens"]
    batch_size = int(points_per_part.shape[0])
    max_parts = int(points_per_part.shape[1])
    floor_idx = max_parts

    adjacency_target = targets["adjacency_target"]
    adjacency_valid_mask = targets.get("adjacency_valid_mask", None)
    contact_target = targets.get("contact_region_target", None)
    same_object_target = targets.get("same_object_target", None)
    same_object_valid_mask = targets.get("same_object_valid_mask", None)
    object_parts = batch.get("object_parts", None)
    threshold_per_sample = targets["structural_target_threshold"]

    has_normals = "pointclouds_normals" in batch
    # (B, max_parts) metric surface areas; feeds the per-part extent embedding
    # as sqrt(area) in meters (all_parts mode only).
    part_areas = batch.get("surface_area_per_part", None)

    # Sample timesteps for query
    timesteps = _sample_timesteps_numpy(batch_size, sampling=timestep_sampling)

    # Per-sample collected data
    sample_data_list: list[dict] = []

    for b in range(batch_size):
        sample_start = int(cu_seqlens[b])

        # Build part ranges
        ranges = []
        cursor = sample_start
        for part_idx in range(max_parts):
            count = int(points_per_part[b, part_idx])
            if count <= 0:
                continue
            ranges.append((part_idx, cursor, cursor + count))
            cursor += count
        num_valid = len(ranges)
        object_parts_b = object_parts[b] if object_parts is not None else None

        def _object_id_for_part(part_idx: int) -> int:
            if object_parts_b is None:
                return 0
            obj_id = int(object_parts_b[part_idx])
            return obj_id if obj_id >= 0 else -1

        if num_valid <= 0:
            continue

        t = timesteps[b]
        part_lengths = []
        seq_x = []
        seq_cond = []
        seq_normals = []
        seq_flat_index = []
        seq_role = []
        seq_anchor = []
        seq_extent = []
        seq_timestep = []
        seq_contact = []
        seq_object_id = []
        query_x0_parts = []
        query_xt_parts = []
        query_vt_parts = []
        slot_sources = []

        for part_idx, st, ed in ranges:
            count = ed - st
            if emit_point_indices:
                seq_flat_index.append(np.arange(st, ed, dtype=np.int64))
            x0_part = pointclouds_gt[st:ed]
            x1_part = np.random.randn(*x0_part.shape).astype(np.float32) * prior_std
            xt_part = (1.0 - t) * x0_part + t * x1_part
            vt_part = x1_part - x0_part
            if (
                clamp_anchor
                and anchor_indices_flat is not None
                and bool(np.asarray(anchor_indices_flat[st:ed], dtype=bool).any())
            ):
                # Anchor-fixed mode (mirrors vanilla RPF's forward): the anchor
                # rides at clean GT with a zero-velocity target; its tokens keep
                # the global timestep, matching _sample_all_parts_rectified_flow.
                xt_part = x0_part
                vt_part = np.zeros_like(vt_part)

            seq_x.append(xt_part)
            seq_cond.append(pointclouds[st:ed])
            if has_normals:
                seq_normals.append(batch["pointclouds_normals"][st:ed])
            else:
                seq_normals.append(np.zeros((count, 3), dtype=np.float32))
            seq_role.append(np.ones(count, dtype=np.int64))
            if anchor_indices_flat is not None:
                seq_anchor.append(np.asarray(anchor_indices_flat[st:ed], dtype=bool))
            else:
                seq_anchor.append(np.zeros(count, dtype=bool))
            if part_areas is not None:
                seq_extent.append(
                    np.full(
                        count,
                        np.sqrt(max(float(part_areas[b, part_idx]), 0.0)),
                        dtype=np.float32,
                    )
                )
            seq_timestep.append(np.full(count, t, dtype=np.float32))
            seq_contact.append(
                contact_target[st:ed].astype(np.float32, copy=False)
                if contact_target is not None
                else np.zeros((count,), dtype=np.float32)
            )
            seq_object_id.append(np.full((count,), _object_id_for_part(part_idx), dtype=np.int64))
            query_x0_parts.append(x0_part)
            query_xt_parts.append(xt_part)
            query_vt_parts.append(vt_part)
            part_lengths.append(count)
            slot_sources.append((int(part_idx),))

        structural_points_per_part = np.zeros((max_parts,), dtype=np.int64)
        for slot_idx, part_len in enumerate(part_lengths[:max_parts]):
            structural_points_per_part[slot_idx] = int(part_len)

        staged_adjacency_target = np.zeros((max_parts + 1, max_parts + 1), dtype=np.float32)
        staged_adjacency_valid_mask = np.zeros((max_parts + 1, max_parts + 1), dtype=bool)
        staged_same_object_target = np.zeros((max_parts, max_parts), dtype=np.float32)
        staged_same_object_valid_mask = np.zeros((max_parts, max_parts), dtype=bool)

        for slot_idx, source in enumerate(slot_sources[:max_parts]):
            part_i = int(source[0])
            if adjacency_valid_mask is None or adjacency_valid_mask[b, part_i, floor_idx]:
                staged_adjacency_valid_mask[slot_idx, floor_idx] = True
                staged_adjacency_valid_mask[floor_idx, slot_idx] = True
                if adjacency_target[b, part_i, floor_idx] > 0.5:
                    staged_adjacency_target[slot_idx, floor_idx] = 1.0
                    staged_adjacency_target[floor_idx, slot_idx] = 1.0

        for i in range(len(slot_sources)):
            part_i = int(slot_sources[i][0])
            for j in range(i + 1, len(slot_sources)):
                part_j = int(slot_sources[j][0])
                if adjacency_valid_mask is None or adjacency_valid_mask[b, part_i, part_j]:
                    staged_adjacency_valid_mask[i, j] = True
                    staged_adjacency_valid_mask[j, i] = True
                    if adjacency_target[b, part_i, part_j] > 0.5:
                        staged_adjacency_target[i, j] = 1.0
                        staged_adjacency_target[j, i] = 1.0
                if same_object_valid_mask is not None and bool(same_object_valid_mask[b, part_i, part_j]):
                    staged_same_object_valid_mask[i, j] = True
                    staged_same_object_valid_mask[j, i] = True
                    if same_object_target is not None and same_object_target[b, part_i, part_j] > 0.5:
                        staged_same_object_target[i, j] = 1.0
                        staged_same_object_target[j, i] = 1.0

        query_x0 = np.concatenate(query_x0_parts, axis=0)
        query_xt = np.concatenate(query_xt_parts, axis=0)
        query_vt = np.concatenate(query_vt_parts, axis=0)
        sample_data_list.append({
            "x": np.concatenate(seq_x, axis=0),
            "cond": np.concatenate(seq_cond, axis=0),
            "normals": np.concatenate(seq_normals, axis=0),
            "flat_index": np.concatenate(seq_flat_index, axis=0) if emit_point_indices else None,
            "role": np.concatenate(seq_role, axis=0),
            "anchor": np.concatenate(seq_anchor, axis=0),
            "extent": np.concatenate(seq_extent, axis=0) if seq_extent else None,
            "timestep": np.concatenate(seq_timestep, axis=0),
            "object_id": np.concatenate(seq_object_id, axis=0),
            "part_lengths": np.array(part_lengths, dtype=np.int32),
            "structural_points_per_part": structural_points_per_part,
            "structural_contact_region_target": np.concatenate(seq_contact, axis=0).astype(np.float32, copy=False),
            "structural_adjacency_target": staged_adjacency_target,
            "structural_adjacency_valid_mask": staged_adjacency_valid_mask,
            "structural_same_object_target": staged_same_object_target,
            "structural_same_object_valid_mask": staged_same_object_valid_mask,
            "structural_target_threshold": np.array(threshold_per_sample[b], dtype=np.float32),
            "query_x0": query_x0,
            "query_xt": query_xt,
            "query_vt": query_vt,
            "q_count": int(query_x0.shape[0]),
        })
    if not sample_data_list:
        raise ValueError("Unified preparation produced no valid samples.")

    actual_batch_size = len(sample_data_list)
    timesteps = timesteps[:actual_batch_size]

    # Build packed output arrays
    x_all = np.concatenate([s["x"] for s in sample_data_list], axis=0)
    cond_all = np.concatenate([s["cond"] for s in sample_data_list], axis=0)
    normals_all = np.concatenate([s["normals"] for s in sample_data_list], axis=0)
    role_ids = np.concatenate([s["role"] for s in sample_data_list], axis=0)
    anchor_indices_all = (
        np.concatenate([s["anchor"] for s in sample_data_list], axis=0)
        if "anchor" in sample_data_list[0]
        else None
    )
    part_extents_all = (
        np.concatenate([s["extent"] for s in sample_data_list], axis=0)
        if sample_data_list[0].get("extent") is not None
        else None
    )
    timesteps_all = np.concatenate([s["timestep"] for s in sample_data_list], axis=0)

    # Q mask: True at query positions
    q_mask = (role_ids == 1)

    # Query-only arrays for loss computation
    query_x0 = np.concatenate([s["query_x0"] for s in sample_data_list], axis=0)
    query_xt = np.concatenate([s["query_xt"] for s in sample_data_list], axis=0)
    query_vt = np.concatenate([s["query_vt"] for s in sample_data_list], axis=0)

    # cu_seqlens_batch: sample boundaries
    sample_lengths = np.array([s["x"].shape[0] for s in sample_data_list], dtype=np.int32)
    cu_seqlens_batch = np.zeros(actual_batch_size + 1, dtype=np.int32)
    cu_seqlens_batch[1:] = np.cumsum(sample_lengths)

    # cu_seqlens_parts: part boundaries across all samples
    all_part_lengths = np.concatenate([s["part_lengths"] for s in sample_data_list], axis=0)
    cu_seqlens_parts = np.zeros(len(all_part_lengths) + 1, dtype=np.int32)
    cu_seqlens_parts[1:] = np.cumsum(all_part_lengths)

    # Pre-compute max seqlens
    max_seqlen_part = int(all_part_lengths.max()) if len(all_part_lengths) > 0 else 0
    max_seqlen_batch = int(sample_lengths.max()) if len(sample_lengths) > 0 else 0

    # Scales
    scales = batch.get("scales", None)
    if scales is not None:
        scales_np = np.asarray(scales).reshape(-1)[:actual_batch_size]
        scales_all = np.concatenate([
            np.full(int(sample_lengths[i]), scales_np[i], dtype=np.float32)
            for i in range(actual_batch_size)
        ], axis=0)
    else:
        scales_np = np.ones(actual_batch_size, dtype=np.float32)
        scales_all = np.ones(int(sample_lengths.sum()), dtype=np.float32)

    result = {
        "unified_batch_size": np.array(actual_batch_size, dtype=np.int64),
        "unified_x_all": x_all,
        "unified_timesteps_all": timesteps_all,
        "unified_cond_all": cond_all,
        "unified_normals_all": normals_all,
        "unified_scales_all": scales_all,
        "unified_role_ids": role_ids,
        "unified_anchor_indices_all": anchor_indices_all,
        "unified_part_extents_all": part_extents_all,
        "unified_q_mask": q_mask,
        "unified_cu_seqlens_parts": cu_seqlens_parts,
        "unified_cu_seqlens_batch": cu_seqlens_batch,
        "unified_max_seqlen_part": np.array(max_seqlen_part, dtype=np.int32),
        "unified_max_seqlen_batch": np.array(max_seqlen_batch, dtype=np.int32),
        "unified_query_x0": query_x0,
        "unified_query_xt": query_xt,
        "unified_query_vt": query_vt,
        "unified_query_timesteps": timesteps,
        "unified_scales": scales_np.astype(np.float32),
        "unified_structural_points_per_part": np.stack(
            [s["structural_points_per_part"] for s in sample_data_list], axis=0
        ),
        "unified_structural_contact_region_target": np.concatenate(
            [s["structural_contact_region_target"] for s in sample_data_list], axis=0
        ),
        "unified_structural_adjacency_target": np.stack(
            [s["structural_adjacency_target"] for s in sample_data_list], axis=0
        ),
        "unified_structural_adjacency_valid_mask": np.stack(
            [s["structural_adjacency_valid_mask"] for s in sample_data_list], axis=0
        ),
        "unified_structural_same_object_target": np.stack(
            [s["structural_same_object_target"] for s in sample_data_list], axis=0
        ),
        "unified_structural_same_object_valid_mask": np.stack(
            [s["structural_same_object_valid_mask"] for s in sample_data_list], axis=0
        ),
        "unified_structural_target_threshold": np.asarray(
            [s["structural_target_threshold"] for s in sample_data_list], dtype=np.float32
        ),
    }

    # Per-token object id, unique across the batch (all-parts mode only): which
    # tokens form one object, for losses that treat each object as a rigid unit.
    if all("object_id" in s for s in sample_data_list):
        result["unified_object_ids_all"] = np.concatenate(
            [
                sample_idx * (max_parts + 1) + (s["object_id"] + 1)
                for sample_idx, s in enumerate(sample_data_list)
            ],
            axis=0,
        ).astype(np.int64, copy=False)

    if emit_point_indices:
        # Gather index from unified sequence positions back to the flat (TP,)
        # token rows, for feature extractors that run online in the model.
        result["unified_point_indices"] = np.concatenate(
            [s["flat_index"] for s in sample_data_list], axis=0
        ).astype(np.int64, copy=False)

    return result


def _select_packed_parts(points: np.ndarray, counts: np.ndarray, valid: np.ndarray) -> np.ndarray:
    points = np.asarray(points)
    counts = np.asarray(counts, dtype=np.int64)
    valid = np.asarray(valid, dtype=bool)
    if int(counts.shape[0]) != int(valid.shape[0]):
        raise ValueError(
            "Packed part side-channel count length must match points_per_part length, "
            f"got {int(counts.shape[0])} vs {int(valid.shape[0])}."
        )
    pieces = []
    cursor = 0
    for keep, count in zip(valid.tolist(), counts.tolist()):
        count = int(count)
        if keep and count > 0:
            pieces.append(points[cursor : cursor + count])
        cursor += count
    if cursor != int(points.shape[0]):
        raise ValueError(
            "Packed part side-channel counts do not sum to the packed point length, "
            f"got {cursor} vs {int(points.shape[0])}."
        )
    if pieces:
        return np.concatenate(pieces, axis=0)
    return np.zeros((0, *points.shape[1:]), dtype=points.dtype)


def _sample_scale(sample: dict) -> float:
    return float(np.asarray(sample["scales"]).reshape(-1)[0])


def _sample_coord_unscale(sample: dict) -> float:
    """Coordinate-unnormalize factor for one object, falling back to `scales` for
    samples produced before this field existed (they coincide for every mode where
    that fallback would ever actually be exercised)."""
    return float(np.asarray(sample.get("coord_unscale", sample["scales"])).reshape(-1)[0])


def _sample_coordinate_scale_multiplier(sample: dict) -> float:
    return float(np.asarray(sample.get("coordinate_scale_multiplier", 1.0)).reshape(-1)[0])


def _valid_part_mask(sample: dict) -> np.ndarray:
    return np.asarray(sample["points_per_part"], dtype=np.int64) > 0


def _layout_plane_axes(layout_config: dict) -> tuple[int, int]:
    axes = tuple(int(axis) for axis in layout_config.get("plane_axes", [0, 2]))
    if len(axes) != 2 or axes[0] == axes[1] or any(axis < 0 or axis > 2 for axis in axes):
        raise ValueError(
            "data.scene_composition.layout.plane_axes must contain two distinct coordinate axes in [0, 2], "
            f"got {axes}."
        )
    return axes


def _ring_layout_centers(num_objects: int, min_distance: float) -> np.ndarray:
    if num_objects <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if num_objects == 1:
        return np.zeros((1, 2), dtype=np.float32)
    radius = float(min_distance) / (2.0 * math.sin(math.pi / float(num_objects)))
    angles = np.linspace(0.0, 2.0 * math.pi, num_objects, endpoint=False, dtype=np.float64)
    centers = np.stack([np.cos(angles), np.sin(angles)], axis=1) * radius
    centers -= centers.mean(axis=0, keepdims=True)
    return centers.astype(np.float32)


def _poisson_disc_layout_centers(
    num_objects: int,
    *,
    min_distance: float,
    max_attempts: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if num_objects <= 1:
        return np.zeros((num_objects, 2), dtype=np.float32)

    centers = [np.zeros((2,), dtype=np.float32)]
    radius = float(min_distance)
    attempts = 0
    while len(centers) < num_objects and attempts < int(max_attempts):
        attempts += 1
        if attempts % max(1, num_objects * 16) == 0:
            radius += float(min_distance)
        candidate = rng.uniform(-radius, radius, size=(2,)).astype(np.float32)
        if all(float(np.linalg.norm(candidate - center)) >= float(min_distance) for center in centers):
            centers.append(candidate)

    if len(centers) < num_objects:
        return _ring_layout_centers(num_objects, min_distance)

    out = np.stack(centers, axis=0).astype(np.float32)
    out -= out.mean(axis=0, keepdims=True)
    return out


def _scene_layout_offsets(
    samples: list[dict],
    valid_masks: list[np.ndarray],
    *,
    layout_config: dict | None,
    rng: np.random.Generator | None,
    coordinate_scale_multiplier: float = 1.0,
    object_coord_factors: np.ndarray | None = None,
) -> np.ndarray:
    layout_config = dict(layout_config or {})
    if not bool(layout_config.get("enabled", False)):
        return np.zeros((len(samples), 3), dtype=np.float32)

    mode = str(layout_config.get("mode", "poisson_disc"))
    if mode != "poisson_disc":
        raise ValueError(
            "data.scene_composition.layout.mode supports only 'poisson_disc', "
            f"got {mode!r}."
        )

    min_distance = float(layout_config.get("min_center_distance_m", 0.20)) * float(coordinate_scale_multiplier)
    if min_distance <= 0.0:
        raise ValueError("data.scene_composition.layout.min_center_distance_m must be > 0.")
    max_attempts = int(layout_config.get("max_attempts", 256))
    if max_attempts <= 0:
        raise ValueError("data.scene_composition.layout.max_attempts must be > 0.")
    plane_axes = _layout_plane_axes(layout_config)
    rng = rng if rng is not None else np.random.default_rng()

    current_centers = []
    for obj_id, (sample, valid) in enumerate(zip(samples, valid_masks)):
        counts = np.asarray(sample["points_per_part"], dtype=np.int64)
        gt_points = _select_packed_parts(np.asarray(sample["pointclouds_gt"], dtype=np.float32), counts, valid)
        if object_coord_factors is not None:
            gt_points = gt_points * float(np.asarray(object_coord_factors).reshape(-1)[obj_id])
        if int(gt_points.shape[0]) == 0:
            current_centers.append(np.zeros((2,), dtype=np.float32))
        else:
            current_centers.append(gt_points[:, plane_axes].mean(axis=0).astype(np.float32))
    current_centers = np.stack(current_centers, axis=0)

    target_centers = _poisson_disc_layout_centers(
        len(samples),
        min_distance=min_distance,
        max_attempts=max_attempts,
        rng=rng,
    )
    plane_offsets = target_centers - current_centers
    offsets = np.zeros((len(samples), 3), dtype=np.float32)
    offsets[:, plane_axes[0]] = plane_offsets[:, 0]
    offsets[:, plane_axes[1]] = plane_offsets[:, 1]
    return offsets


def _offset_anchor_points(
    points: np.ndarray,
    counts: np.ndarray,
    anchor_parts: np.ndarray,
    offset: np.ndarray,
) -> np.ndarray:
    out = np.asarray(points).copy()
    counts = np.asarray(counts, dtype=np.int64)
    anchor_parts = np.asarray(anchor_parts, dtype=bool)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    for part_idx, is_anchor in enumerate(anchor_parts[: int(counts.shape[0])].tolist()):
        if not is_anchor:
            continue
        st, ed = int(offsets[part_idx]), int(offsets[part_idx + 1])
        if ed > st:
            out[st:ed] += offset
    return out


def _compose_scene_sample(
    samples: list[dict],
    *,
    target_k: int | None = None,
    layout_config: dict | None = None,
    rng: np.random.Generator | None = None,
    scale_mode: str | None = None,
    robust_part_union_weight: float = 1.0,
    scale_by_sqrt_objects: bool = True,
) -> dict:
    """Compose already-transformed varlen samples into one multi-object scene."""
    if len(samples) == 0:
        raise ValueError("Scene composition requires at least one sample.")
    max_parts = int(np.asarray(samples[0]["points_per_part"]).shape[0])
    for sample in samples[1:]:
        if int(np.asarray(sample["points_per_part"]).shape[0]) != max_parts:
            raise ValueError("Scene composition requires all samples to share data.max_parts.")

    valid_masks = [_valid_part_mask(sample) for sample in samples]
    valid_counts = [
        np.asarray(sample["points_per_part"], dtype=np.int64)[valid]
        for sample, valid in zip(samples, valid_masks)
    ]
    coordinate_scale_multipliers = np.asarray(
        [_sample_coordinate_scale_multiplier(sample) for sample in samples],
        dtype=np.float32,
    )
    coordinate_scale_multiplier = float(coordinate_scale_multipliers[0])
    if not np.allclose(coordinate_scale_multipliers, coordinate_scale_multiplier):
        raise ValueError(
            "Scene composition requires all samples to share coordinate_scale_multiplier, "
            f"got {coordinate_scale_multipliers.tolist()}."
        )
    object_scales = np.asarray([_sample_scale(sample) for sample in samples], dtype=np.float32)
    object_coord_unscales = np.asarray(
        [_sample_coord_unscale(sample) for sample in samples], dtype=np.float32
    )
    scene_level_robust = str(scale_mode or "") == "robust_part_bbox"
    object_coord_factors = object_scales if scene_level_robust else np.ones_like(object_scales)
    layout_coordinate_scale = 1.0 if scene_level_robust else coordinate_scale_multiplier
    layout_offsets = _scene_layout_offsets(
        samples,
        valid_masks,
        layout_config=layout_config,
        rng=rng,
        coordinate_scale_multiplier=layout_coordinate_scale,
        object_coord_factors=object_coord_factors,
    )
    points_per_part = np.concatenate(valid_counts, axis=0)
    num_parts = int(points_per_part.shape[0])
    if num_parts > max_parts:
        raise ValueError(
            "Composed scene has more valid parts than data.max_parts. "
            f"Got {num_parts} valid parts but max_parts={max_parts}. "
            "Increase data.max_parts, e.g. data.max_parts=128 for Everyday scene-composition training."
        )

    overlap_threshold_values = [
        float(sample["overlap_threshold"]) * float(object_coord_factors[obj_id])
        for obj_id, sample in enumerate(samples)
    ]
    # Dataset-pure scenes keep their source dataset name so eval metrics can
    # bucket per dataset in the MetricsMeter; mixed scenes stay "composed".
    object_dataset_names = {str(sample.get("dataset_name", "")) for sample in samples}
    scene_dataset_name = object_dataset_names.pop() if len(object_dataset_names) == 1 else "composed"
    result: dict = {
        "index": samples[0]["index"],
        "name": "__SCENE__".join(str(sample["name"]) for sample in samples),
        "dataset_name": scene_dataset_name,
        "num_parts": num_parts,
        "scene_target_k": -1 if target_k is None else int(target_k),
        "scene_object_names": [str(sample.get("name", "")) for sample in samples],
        "scene_object_indices": [int(np.asarray(sample.get("index", -1)).reshape(-1)[0]) for sample in samples],
        "scene_object_part_counts": [int(counts.shape[0]) for counts in valid_counts],
        "overlap_threshold": np.asarray(
            max(overlap_threshold_values),
            dtype=np.float32,
        ),
        "scales": np.asarray(float(object_scales.mean()), dtype=np.float32),
        "coord_unscale": np.asarray(float(object_coord_unscales.mean()), dtype=np.float32),
        "object_scales": object_scales,
        "coordinate_scale_multiplier": np.asarray(coordinate_scale_multiplier, dtype=np.float32),
        "init_rotation": np.eye(3, dtype=np.float32),
        "points_per_part": _pad_part_data(points_per_part, max_parts),
    }

    point_keys = [
        "pointclouds_normals",
        "pointclouds_normals_gt",
    ]
    for key in point_keys:
        if all(key in sample for sample in samples):
            result[key] = np.concatenate([np.asarray(sample[key]) for sample in samples], axis=0)
    offset_source_anchor_parts = bool(dict(layout_config or {}).get("offset_source_anchor_parts", False))
    if all("pointclouds" in sample for sample in samples):
        if offset_source_anchor_parts:
            result["pointclouds"] = np.concatenate(
                [
                    _offset_anchor_points(
                        np.asarray(sample["pointclouds"], dtype=np.float32) * float(object_coord_factors[obj_id]),
                        np.asarray(sample["points_per_part"], dtype=np.int64),
                        np.asarray(sample["anchor_parts"], dtype=bool),
                        layout_offsets[obj_id],
                    )
                    for obj_id, sample in enumerate(samples)
                ],
                axis=0,
            )
        else:
            result["pointclouds"] = np.concatenate(
                [
                    np.asarray(sample["pointclouds"], dtype=np.float32) * float(object_coord_factors[obj_id])
                    for obj_id, sample in enumerate(samples)
                ],
                axis=0,
            )
    if all("pointclouds_gt" in sample for sample in samples):
        result["pointclouds_gt"] = np.concatenate(
            [
                np.asarray(sample["pointclouds_gt"], dtype=np.float32) * float(object_coord_factors[obj_id])
                + layout_offsets[obj_id]
                for obj_id, sample in enumerate(samples)
            ],
            axis=0,
        )

    point_lengths = [int(np.asarray(sample["pointclouds"]).shape[0]) for sample in samples]
    result["point_scales"] = np.concatenate(
        [
            np.full(point_lengths[obj_id], object_scales[obj_id], dtype=np.float32)
            for obj_id in range(len(samples))
        ],
        axis=0,
    )

    part_keys = [
        ("rotations", 0),
        ("anchor_parts", False),
    ]
    # Metric surface areas (m²) stay unscaled through composition: the part-extent
    # embedding wants honest real-world size, unaffected by the scene coordinate renorm.
    if all("surface_area_per_part" in sample for sample in samples):
        part_keys.append(("surface_area_per_part", 0.0))
    for key, fill_value in part_keys:
        values = np.concatenate(
            [
                np.asarray(sample[key])[valid]
                for sample, valid in zip(samples, valid_masks)
            ],
            axis=0,
        )
        result[key] = _pad_part_data(values, max_parts, fill_value=fill_value)
    translation_values = []
    for obj_id, (sample, valid) in enumerate(zip(samples, valid_masks)):
        sample_translations = (
            np.asarray(sample["translations"], dtype=np.float32)[valid]
            * float(object_coord_factors[obj_id])
        )
        if offset_source_anchor_parts:
            # Anchor inputs were shifted by the layout offset, and gt == input @ R.T + t
            # rotates that shift through the stored R (a rotation about the origin).
            # Compensate the anchor translation by off - off @ R.T; for identity-R
            # anchors this is exactly zero, matching the previous behavior.
            anchor_valid = np.asarray(sample["anchor_parts"], dtype=bool)[valid]
            rots_valid = np.asarray(sample["rotations"], dtype=np.float32)[valid]
            off = np.asarray(layout_offsets[obj_id], dtype=np.float32)
            off_through_r = np.einsum("j,pij->pi", off, rots_valid)
            delta = np.where(anchor_valid[:, None], off - off_through_r, off)
            sample_translations = sample_translations + delta
        else:
            sample_translations = sample_translations + layout_offsets[obj_id]
        translation_values.append(sample_translations)
    translations = np.concatenate(translation_values, axis=0)
    result["translations"] = _pad_part_data(translations, max_parts, fill_value=0)
    result["scene_object_offsets"] = layout_offsets.astype(np.float32, copy=False)

    # Alternative resting poses (stable_poses.mode='most_stable'): one (A, 3, 3) set
    # per object, stacked per object. Rotations are frame-relative and unaffected
    # by the layout; the pivot is a point and follows the object's coordinates.
    if all("pose_alternatives" in sample for sample in samples):
        alternative_sets = [np.asarray(sample["pose_alternatives"], dtype=np.float32) for sample in samples]
        if any(alt.shape != alternative_sets[0].shape for alt in alternative_sets):
            raise ValueError("Scene composition requires all samples to share stable_poses.max_poses.")
        result["pose_alternatives"] = np.stack(alternative_sets, axis=0)
        result["pose_alternative_count"] = np.asarray(
            [int(np.asarray(sample["pose_alternative_count"]).reshape(-1)[0]) for sample in samples],
            dtype=np.int64,
        )
        result["pose_pivot"] = np.stack(
            [
                np.asarray(sample["pose_pivot"], dtype=np.float32).reshape(3) * float(object_coord_factors[obj_id])
                + layout_offsets[obj_id]
                for obj_id, sample in enumerate(samples)
            ],
            axis=0,
        ).astype(np.float32)

    object_parts = np.concatenate(
        [
            np.full(int(valid_counts[obj_id].shape[0]), obj_id, dtype=np.int64)
            for obj_id in range(len(samples))
        ],
        axis=0,
    )
    result["object_parts"] = _pad_part_data(object_parts, max_parts, fill_value=-1)
    part_scales = np.concatenate(
        [
            np.full(int(valid_counts[obj_id].shape[0]), object_scales[obj_id], dtype=np.float32)
            for obj_id in range(len(samples))
        ],
        axis=0,
    )
    result["part_scales"] = _pad_part_data(part_scales, max_parts, fill_value=0.0)
    if all("support_floor_distance" in sample for sample in samples):
        support_floor_distance = np.concatenate(
            [
                np.asarray(sample["support_floor_distance"], dtype=np.float32)[valid]
                * float(object_coord_factors[obj_id])
                for obj_id, (sample, valid) in enumerate(zip(samples, valid_masks))
            ],
            axis=0,
        )
        result["support_floor_distance"] = _pad_part_data(
            support_floor_distance,
            max_parts,
            fill_value=np.inf,
        )

    packed_optional = [
        ("surface_points", "surface_points_per_part"),
    ]
    for point_key, count_key in packed_optional:
        if all(point_key in sample and count_key in sample for sample in samples):
            result[point_key] = np.concatenate(
                [
                    _select_packed_parts(
                        np.asarray(sample[point_key]),
                        np.asarray(sample[count_key], dtype=np.int64),
                        valid,
                    ) * float(object_coord_factors[obj_id])
                    for obj_id, (sample, valid) in enumerate(zip(samples, valid_masks))
                ],
                axis=0,
            )
            counts = np.concatenate(
                [
                    np.asarray(sample[count_key], dtype=np.int64)[valid]
                    for sample, valid in zip(samples, valid_masks)
                ],
                axis=0,
            )
            result[count_key] = _pad_part_data(counts, max_parts)
    for point_key in ["surface_normals", "surface_sharp_flags"]:
        if all(point_key in sample and "surface_points_per_part" in sample for sample in samples):
            result[point_key] = np.concatenate(
                [
                    _select_packed_parts(
                        np.asarray(sample[point_key]),
                        np.asarray(sample["surface_points_per_part"], dtype=np.int64),
                        valid,
                    )
                    for sample, valid in zip(samples, valid_masks)
                ],
                axis=0,
            )
    # Token -> surface-row mapping: per-object indices shift by the composed
    # scene's cumulative surface row count so tokens keep pointing at their rows.
    if all(
        "token_surface_indices" in sample and "surface_points_per_part" in sample
        for sample in samples
    ):
        shifted_indices = []
        row_offset = 0
        for sample, valid in zip(samples, valid_masks):
            shifted_indices.append(
                np.asarray(sample["token_surface_indices"], dtype=np.int64) + row_offset
            )
            row_offset += int(
                np.asarray(sample["surface_points_per_part"], dtype=np.int64)[valid].sum()
            )
        result["token_surface_indices"] = np.concatenate(shifted_indices, axis=0)

    for scalar_key in ["token_radius"]:
        if all(scalar_key in sample for sample in samples):
            result[scalar_key] = np.asarray(
                np.mean(
                    [
                        float(np.asarray(sample[scalar_key]).reshape(-1)[0])
                        * float(object_coord_factors[obj_id])
                        for obj_id, sample in enumerate(samples)
                    ]
                ),
                dtype=np.float32,
            )

    anchor_mask = np.zeros(int(result["pointclouds"].shape[0]), dtype=bool)
    cursor = 0
    for part_idx, count in enumerate(points_per_part.tolist()):
        if bool(result["anchor_parts"][part_idx]):
            anchor_mask[cursor : cursor + int(count)] = True
        cursor += int(count)
    result["anchor_indices"] = anchor_mask

    if scene_level_robust and int(result["pointclouds_gt"].shape[0]) > 0:
        scene_scale = PointCloudDataset._part_observable_scale(
            np.asarray(result["pointclouds_gt"], dtype=np.float32),
            points_per_part,
            mode="robust_part_bbox",
            robust_part_union_weight=float(robust_part_union_weight),
        )
        scene_scale = max(float(scene_scale), 1e-8)
        # Scene extent grows ~sqrt(N) with object count (area-based packing), so
        # scale the divisor with sqrt(N) to keep scenes of any size at a comparable
        # coordinate range. N is observable at inference (one anchor per object).
        # scale_by_sqrt_objects=false drops the factor: superimposed scenes (layout
        # off) do not grow with N, and without anchors N is not observable.
        if scale_by_sqrt_objects:
            scene_scale *= float(np.sqrt(max(len(samples), 1)))
        coordinate_factor = float(coordinate_scale_multiplier) / scene_scale
        inverse_coordinate_factor = scene_scale / float(coordinate_scale_multiplier)

        for key in [
            "pointclouds",
            "pointclouds_gt",
            "translations",
            "scene_object_offsets",
            "pose_pivot",
            "surface_points",
            "support_floor_distance",
        ]:
            if key in result:
                result[key] = (np.asarray(result[key]) * coordinate_factor).astype(result[key].dtype, copy=False)
        for key in ["overlap_threshold", "token_radius"]:
            if key in result:
                result[key] = (np.asarray(result[key], dtype=np.float32) * coordinate_factor).astype(np.float32)

        result["scales"] = np.asarray(inverse_coordinate_factor, dtype=np.float32)
        result["coord_unscale"] = np.asarray(inverse_coordinate_factor, dtype=np.float32)
        result["point_scales"] = np.full(
            int(result["pointclouds"].shape[0]),
            inverse_coordinate_factor,
            dtype=np.float32,
        )
        result["part_scales"] = _pad_part_data(
            np.full(int(points_per_part.shape[0]), inverse_coordinate_factor, dtype=np.float32),
            max_parts,
            fill_value=0.0,
        )

    return result


def _stable_scene_seed(batch: list[dict]) -> int:
    payload = "|".join(f"{sample.get('dataset_name', '')}:{sample.get('index', '')}:{sample.get('name', '')}" for sample in batch)
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**32)


def _scene_order(batch: list[dict], *, deterministic: bool) -> np.ndarray:
    if len(batch) < 1:
        raise ValueError("Scene composition requires at least one raw sample in a dataloader batch.")
    rng = np.random.default_rng(_stable_scene_seed(batch)) if deterministic else np.random.default_rng()
    order = rng.permutation(len(batch))

    # Best-effort repair for adjacent repeated fragment names caused by min_dataset_size replication.
    names = [str(sample.get("name", "")) for sample in batch]
    for i in range(1, len(order)):
        prev = int(order[i - 1])
        curr = int(order[i])
        if names[prev] != names[curr]:
            continue
        for j in range(i + 1, len(order)):
            candidate = int(order[j])
            if names[prev] != names[candidate]:
                order[i], order[j] = order[j], order[i]
                break
    return order


def _valid_part_count(sample: dict) -> int:
    return int(_valid_part_mask(sample).sum())


def _compose_scenes_from_batch(
    batch: list[dict],
    *,
    deterministic: bool = False,
    mode: str = "target_k",
    min_objects: int = 1,
    max_objects: int = 8,
    target_min_parts: int = 2,
    target_max_parts: int = 100,
    max_total_parts: int = 100,
    layout_config: dict | None = None,
    scale_mode: str | None = None,
    robust_part_union_weight: float = 1.0,
    scale_by_sqrt_objects: bool = True,
) -> list[dict]:
    """Compose a raw sample batch into one or more multi-object scenes."""
    min_objects = max(1, int(min_objects))
    max_objects = max(min_objects, int(max_objects))
    target_min_parts = max(1, int(target_min_parts))
    target_max_parts = max(target_min_parts, int(target_max_parts))
    max_total_parts = max(1, int(max_total_parts))
    order = _scene_order(batch, deterministic=deterministic)
    rng = np.random.default_rng(_stable_scene_seed(batch)) if deterministic else np.random.default_rng()

    scenes: list[dict] = []
    cursor = 0
    while cursor < int(order.shape[0]):
        object_limit = max_objects
        if mode == "target_objects":
            # Random object-count target; the trailing scene simply takes
            # whatever objects remain in the pool.
            target_n = int(rng.integers(min_objects, max_objects + 1))
            object_limit = target_n
            target_k = target_n
        else:
            target_k = int(rng.integers(target_min_parts, target_max_parts + 1))
        selected: list[dict] = []
        selected_parts = 0

        while cursor < int(order.shape[0]) and len(selected) < object_limit:
            sample = batch[int(order[cursor])]
            cursor += 1
            sample_parts = _valid_part_count(sample)
            if sample_parts <= 0:
                continue
            would_exceed = selected_parts + sample_parts > max_total_parts
            if would_exceed and selected:
                break
            if would_exceed:
                continue
            selected.append(sample)
            selected_parts += sample_parts
            if mode != "target_objects" and len(selected) >= min_objects and selected_parts >= target_k:
                break

        if len(selected) >= min_objects:
            scenes.append(
                _compose_scene_sample(
                    selected,
                    target_k=target_k,
                    layout_config=layout_config,
                    rng=rng,
                    scale_mode=scale_mode,
                    robust_part_union_weight=robust_part_union_weight,
                    scale_by_sqrt_objects=scale_by_sqrt_objects,
                )
            )

    return scenes


def scene_composition_varlen_collate_fn(
    batch: list[dict],
    *,
    deterministic: bool = False,
    config: dict | None = None,
    structural_targets_config: dict | None = None,
    scale_mode: str | None = None,
    robust_part_union_weight: float = 1.0,
):
    """Compose already-transformed samples, then collate as varlen scenes."""
    config = dict(config or {})
    scenes = _compose_scenes_from_batch(
        batch,
        deterministic=deterministic,
        mode=str(config.get("mode", "target_k")),
        min_objects=int(config.get("min_objects", 1)),
        max_objects=int(config.get("max_objects", 8)),
        target_min_parts=int(config.get("target_min_parts", 2)),
        target_max_parts=int(config.get("target_max_parts", 100)),
        max_total_parts=int(config.get("max_total_parts", config.get("target_max_parts", 100))),
        layout_config=config.get("layout", None),
        scale_mode=scale_mode,
        robust_part_union_weight=robust_part_union_weight,
        scale_by_sqrt_objects=bool(config.get("scale_by_sqrt_objects", True)),
    )
    if not scenes:
        raise ValueError("Scene composition produced no scenes. Check min_objects/max_total_parts settings.")
    return varlen_collate_fn(scenes, structural_targets_config=structural_targets_config)


def worker_init_fn(worker_id):
    """Worker function for initializing the h5 file."""
    worker_info = torch.utils.data.get_worker_info()
    root_dataset = worker_info.dataset
    datasets = root_dataset.datasets if isinstance(root_dataset, ConcatDataset) else [root_dataset]
    for dataset in datasets:
        if dataset._h5_file is None and not getattr(dataset, "_h5_unused", False):
            dataset._h5_file = h5py.File(
                dataset.data_path, "r", libver='latest', swmr=True
            )
        if (
            getattr(dataset, "use_surface_cache", False)
            and getattr(dataset, "_surface_cache_file", None) is None
        ):
            dataset._surface_cache_file = h5py.File(
                str(dataset._surface_cache_path), "r", libver="latest", swmr=True
            )


def _collate_pose_alternatives(batch: list[dict], out: dict) -> None:
    """Batch the per-object alternative resting poses (stable_poses.mode='most_stable').

    A single-object sample carries ``pose_alternatives`` as ``(A, 3, 3)``, a composed
    scene as ``(O, A, 3, 3)``. Both are padded to ``(B, max_objects, A, 3, 3)`` with
    ``pose_alternative_count (B, max_objects)`` and ``pose_pivot (B, max_objects, 3)``.
    The same data is also emitted flat, one row per object, keyed by the object id
    encoding of ``unified_object_ids_all`` (``sample_idx * (max_parts + 1) + obj + 1``)
    so the loss can look alternatives up per token.
    """
    alternatives, counts, pivots = [], [], []
    for sample in batch:
        alt = np.asarray(sample["pose_alternatives"], dtype=np.float32)
        if alt.ndim == 3:
            alt = alt[None]
        if alt.ndim != 4 or alt.shape[-2:] != (3, 3):
            raise ValueError(f"pose_alternatives must be (A, 3, 3) or (O, A, 3, 3), got {alt.shape}.")
        alternatives.append(alt)
        counts.append(np.asarray(sample["pose_alternative_count"], dtype=np.int64).reshape(-1))
        pivots.append(np.asarray(sample["pose_pivot"], dtype=np.float32).reshape(-1, 3))
    num_alternatives = int(alternatives[0].shape[1])
    if any(int(alt.shape[1]) != num_alternatives for alt in alternatives):
        raise ValueError("All samples in a batch must share stable_poses.max_poses.")
    max_objects = max(int(alt.shape[0]) for alt in alternatives)
    padded_alt = np.zeros((len(batch), max_objects, num_alternatives, 3, 3), dtype=np.float32)
    padded_count = np.zeros((len(batch), max_objects), dtype=np.int64)
    padded_pivot = np.zeros((len(batch), max_objects, 3), dtype=np.float32)
    max_parts = int(np.asarray(batch[0]["points_per_part"]).shape[0])
    flat_ids, flat_alt, flat_count, flat_pivot = [], [], [], []
    for idx, (alt, count, pivot) in enumerate(zip(alternatives, counts, pivots)):
        num_objects = int(alt.shape[0])
        if int(count.shape[0]) != num_objects or int(pivot.shape[0]) != num_objects:
            raise ValueError("pose_alternative_count / pose_pivot must have one entry per object.")
        padded_alt[idx, :num_objects] = alt
        padded_count[idx, :num_objects] = count
        padded_pivot[idx, :num_objects] = pivot
        for obj in range(num_objects):
            flat_ids.append(idx * (max_parts + 1) + obj + 1)
            flat_alt.append(alt[obj])
            flat_count.append(int(count[obj]))
            flat_pivot.append(pivot[obj])
    out["pose_alternatives"] = torch.from_numpy(padded_alt)
    out["pose_alternative_count"] = torch.from_numpy(padded_count)
    out["pose_pivot"] = torch.from_numpy(padded_pivot)
    out["unified_object_alt_ids"] = torch.tensor(flat_ids, dtype=torch.int64)
    out["unified_object_alt_rotations"] = torch.from_numpy(np.stack(flat_alt, axis=0).astype(np.float32))
    out["unified_object_alt_counts"] = torch.tensor(flat_count, dtype=torch.int64)
    out["unified_object_alt_pivots"] = torch.from_numpy(np.stack(flat_pivot, axis=0).astype(np.float32))


def varlen_collate_fn(batch: list[dict], *, structural_targets_config: dict | None = None):
    """Collate variable-length samples: flattened tokens plus padded per-fragment and surface arrays."""
    lengths = [int(sample["pointclouds"].shape[0]) for sample in batch]
    cu_seqlens = torch.zeros(len(batch) + 1, dtype=torch.int64)
    cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int64).cumsum(0)

    out: dict[str, torch.Tensor | list] = {"cu_seqlens": cu_seqlens}

    # Per-point keys become flattened (TP, C)
    point_keys = [
        "pointclouds",
        "pointclouds_gt",
        "pointclouds_normals",
        "pointclouds_normals_gt",
        "anchor_indices",
    ]
    if "object_indices" in batch[0]:
        point_keys.append("object_indices")
    if "point_scales" in batch[0]:
        point_keys.append("point_scales")
    if "token_surface_indices" in batch[0]:
        point_keys.append("token_surface_indices")

    for key in point_keys:
        out[key] = torch.from_numpy(np.concatenate([sample[key] for sample in batch], axis=0))

    # Per-sample/per-part keys remain batched.
    sample_keys = [
        "rotations",
        "translations",
        "points_per_part",
        "anchor_parts",
        "init_rotation",
        "scales",
    ]
    if "coordinate_scale_multiplier" in batch[0]:
        sample_keys.append("coordinate_scale_multiplier")
    if "object_parts" in batch[0]:
        sample_keys.append("object_parts")
    if "part_scales" in batch[0]:
        sample_keys.append("part_scales")
    if "coord_unscale" in batch[0]:
        sample_keys.append("coord_unscale")
    if "support_floor_distance" in batch[0]:
        sample_keys.append("support_floor_distance")
    for key in sample_keys:
        out[key] = torch.stack([torch.from_numpy(sample[key]) for sample in batch], dim=0)
    if "object_scales" in batch[0]:
        max_objects = max(int(np.asarray(sample["object_scales"]).shape[0]) for sample in batch)
        object_scales = np.zeros((len(batch), max_objects), dtype=np.float32)
        for idx, sample in enumerate(batch):
            values = np.asarray(sample["object_scales"], dtype=np.float32).reshape(-1)
            object_scales[idx, : int(values.shape[0])] = values
        out["object_scales"] = torch.from_numpy(object_scales)
    if "pose_alternatives" in batch[0]:
        _collate_pose_alternatives(batch, out)

    if "surface_points" in batch[0]:
        out["surface_points"] = _pad_packed_point_arrays(batch, "surface_points")
    if "surface_normals" in batch[0]:
        out["surface_normals"] = _pad_packed_point_arrays(batch, "surface_normals")
    if "surface_sharp_flags" in batch[0]:
        out["surface_sharp_flags"] = _pad_packed_point_arrays(batch, "surface_sharp_flags")
    if "surface_points_per_part" in batch[0]:
        out["surface_points_per_part"] = torch.stack(
            [torch.from_numpy(sample["surface_points_per_part"]) for sample in batch], dim=0
        )
    if "surface_area_per_part" in batch[0]:
        out["surface_area_per_part"] = torch.stack(
            [torch.from_numpy(sample["surface_area_per_part"]) for sample in batch], dim=0
        )

    # Optional scalar tensors (B,)
    if "token_radius" in batch[0]:
        out["token_radius"] = torch.stack(
            [torch.as_tensor(sample["token_radius"]).reshape(-1)[0] for sample in batch], dim=0
        )

    # Keep metadata as lists for logging/evaluation.
    for key in [
        "index",
        "name",
        "dataset_name",
        "num_parts",
        "overlap_threshold",
        "scene_target_k",
        "scene_object_names",
        "scene_object_indices",
        "scene_object_part_counts",
    ]:
        if key in batch[0]:
            out[key] = [sample[key] for sample in batch]

    # Pre-compute structural targets on CPU if config is provided.
    if structural_targets_config is not None:
        pointclouds_gt_np = np.concatenate(
            [np.asarray(sample["pointclouds_gt"]) for sample in batch], axis=0
        )
        points_per_part_np = np.stack(
            [np.asarray(sample["points_per_part"]) for sample in batch], axis=0
        )
        cu_seqlens_np = np.zeros(len(batch) + 1, dtype=np.int64)
        cu_seqlens_np[1:] = np.cumsum(lengths)

        overlap_threshold_np = None
        if "overlap_threshold" in batch[0]:
            overlap_threshold_np = np.array(
                [float(np.asarray(sample["overlap_threshold"]).reshape(-1)[0]) for sample in batch],
                dtype=np.float32,
            )
        dynamic_radius_np = None
        if "token_radius" in batch[0]:
            dynamic_radius_np = np.array(
                [float(np.asarray(sample["token_radius"]).reshape(-1)[0]) for sample in batch],
                dtype=np.float32,
            )
        object_parts_np = None
        if "object_parts" in batch[0]:
            object_parts_np = np.stack(
                [np.asarray(sample["object_parts"]) for sample in batch], axis=0
            )
        support_floor_distance_np = None
        if "support_floor_distance" in batch[0]:
            support_floor_distance_np = np.stack(
                [np.asarray(sample["support_floor_distance"]) for sample in batch], axis=0
            )

        targets = _compute_structural_targets_numpy(
            pointclouds_gt=pointclouds_gt_np,
            points_per_part=points_per_part_np,
            cu_seqlens=cu_seqlens_np,
            target_source=str(structural_targets_config.get("target_source", "token_radius")),
            radius_factor=float(structural_targets_config.get("radius_factor", 2.0)),
            overlap_threshold=overlap_threshold_np,
            token_radius=dynamic_radius_np,
            object_parts=object_parts_np,
            support_floor_distance=support_floor_distance_np,
        )

        out["contact_region_target"] = torch.from_numpy(targets["contact_region_target"])
        out["adjacency_target"] = torch.from_numpy(targets["adjacency_target"])
        out["adjacency_valid_mask"] = torch.from_numpy(targets["adjacency_valid_mask"])
        out["structural_target_threshold"] = torch.from_numpy(targets["structural_target_threshold"])
        out["same_object_target"] = torch.from_numpy(targets["same_object_target"])
        out["same_object_valid_mask"] = torch.from_numpy(targets["same_object_valid_mask"])

        # Prepare unified-attention tensors on CPU workers
        unified_cfg = structural_targets_config.get("unified_preparation", None)
        if unified_cfg is not None:
            unified_batch = {
                "pointclouds_gt": pointclouds_gt_np,
                "pointclouds": np.concatenate([np.asarray(s["pointclouds"]) for s in batch], axis=0),
                "points_per_part": points_per_part_np,
                "cu_seqlens": cu_seqlens_np,
            }
            if "pointclouds_normals" in batch[0]:
                unified_batch["pointclouds_normals"] = np.concatenate(
                    [np.asarray(s["pointclouds_normals"]) for s in batch], axis=0
                )
            if "pointclouds_normals_gt" in batch[0]:
                unified_batch["pointclouds_normals_gt"] = np.concatenate(
                    [np.asarray(s["pointclouds_normals_gt"]) for s in batch], axis=0
                )
            if "anchor_indices" in batch[0]:
                unified_batch["anchor_indices"] = np.concatenate(
                    [np.asarray(s["anchor_indices"], dtype=bool) for s in batch], axis=0
                )
            if "scales" in batch[0]:
                unified_batch["scales"] = np.stack(
                    [np.asarray(s["scales"]).reshape(-1) for s in batch], axis=0
                )
            if "surface_area_per_part" in batch[0]:
                unified_batch["surface_area_per_part"] = np.stack(
                    [np.asarray(s["surface_area_per_part"], dtype=np.float32) for s in batch],
                    axis=0,
                )
            if "object_parts" in batch[0]:
                unified_batch["object_parts"] = np.stack(
                    [np.asarray(s["object_parts"]) for s in batch], axis=0
                )

            unified_tensors = _prepare_unified_tensors_numpy(
                unified_batch,
                targets,
                prior_std=float(unified_cfg.get("prior_std", 0.04699928)),
                timestep_sampling=str(unified_cfg.get("timestep_sampling", "u_shaped")),
                clamp_anchor=bool(unified_cfg.get("clamp_anchor", False)),
                emit_point_indices=bool(unified_cfg.get("emit_point_indices", False)),
            )
            for k, v in unified_tensors.items():
                if v is not None:
                    out[k] = torch.from_numpy(v)

    return out


class PointCloudDataModule(L.LightningDataModule):
    """Lightning data module for point cloud data."""
    
    def __init__(
        self,
        data_root: str = "",
        dataset_names: List[str] = [],
        up_axis: dict[str, str] = {},
        min_parts: int = 2,
        max_parts: int = 64,
        first_p_parts: int = 0,
        first_p_parts_source: str = "auto",
        scale_mode: str = "object_bbox",
        robust_part_union_weight: float = 1.0,
        coordinate_scale_multiplier: float = 1.0,
        real_world_scale: dict | None = None,
        anchor_free: bool = True,
        anchor_orientation: str = "keep",
        anchor_tilt_max_deg: float = 180.0,
        stable_poses: dict | None = None,
        num_points_to_sample: int | None = 5000,
        min_points_per_part: int | None = 20,
        min_dataset_size: int = 2000,
        limit_val_samples: int = 0,
        random_scale_range: tuple[float, float] = (0.75, 1.25),
        batch_size: int = 40,
        num_workers: int = 16,
        prefetch_factor: Optional[int] = None,
        persistent_workers: bool = False,
        use_surface_cache: bool = False,
        surface_cache_root: Optional[str] = None,
        multi_anchor: bool = False,
        hunyuan_varlen_batching: bool = False,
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
        scene_composition: dict | None = None,
        common_floor: dict | None = None,
        anchor_selection: dict | None = None,
    ):
        """Data module for point cloud data.

        Args:
            data_root: Root directory of the dataset.
            dataset_names: List of dataset names to use.
            up_axis: Dictionary of dataset names to up axis, e.g. {"ikea": "y", "everyday": "z"}.
                     If not provided, the up axis is assumed to be 'y'. This only affects the visualization.
            min_parts: Minimum number of parts in a point cloud.
            max_parts: Maximum number of parts in a point cloud.
            first_p_parts: If > 0, keep only the first p parts of each fragment during loading.
                     0 disables truncation.
            first_p_parts_source: Part-subset policy when first_p_parts > 0
                     (auto / part_index: keep parts [0:p)).
            stable_poses: Online stable-pose placement, as
                     {enabled, min_tip_angle_deg, temperature, canonical_prob, max_poses, max_hull_points}.
                     When enabled, each sample stands the object on one of its physically stable
                     resting faces (computed from the point cloud at load time) instead of always
                     using the dataset's canonical pose. Requires common_floor.enabled=true.
                     canonical_prob may be a float or a per-dataset map like `up_axis`
                     (datasets not listed use 0.3); at 0 the canonical pose is never kept
                     outright but its face stays samplable like any other.
            anchor_free: Whether to use anchor-free mode.
                     If True, the anchor part is placed like the non-anchor parts (default): centered,
                     or, with common_floor enabled, left standing on its floor footprint and rotated
                     about it according to anchor_orientation.
                     If False, the anchor part is not centered and thus its pose in the CoM frame of the GT point cloud is given (align with GARF).
            num_points_to_sample: Number of points to sample from each object (dense point mode).
            min_points_per_part: Minimum number of points per part (dense point mode).
            min_dataset_size: Minimum number of point clouds in a dataset.
            limit_val_samples: Number of point clouds to sample from the validation set.
            random_scale_range: Range of random scale to apply to the point cloud.
            batch_size: Batch size.
            num_workers: Number of workers to use for loading the data.
            multi_anchor: Whether to use multiple anchors for the point cloud.
            hunyuan_varlen_batching: If True, use flattened point-cloud batches plus padded
                Hunyuan-style surface side channels for structural ShapeVAE training.
        """
        super().__init__()
        self.data_root = data_root
        self.up_axis = up_axis
        self.min_parts = min_parts
        self.max_parts = max_parts
        self.first_p_parts = int(first_p_parts)
        self.first_p_parts_source = str(first_p_parts_source)
        self.scale_mode = str(scale_mode)
        self.robust_part_union_weight = float(robust_part_union_weight)
        self.coordinate_scale_multiplier = float(coordinate_scale_multiplier)
        if not np.isfinite(self.coordinate_scale_multiplier) or self.coordinate_scale_multiplier <= 0.0:
            raise ValueError(
                "data.coordinate_scale_multiplier must be finite and > 0, "
                f"got {self.coordinate_scale_multiplier}."
            )
        self.real_world_scale = dict(real_world_scale or {})
        self.real_world_scale_enabled = bool(self.real_world_scale.get("enabled", False))
        self.real_world_scale_csv_path = self.real_world_scale.get(
            "csv_path",
            os.path.join(str(self.data_root), "everyday_real_world_sizes.csv"),
        )
        self.real_world_scale_datasets = list(self.real_world_scale.get("datasets", ["everyday"]))
        self.anchor_free = anchor_free
        self.anchor_orientation = str(anchor_orientation)
        self.anchor_tilt_max_deg = float(anchor_tilt_max_deg)
        self.stable_poses = dict(stable_poses or {})
        self.num_points_to_sample = num_points_to_sample
        self.min_points_per_part = min_points_per_part
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = None if prefetch_factor is None else int(prefetch_factor)
        self.persistent_workers = bool(persistent_workers)
        self.use_surface_cache = bool(use_surface_cache)
        self.surface_cache_root = surface_cache_root
        self.limit_val_samples = limit_val_samples
        self.min_dataset_size = min_dataset_size
        self.random_scale_range = random_scale_range
        self.multi_anchor = multi_anchor
        self.hunyuan_varlen_batching = bool(hunyuan_varlen_batching)
        self.surface_points = bool(surface_points)
        self.surface_points_mode = str(surface_points_mode)
        self.surface_num_uniform_points = int(surface_num_uniform_points)
        self.surface_num_sharp_points = int(surface_num_sharp_points)
        self.surface_min_points_per_part = int(surface_min_points_per_part)
        self.surface_uniform_density_per_m2 = float(surface_uniform_density_per_m2)
        self.surface_sharp_density_per_m2 = float(surface_sharp_density_per_m2)
        self.surface_max_points_per_object = int(surface_max_points_per_object)
        self.surface_max_points_per_part = int(surface_max_points_per_part)
        self.use_online_hunyuan_tokens = bool(use_online_hunyuan_tokens)
        self.hunyuan_latents_per_m2 = float(hunyuan_latents_per_m2)
        self.hunyuan_min_latents_per_part = int(hunyuan_min_latents_per_part)
        self.hunyuan_max_latents_per_part = int(hunyuan_max_latents_per_part)
        self.hunyuan_latent_quantum = int(hunyuan_latent_quantum)
        self.hunyuan_token_radius_margin = float(hunyuan_token_radius_margin)
        self.hunyuan_fps_candidate_pool_size = int(hunyuan_fps_candidate_pool_size)
        if self.use_online_hunyuan_tokens and not self.hunyuan_varlen_batching:
            raise ValueError(
                "data.use_online_hunyuan_tokens=true requires data.hunyuan_varlen_batching=true "
                "so batches go through the varlen collate."
            )
        self.common_floor = dict(common_floor or {})
        self.common_floor_enabled = bool(self.common_floor.get("enabled", False))
        self.anchor_selection = dict(anchor_selection or {})
        self.scene_composition = dict(scene_composition or {})
        self.scene_composition_enabled = bool(self.scene_composition.get("enabled", False))
        self.scene_composition_mode = str(self.scene_composition.get("mode", "target_k"))
        self.scene_composition_min_objects = int(self.scene_composition.get("min_objects", 1))
        self.scene_composition_max_objects = int(self.scene_composition.get("max_objects", 8))
        self.scene_composition_target_min_parts = int(self.scene_composition.get("target_min_parts", self.min_parts))
        self.scene_composition_target_max_parts = int(self.scene_composition.get("target_max_parts", self.max_parts))
        self.scene_composition_max_total_parts = int(self.scene_composition.get("max_total_parts", self.max_parts))
        max_points_per_batch = self.scene_composition.get("max_points_per_batch", None)
        self.scene_composition_max_points_per_batch = (
            None if max_points_per_batch is None else int(max_points_per_batch)
        )
        self.scene_composition_apply_to_val = bool(self.scene_composition.get("apply_to_val", True))
        if self.scene_composition_enabled:
            if self.scene_composition_mode not in {"target_k", "target_objects"}:
                raise ValueError(
                    "data.scene_composition.mode supports 'target_k' or 'target_objects', "
                    f"got {self.scene_composition_mode!r}."
                )
            if self.scene_composition_min_objects <= 0:
                raise ValueError("data.scene_composition.min_objects must be > 0.")
            if self.scene_composition_max_objects < self.scene_composition_min_objects:
                raise ValueError("data.scene_composition.max_objects must be >= min_objects.")
            if self.scene_composition_max_total_parts > self.max_parts:
                raise ValueError(
                    "data.scene_composition.max_total_parts cannot exceed data.max_parts. "
                    f"Got max_total_parts={self.scene_composition_max_total_parts}, max_parts={self.max_parts}."
                )
            if not self.hunyuan_varlen_batching:
                raise ValueError(
                    "data.scene_composition.enabled=true is supported only for varlen batches "
                    "(hunyuan_varlen_batching=true)."
                )
            if self.scene_composition_max_points_per_batch is not None:
                if self.scene_composition_max_points_per_batch <= 0:
                    raise ValueError("data.scene_composition.max_points_per_batch must be > 0 when set.")
                if not (self.use_online_hunyuan_tokens and self.hunyuan_varlen_batching):
                    raise ValueError(
                        "data.scene_composition.max_points_per_batch is supported only for "
                        "online hunyuan varlen batches "
                        "(it needs the area cache from scripts/build_hunyuan_area_cache.py)."
                    )

        self.train_dataset: Optional[ConcatDataset] = None
        self.val_dataset: Optional[ConcatDataset] = None

        # Structural target pre-computation config. Set by the model at setup time
        # to offload _build_structural_targets to the dataloader workers.
        self.structural_targets_config: dict | None = None

        # Initialize dataset paths
        self.dataset_paths = {}
        self.dataset_names = []
        self._initialize_dataset_paths(dataset_names)
    
    def _initialize_dataset_paths(self, dataset_names: List[str]):
        """Find the datasets under ``data_root``.

        A dataset is available if its mesh file ``<name>.hdf5`` exists or, with
        ``use_surface_cache``, its surface cache ``<name>_surface_cache.h5``: the cache
        carries the split table, so the mesh file is not needed to train or evaluate.
        Datasets are used in the order of ``dataset_names`` (all available ones, sorted,
        if the list is empty).
        """
        mesh_suffix, cache_suffix = ".hdf5", "_surface_cache.h5"
        available = {f[: -len(mesh_suffix)] for f in os.listdir(self.data_root) if f.endswith(mesh_suffix)}
        if self.use_surface_cache:
            cache_root = self.surface_cache_root or os.path.join(str(self.data_root), "surface_cache")
            if os.path.isdir(cache_root):
                available |= {f[: -len(cache_suffix)] for f in os.listdir(cache_root) if f.endswith(cache_suffix)}
        requested = [str(name) for name in dataset_names] if len(dataset_names) > 0 else sorted(available)
        for dataset_name in requested:
            if dataset_name not in available:
                logger.warning(
                    f"Dataset '{dataset_name}' not found in {self.data_root} "
                    f"(no {dataset_name}{mesh_suffix} and no surface cache). Skipping..."
                )
                continue
            if dataset_name not in self.dataset_paths:
                self.dataset_names.append(dataset_name)
                # Path of the mesh file; it need not exist when the surface cache is used.
                self.dataset_paths[dataset_name] = os.path.join(self.data_root, dataset_name + mesh_suffix)
        logger.info(f"Using {len(self.dataset_paths)} datasets: {list(self.dataset_paths.keys())}")

    def _make_dataset(self, dataset_name: str, split: str, **extra_kwargs) -> PointCloudDataset:
        kwargs = dict(
            split=split,
            data_path=self.dataset_paths[dataset_name],
            dataset_name=dataset_name,
            up_axis=self.up_axis.get(dataset_name, "y"),
            min_parts=self.min_parts,
            max_parts=self.max_parts,
            first_p_parts=self.first_p_parts,
            first_p_parts_source=self.first_p_parts_source,
            scale_mode=self.scale_mode,
            robust_part_union_weight=self.robust_part_union_weight,
            coordinate_scale_multiplier=self.coordinate_scale_multiplier,
            real_world_scale_enabled=self.real_world_scale_enabled,
            real_world_scale_csv_path=self.real_world_scale_csv_path,
            real_world_scale_datasets=self.real_world_scale_datasets,
            anchor_free=self.anchor_free,
            anchor_orientation=self.anchor_orientation,
            anchor_tilt_max_deg=self.anchor_tilt_max_deg,
            stable_poses=self.stable_poses,
            use_surface_cache=self.use_surface_cache,
            surface_cache_root=self.surface_cache_root,
            num_points_to_sample=self.num_points_to_sample,
            min_points_per_part=self.min_points_per_part,
            surface_points=self.surface_points,
            surface_points_mode=self.surface_points_mode,
            surface_num_uniform_points=self.surface_num_uniform_points,
            surface_num_sharp_points=self.surface_num_sharp_points,
            surface_min_points_per_part=self.surface_min_points_per_part,
            surface_uniform_density_per_m2=self.surface_uniform_density_per_m2,
            surface_sharp_density_per_m2=self.surface_sharp_density_per_m2,
            surface_max_points_per_object=self.surface_max_points_per_object,
            surface_max_points_per_part=self.surface_max_points_per_part,
            use_online_hunyuan_tokens=self.use_online_hunyuan_tokens,
            hunyuan_latents_per_m2=self.hunyuan_latents_per_m2,
            hunyuan_min_latents_per_part=self.hunyuan_min_latents_per_part,
            hunyuan_max_latents_per_part=self.hunyuan_max_latents_per_part,
            hunyuan_latent_quantum=self.hunyuan_latent_quantum,
            hunyuan_token_radius_margin=self.hunyuan_token_radius_margin,
            hunyuan_fps_candidate_pool_size=self.hunyuan_fps_candidate_pool_size,
            common_floor_enabled=self.common_floor_enabled,
            floor_edges=bool(self.common_floor.get("floor_edges", True)),
            anchor_selection=self.anchor_selection,
        )
        if split == "train":
            kwargs["random_scale_range"] = self.random_scale_range
            kwargs["multi_anchor"] = self.multi_anchor
        kwargs.update(extra_kwargs)
        return PointCloudDataset(**kwargs)

    def setup(self, stage: str):
        """Set up datasets for training / validation."""
        make_line = lambda: f"--{'-' * 16}---{'-' * 8}---{'-' * 8}---{'-' * 8}--"
        logger.info(make_line())
        logger.info(f"| {'Dataset':<16} | {'Split':<8} | {'Length':<8} | {'Parts':<8} |")
        logger.info(make_line())

        if stage == "fit":
            self.train_dataset = ConcatDataset(
                [
                    self._make_dataset(
                        dataset_name,
                        "train",
                        min_dataset_size=self.min_dataset_size,
                    )
                    for dataset_name in self.dataset_names
                ]
            )
            logger.info(make_line())
            self.val_dataset = ConcatDataset(
                [
                    self._make_dataset(
                        dataset_name,
                        "val",
                        limit_val_samples=self.limit_val_samples,
                    )
                    for dataset_name in self.dataset_names
                ]
            )
            logger.info(make_line())
            logger.info("Total Train Samples: " + str(self.train_dataset.cumulative_sizes[-1]))
            logger.info("Total Val Samples: " + str(self.val_dataset.cumulative_sizes[-1]))
            logger.info("Anchor-free Mode: " + str(self.anchor_free))

        elif stage == "validate":
            self.val_dataset = ConcatDataset(
                [
                    self._make_dataset(
                        dataset_name,
                        "val",
                        limit_val_samples=self.limit_val_samples,
                    )
                    for dataset_name in self.dataset_names
                ]
            )
            logger.info(make_line())
            logger.info("Total Val Samples: " + str(self.val_dataset.cumulative_sizes[-1]))
            logger.info("Anchor-free Mode: " + str(self.anchor_free))

    def _scene_composition_enabled_for_split(self, split: str) -> bool:
        if not self.scene_composition_enabled:
            return False
        if split == "train":
            return True
        return bool(self.scene_composition_apply_to_val)

    def _point_budget_scene_composition_enabled_for_split(self, split: str) -> bool:
        return (
            self._scene_composition_enabled_for_split(split)
            and self.scene_composition_max_points_per_batch is not None
        )

    def _varlen_collate_for_split(self, split: str):
        stc = self.structural_targets_config
        if self._scene_composition_enabled_for_split(split):
            deterministic = split != "train"
            return lambda batch: scene_composition_varlen_collate_fn(
                batch,
                deterministic=deterministic,
                config=self.scene_composition,
                structural_targets_config=stc,
                scale_mode=self.scale_mode,
                robust_part_union_weight=self.robust_part_union_weight,
            )
        if stc is not None:
            return lambda batch: varlen_collate_fn(batch, structural_targets_config=stc)
        return varlen_collate_fn

    def _dataloader_batch_size_for_split(self, split: str) -> int:
        if self._scene_composition_enabled_for_split(split):
            return self.batch_size * self.scene_composition_max_objects
        return self.batch_size

    def _point_counts_for_dataset(self, dataset: Dataset) -> list[int]:
        if isinstance(dataset, ConcatDataset):
            counts: list[int] = []
            for child in dataset.datasets:
                counts.extend(self._point_counts_for_dataset(child))
            return counts
        if not isinstance(dataset, PointCloudDataset):
            raise TypeError(
                "Point-budget scene composition requires PointCloudDataset or ConcatDataset, "
                f"got {type(dataset).__name__}."
            )
        if not getattr(dataset, "use_online_hunyuan_tokens", False):
            raise ValueError(
                "Point-budget scene composition requires online hunyuan tokens "
                "(with a prebuilt area cache)."
            )
        return self._hunyuan_point_counts(dataset)

    @staticmethod
    def _hunyuan_point_counts(dataset: PointCloudDataset) -> list[int]:
        """Estimate per-sample token counts from the prebuilt area cache.

        Applies the same allocation formula as the loader
        (PointCloudDataset._hunyuan_token_budget) but without the surface-count
        cap, giving a slightly conservative (>=) estimate for batch packing.
        """
        cache_path = (
            os.path.join(os.path.dirname(str(dataset.data_path)), "hunyuan_area_cache",
                         f"{dataset.dataset_name}_part_areas.npz")
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Hunyuan point-budget batching needs the area cache: {cache_path}. "
                f"Build it once with: python scripts/build_hunyuan_area_cache.py "
                f"--data-root <data_root> --dataset {dataset.dataset_name}"
            )
        data = np.load(cache_path, allow_pickle=True)
        names = [str(n) for n in data["fragments"]]
        areas_by_name = dict(zip(names, data["areas"]))
        extents_by_name = dict(zip(names, np.asarray(data["extents"], dtype=np.float64)))
        counts: list[int] = []
        for name in dataset.fragments:
            name = str(name)
            if name not in areas_by_name:
                raise KeyError(f"Fragment '{name}' not found in hunyuan area cache: {cache_path}")
            raw_areas = np.asarray(areas_by_name[name], dtype=np.float64)
            part_ids = np.arange(raw_areas.shape[0], dtype=np.int64)
            if dataset.first_p_parts > 0 and dataset.first_p_parts_source == "part_index":
                raw_areas = raw_areas[: dataset.first_p_parts]
                part_ids = part_ids[: dataset.first_p_parts]
            extent = max(float(extents_by_name[name]), 1e-8)
            # Mirrors the loader: mesh is scaled by rws/extent, areas scale quadratically.
            rws = float(dataset._real_world_scale_for_sample(name))
            areas_m2 = raw_areas * (rws / extent) ** 2
            counts.append(max(1, int(dataset._hunyuan_token_budget(areas_m2, name, part_ids).sum())))
        return counts

    def _loader_perf_kwargs(self) -> dict:
        """Worker pipeline knobs for train/val loaders.

        prefetch_factor deepens each worker's queue (absorbs per-batch build-time
        variance from heavy meshes); persistent_workers avoids re-forking at
        epoch boundaries. Both are only legal with num_workers > 0.
        """
        kwargs: dict = {"persistent_workers": self.persistent_workers and self.num_workers > 0}
        if self.prefetch_factor is not None and self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
        return kwargs

    # Validation order is shuffled with a fixed seed (not left sequential) so a
    # limited val pool doesn't silently collapse onto whichever few base objects
    # happen to sit first in dataset order; the fixed seed keeps every val epoch
    # comparable across the run.
    _VAL_SHUFFLE_SEED = 0

    def _batch_sampler_for_split(self, dataset: Dataset, split: str):
        if not self._point_budget_scene_composition_enabled_for_split(split):
            return None
        point_counts = self._point_counts_for_dataset(dataset)
        return _PointBudgetBatchSampler.from_dataset(
            dataset,
            point_counts,
            int(self.scene_composition_max_points_per_batch),
            shuffle=split in ("train", "val"),
            seed=None if split == "train" else self._VAL_SHUFFLE_SEED,
            min_items_per_batch=self.scene_composition_min_objects,
        )

    def _sampler_for_split(self, dataset, split: str):
        if not self._scene_composition_enabled_for_split(split):
            return None
        if self._point_budget_scene_composition_enabled_for_split(split):
            return None
        if split == "train":
            return _ChunkLengthRandomSampler(dataset, self.scene_composition_min_objects)
        if split == "val":
            return _ChunkLengthRandomSampler(
                dataset, self.scene_composition_min_objects, seed=self._VAL_SHUFFLE_SEED
            )
        return _ChunkLengthSequentialSampler(dataset, self.scene_composition_min_objects)

    def train_dataloader(self):
        """Get training dataloader."""
        collate_fn = (
            self._varlen_collate_for_split("train")
            if self.hunyuan_varlen_batching
            else dense_surface_collate_fn if self.surface_points else None
        )
        batch_sampler = self._batch_sampler_for_split(self.train_dataset, "train")
        if batch_sampler is not None:
            return DataLoader(
                self.train_dataset,
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                worker_init_fn=worker_init_fn,
                **self._loader_perf_kwargs(),
                pin_memory=True,
                collate_fn=collate_fn,
            )
        sampler = self._sampler_for_split(self.train_dataset, "train")
        return DataLoader(
            self.train_dataset,
            batch_size=self._dataloader_batch_size_for_split("train"),
            num_workers=self.num_workers,
            worker_init_fn=worker_init_fn,
            shuffle=sampler is None,
            sampler=sampler,
            **self._loader_perf_kwargs(),
            pin_memory=True,
            collate_fn=collate_fn,
        )

    def val_dataloader(self):
        """Pooled loader first; per-dataset loaders added for multi-dataset runs.

        The pooled loader carries the canonical val loss metrics; the
        per-dataset loaders compose dataset-pure scenes whose sampled eval
        metrics bucket per dataset in the MetricsMeter.
        """
        loaders = [self._val_loader_for(self.val_dataset)]
        if isinstance(self.val_dataset, ConcatDataset) and len(self.val_dataset.datasets) > 1:
            loaders.extend(self._val_loader_for(child) for child in self.val_dataset.datasets)
        return loaders if len(loaders) > 1 else loaders[0]

    def _val_loader_for(self, dataset: Dataset):
        collate_fn = (
            self._varlen_collate_for_split("val")
            if self.hunyuan_varlen_batching
            else dense_surface_collate_fn if self.surface_points else None
        )
        batch_sampler = self._batch_sampler_for_split(dataset, "val")
        if batch_sampler is not None:
            return DataLoader(
                dataset,
                batch_sampler=batch_sampler,
                num_workers=self.num_workers,
                worker_init_fn=worker_init_fn,
                **self._loader_perf_kwargs(),
                collate_fn=collate_fn,
            )
        sampler = self._sampler_for_split(dataset, "val")
        return DataLoader(
            dataset,
            batch_size=self._dataloader_batch_size_for_split("val"),
            num_workers=self.num_workers,
            worker_init_fn=worker_init_fn,
            shuffle=False,
            sampler=sampler,
            **self._loader_perf_kwargs(),
            collate_fn=collate_fn,
        )
