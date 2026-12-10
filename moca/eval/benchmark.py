"""MOCA-Benchmark protocol: collections, inference, and metrics.

A *collection* is a set of fractured objects whose fragments are given mixed, each
centred and randomly rotated, with no object count, no membership and no reference
pose. The model returns one rigid pose per fragment and a grouping of the fragments
into objects.

Metrics (Sec. 5.1 of the paper):

  * Assembly, per object and averaged over objects. A fixed 5000-point sample of the
    object's surface is placed with the ground-truth and with the predicted fragment
    poses and compared in the object's own frame (unit longest dimension).
      PA   part accuracy: fraction of fragments within a Chamfer distance of 0.01 of
           their true placement, after Hungarian matching of interchangeable fragments
      CD   Chamfer distance of the whole object
      RE   rotation error (degrees), TE translation error
    A method without a provided anchor may place an assembled object anywhere, so each
    predicted object is first moved rigidly such that its *reference fragment* (the
    largest one) coincides with its ground-truth pose. All metrics are copy-aware: when
    a collection holds several copies of one base mesh, a fragment may fill the slot of
    its counterpart in any copy.
  * Grouping: adjusted Rand index (ARI) of the predicted grouping.
  * Joint: JPA counts a fragment only if it is placed correctly *and* its predicted
    group is matched to its object (fragment-set IoU > 0.5). ORQ is the panoptic
    quality with JPA as the quality term.
"""

from __future__ import annotations

import csv
import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger("MOCA-Benchmark")

POINTS_PER_OBJECT = 5000        # surface sample the assembly metrics are computed on
MIN_POINTS_PER_PART = 20
PA_THRESHOLD = 0.01
GROUP_THRESHOLD = 0.7           # same-object probability at which the average linkage is cut


# --------------------------------------------------------------------------- utils

def move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    return value


def _np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def load_real_world_longest_dims(data_root: str, dataset: str) -> dict[str, float]:
    """Object name -> longest dimension in metres, from {data_root}/{dataset}_real_world_sizes.csv."""
    path = Path(data_root) / f"{dataset}_real_world_sizes.csv"
    if not path.exists():
        logger.warning("Real-world size CSV not found: %s (metrics fall back to the max-abs object frame)", path)
        return {}
    out: dict[str, float] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            out[str(row["name"])] = float(row["object_longest_dim_m"])
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- config / model

def load_cfg(
    config_dir: Path,
    config_name: str,
    *,
    data_root: str,
    dataset: str,
    objects_per_collection: int,
    hunyuan_root: str,
    hunyuan_vae: str,
    max_points_per_batch: int = 100000,
    max_parts: int | None = None,
    limit_val_samples: int = 0,
    extra_overrides: list[str] | None = None,
):
    """Compose the training config with the evaluation overrides: one dataset, exactly
    `objects_per_collection` objects per collection, validation split."""
    import hydra
    from omegaconf import OmegaConf

    overrides = [
        f"data_root={data_root}",
        f"data.dataset_names=[{dataset}]",
        # any dataset with a {dataset}_real_world_sizes.csv can be evaluated, not only the
        # ones listed in the training config
        f"data.real_world_scale.datasets=[{dataset}]",
        f"model.feature_extractor.hunyuan_root={hunyuan_root}",
        f"model.feature_extractor.checkpoint={hunyuan_vae}",
        f"data.scene_composition.max_points_per_batch={max_points_per_batch}",
        f"data.scene_composition.min_objects={objects_per_collection}",
        f"data.scene_composition.max_objects={objects_per_collection}",
        "data.scene_composition.apply_to_val=true",
        "data.stable_poses.apply_to_val=true",
        f"data.limit_val_samples={limit_val_samples}",
        "data.num_workers=0",
        "model.anchor_free=true",
    ] + ([f"data.max_parts={int(max_parts)}"] if max_parts else []) + list(extra_overrides or [])
    with hydra.initialize_config_dir(config_dir=str(Path(config_dir).expanduser().resolve()), version_base="1.3"):
        cfg = hydra.compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)
    return cfg


def load_model(cfg: Any, ckpt: str | Path, device: torch.device, sampling_steps: int = 50):
    """Instantiate the model and load a MOCA checkpoint. The frozen ShapeVAE is not part
    of the checkpoint; it is loaded from the Hunyuan3D-2 files named in the config."""
    import hydra

    model = hydra.utils.instantiate(cfg.model)
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
    bad_missing = [k for k in missing if not k.startswith("feature_extractor.")]
    if bad_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={bad_missing[:5]} unexpected={unexpected[:5]}")
    model.inference_sampling_steps = int(sampling_steps)
    model = model.to(device).eval()
    if not bool(getattr(model, "_structural_heads_enabled", False)):
        raise RuntimeError("MOCA reads the grouping off the same-object head; structural_heads is disabled")
    logger.info("model loaded: %s (epoch %s, %d Euler steps)", Path(ckpt).name, state.get("epoch"),
                model.inference_sampling_steps)
    return model


# --------------------------------------------------------------------------- collections

def build_or_load_collections(cfg: Any, cache_file: Path, *, dataset: str, objects_per_collection: int,
                              num_collections: int, seed: int, rebuild: bool = False) -> dict:
    """Compose `num_collections` collections with exactly K objects from the validation
    split (seeded) and cache them, so that every run scores identical inputs.

    The cache holds the loader batches, the list `selected` of (batch, row) pairs, and
    `meta`. A cache with more collections than requested is reused (first N)."""
    meta = {
        "dataset": dataset,
        "objects_per_scene": int(objects_per_collection),
        "num_scenes": int(num_collections),
        "seed": int(seed),
        "limit_val_samples": int(cfg.data.limit_val_samples),
        "max_parts": int(cfg.data.max_parts),
        "max_points_per_batch": int(cfg.data.scene_composition.max_points_per_batch),
    }
    if cache_file.exists() and not rebuild:
        pack = torch.load(cache_file, map_location="cpu", weights_only=False)
        cached = pack["meta"]
        differing = {k: (cached[k], v) for k, v in meta.items()
                     if k in cached and k != "num_scenes" and cached[k] != v}
        if differing or len(pack["selected"]) < int(num_collections):
            raise RuntimeError(
                f"Cached collections at {cache_file} do not match the request "
                f"(cached vs requested: {differing}; {len(pack['selected'])} cached, {num_collections} requested). "
                f"Pass --rebuild-collections or use another --output-dir."
            )
        pack["selected"] = list(pack["selected"])[: int(num_collections)]
        logger.info("Loaded %d cached collections from %s", len(pack["selected"]), cache_file)
        return pack

    import hydra
    from concurrent.futures import ThreadPoolExecutor
    from torch.utils.data import DataLoader

    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup("validate")
    val_dataset = datamodule.val_dataset
    # Per-part augmentation runs in a per-dataset thread pool that consumes the global
    # numpy RNG in nondeterministic order; pin to one worker so the seed reproduces.
    for child in getattr(val_dataset, "datasets", [val_dataset]):
        old_pool = getattr(child, "pool", None)
        if old_pool is not None:
            old_pool.shutdown(wait=False)
            child.pool = ThreadPoolExecutor(max_workers=1)

    collate_fn = datamodule._varlen_collate_for_split("val")
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = int(objects_per_collection)
    batches: list[dict] = []
    selected: list[tuple[int, int]] = []
    batch_sampler = datamodule._batch_sampler_for_split(val_dataset, "val")
    if batch_sampler is None:
        raise RuntimeError("Point-budget collection composition is not enabled for this config.")
    loader = DataLoader(val_dataset, batch_sampler=batch_sampler, collate_fn=collate_fn, num_workers=0)
    for raw in loader:
        counts = raw["scene_object_part_counts"]
        keep = [b for b, c in enumerate(counts) if len(c) == K]
        if not keep:
            continue
        bi = len(batches)
        batches.append(raw)
        for b in keep:
            if len(selected) >= num_collections:
                break
            selected.append((bi, b))
        if len(selected) >= num_collections:
            break
    if len(selected) < num_collections:
        if int(cfg.data.limit_val_samples) == 0:
            logger.warning("the split yields only %d collections with exactly %d objects (asked for %d); using them all",
                           len(selected), K, num_collections)
            meta["num_scenes"] = len(selected)
        else:
            raise RuntimeError(
                f"Only {len(selected)} collections with exactly {K} objects were produced; raise --limit-val-samples."
            )
    if not selected:
        raise RuntimeError(f"no collection with exactly {K} objects could be composed")
    pack = {"batches": batches, "selected": selected, "meta": meta}
    torch.save(pack, cache_file)
    logger.info("Built and cached %d collections (%d loader batches) -> %s", len(selected), len(batches), cache_file)
    return pack


class Scene:
    """One collection, unpacked from a variable-length batch. All arrays are in the
    model's normalised collection frame; multiply by `coord_unscale` for metres.

    `obj_labels` is the ground-truth object of every fragment, `obj_anchor` the
    reference fragment of every object (used only to align predictions for scoring)."""

    metric_frame = "unitbbox"                 # 'unitbbox': unit longest dimension; 'maxabs': max-abs 1
    longest_dim_m: dict[str, float] = {}      # object name -> longest dimension (m), from the size CSV

    def __init__(self, batch: dict, b: int, scene_idx: int):
        self.scene_idx = int(scene_idx)
        self.batch_row = int(b)
        cu = batch["cu_seqlens"].long()
        self.st, self.ed = int(cu[b]), int(cu[b + 1])
        ppp_full = _np(batch["points_per_part"][b]).astype(np.int64)
        self.n_parts = int((ppp_full > 0).sum())
        if not (ppp_full[: self.n_parts] > 0).all():
            raise ValueError("valid parts are expected to be contiguous from index 0")
        self.ppp = ppp_full[: self.n_parts]
        self.tok_offsets = np.concatenate([[0], np.cumsum(self.ppp)])
        self.cond = _np(batch["pointclouds"][self.st:self.ed]).astype(np.float32)
        self.gt = _np(batch["pointclouds_gt"][self.st:self.ed]).astype(np.float32)
        self.anchor_parts = _np(batch["anchor_parts"][b]).astype(bool)[: self.n_parts]
        self.R_gt = _np(batch["rotations"][b]).astype(np.float32)[: self.n_parts]
        self.t_gt = _np(batch["translations"][b]).astype(np.float32)[: self.n_parts]
        unscale = batch["coord_unscale"] if "coord_unscale" in batch else batch["scales"]
        self.coord_unscale = float(_np(unscale).reshape(-1)[b])
        self.obj_counts = [int(c) for c in batch["scene_object_part_counts"][b]]
        self.obj_names = [str(n) for n in batch["scene_object_names"][b]]
        self.num_objects = len(self.obj_counts)
        self.obj_labels = np.repeat(np.arange(self.num_objects), self.obj_counts).astype(np.int64)
        if self.obj_labels.shape[0] != self.n_parts:
            raise ValueError(f"object part counts {self.obj_counts} do not sum to {self.n_parts} parts")

        # Surface samples: per-fragment input-frame clouds, rows fragment-major.
        surf_counts = _np(batch["surface_points_per_part"][b]).astype(np.int64)[: self.n_parts]
        rows = _np(batch["surface_points"][b]).astype(np.float32)
        offs = np.concatenate([[0], np.cumsum(surf_counts)])
        self.surf = [rows[offs[i]:offs[i + 1]] for i in range(self.n_parts)]
        # The surface sample is half uniform-by-area, half sharp-edge samples. The
        # metrics draw from the uniform rows only.
        if "surface_sharp_flags" in batch:
            srows = _np(batch["surface_sharp_flags"][b]).reshape(-1)
            self.surf_uniform = [np.flatnonzero(srows[offs[i]:offs[i + 1]] < 0.5) for i in range(self.n_parts)]
        else:
            self.surf_uniform = [np.arange(int(c)) for c in surf_counts]
        self.surf_counts = surf_counts
        areas = _np(batch["surface_area_per_part"][b]).astype(np.float64)[: self.n_parts] \
            if "surface_area_per_part" in batch else None
        self.areas = areas if areas is not None and (areas > 0).all() else surf_counts.astype(np.float64)

        # token_surface_indices maps each token to its surface row, so a per-fragment
        # shift between the two streams is recovered exactly and both share one input
        # frame (gt = input @ R.T + t for both).
        if "token_surface_indices" in batch:
            tsi = _np(batch["token_surface_indices"][self.st:self.ed]).astype(np.int64)
            surf_all = np.concatenate(self.surf, axis=0)
            for i in range(self.n_parts):
                st, ed = self.tok_offsets[i], self.tok_offsets[i + 1]
                d = self.cond[st:ed] - surf_all[tsi[st:ed]]
                if d.std(axis=0).max() > 1e-4:
                    raise ValueError(f"collection {scene_idx} fragment {i}: token/surface frames differ by more than a shift")
                shift = d.mean(axis=0).astype(np.float32)
                if np.abs(shift).max() > 0:
                    self.surf[i] = self.surf[i] + shift
        # Ground-truth placement of the surface samples: gt = input @ R.T + t
        self.surf_gt = [s @ self.R_gt[i].T + self.t_gt[i] for i, s in enumerate(self.surf)]

        # Per-object centre / scale and reference fragment.
        self.obj_center, self.obj_scale, self.obj_anchor = [], [], []
        for o in range(self.num_objects):
            parts = np.flatnonzero(self.obj_labels == o)
            pts = np.concatenate([self.surf_gt[i] for i in parts], axis=0)
            c = pts.mean(axis=0)
            self.obj_center.append(c.astype(np.float32))
            self.obj_scale.append(max(float(np.abs(pts - c).max()), 1e-8))
            anchors_o = [int(i) for i in parts if self.anchor_parts[i]]
            if len(anchors_o) != 1:
                logger.warning("collection %d object %d has %d reference flags; using the largest fragment",
                               scene_idx, o, len(anchors_o))
                anchors_o = [int(parts[np.argmax(self.surf_counts[parts])])]
            self.obj_anchor.append(anchors_o[0])
        self.obj_longest_dim_m = [Scene.longest_dim_m.get(n) for n in self.obj_names]

    def object_of_cluster(self, members: np.ndarray) -> int:
        """Object that owns the group's reference fragment (else the majority object)."""
        anchors_in = [int(m) for m in members if self.anchor_parts[m]]
        if len(anchors_in) == 1:
            return int(self.obj_labels[anchors_in[0]])
        return int(np.bincount(self.obj_labels[members]).argmax())


def unpack_collections(pack: dict) -> dict:
    return {tuple(key): Scene(pack["batches"][key[0]], key[1], i) for i, key in enumerate(pack["selected"])}


# --------------------------------------------------------------------------- grouping

def group_fragments(prob: np.ndarray, threshold: float = GROUP_THRESHOLD) -> np.ndarray:
    """Grouping from the pairwise same-object probabilities: average-linkage
    agglomerative clustering cut at `threshold`. The object count is not needed; the
    number of resulting groups is the predicted count."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    prob = np.asarray(prob, dtype=np.float64)
    if prob.shape[0] == 1:
        return np.zeros(1, dtype=np.int64)
    d = np.clip(1.0 - 0.5 * (prob + prob.T), 0, 1)
    np.fill_diagonal(d, 0.0)
    labels = fcluster(linkage(squareform(d, checks=False), "average"), t=1.0 - threshold, criterion="distance")
    return (labels - 1).astype(np.int64)


# --------------------------------------------------------------------------- inference

def to_anchor_free_batch(batch: dict) -> dict:
    """Check that every fragment arrives centred and clear the reference flags, so that
    no token can be marked as given."""
    cu = _np(batch["cu_seqlens"]).astype(np.int64)
    n_rows = int(cu.shape[0]) - 1
    worst = 0.0
    for b in range(n_rows):
        ppp = _np(batch["points_per_part"][b]).astype(np.int64)
        offs = int(cu[b]) + np.concatenate([[0], np.cumsum(ppp[ppp > 0])])
        for i in range(len(offs) - 1):
            worst = max(worst, float(batch["pointclouds"][int(offs[i]):int(offs[i + 1])].mean(dim=0).abs().max()))
    if worst > 1e-3:
        raise RuntimeError(f"a fragment is not centred (max |mean| {worst}); was the collection built by this config?")
    out = dict(batch)
    if "anchor_indices" in out:
        out["anchor_indices"] = torch.zeros_like(batch["anchor_indices"])
    return out


def pose_diagnostics(scene: Scene, batch: dict, b: int, R_raw: np.ndarray, t_raw: np.ndarray) -> dict:
    """Per-object tilt and floor offset of the raw placement, measured against the
    target resting pose and its accepted alternatives (the least-tilted candidate is
    reported, the accounting the training loss uses). Returns per-object lists:
    tilt_deg, floor_offset (collection units), upright_in_set."""
    tilt_l, floor_l, upright_l = [], [], []
    alternatives = batch.get("pose_alternatives", None)
    alt = _np(alternatives[b]).astype(np.float64) if alternatives is not None else None
    counts = _np(batch["pose_alternative_count"][b]).astype(np.int64) if alt is not None else None
    pivots = _np(batch["pose_pivot"][b]).astype(np.float64) if alt is not None else None
    for o in range(scene.num_objects):
        a = int(scene.obj_anchor[o])
        G_R = scene.R_gt[a].astype(np.float64) @ R_raw[a].astype(np.float64).T
        G_t = scene.t_gt[a].astype(np.float64) - G_R @ t_raw[a].astype(np.float64)
        best_tilt = float(np.degrees(np.arccos(np.clip(G_R[1, 1], -1.0, 1.0))))
        best_floor = float(abs(G_t[1]))
        if alt is not None and o < counts.shape[0] and counts[o] > 0:
            parts = np.flatnonzero(scene.obj_labels == o)
            tokens = np.concatenate([scene.gt[scene.tok_offsets[i]:scene.tok_offsets[i + 1]] for i in parts]).astype(np.float64)
            p = pivots[o]
            for k in range(int(counts[o])):
                q = alt[o, k]
                G_k = q @ G_R
                tilt_k = float(np.degrees(np.arccos(np.clip(G_k[1, 1], -1.0, 1.0))))
                if tilt_k < best_tilt:
                    floor_k = -float(((tokens - p) @ q.T + p)[:, 1].min())
                    t_k = q @ (scene.t_gt[a].astype(np.float64) - p) + p + np.array([0.0, floor_k, 0.0])
                    best_tilt, best_floor = tilt_k, float(abs((t_k - G_k @ t_raw[a].astype(np.float64))[1]))
        tilt_l.append(best_tilt)
        floor_l.append(best_floor)
        upright_l.append(bool(best_tilt < 10.0))
    return {"tilt_deg": tilt_l, "floor_offset": floor_l, "upright_in_set": upright_l}


def align_objects_on_references(scene: Scene, R: np.ndarray, t: np.ndarray, pred_pts: list) -> None:
    """Fix the free rigid motion of each predicted object (in place): the transform that
    maps the reference fragment's predicted pose onto its ground-truth pose is applied to
    every fragment of that object. Afterwards the reference fragment scores as correct by
    construction and the remaining fragments measure the assembly."""
    for o in range(scene.num_objects):
        a = int(scene.obj_anchor[o])
        G_R = scene.R_gt[a] @ R[a].T
        G_t = scene.t_gt[a] - G_R @ t[a]
        for m in np.flatnonzero(scene.obj_labels == o):
            R[m] = (G_R @ R[m]).astype(np.float32)
            t[m] = (G_R @ t[m] + G_t).astype(np.float32)
            if pred_pts[m] is not None:
                pred_pts[m] = (pred_pts[m] @ G_R.T + G_t).astype(np.float32)


def run_moca(model, pack: dict, scenes: dict, device: torch.device, *, seed: int = 0,
             group_threshold: float = GROUP_THRESHOLD, autocast: bool = True) -> dict:
    """Single-stage MOCA: all fragments of a collection in one sampling run. Poses come
    from a Procrustes fit of each fragment's input tokens to its transported tokens; the
    grouping is read from the same-object head at the last sampling step."""
    from moca.procrustes import fit_transformations

    flow = model.flow_model
    tap: dict = {}

    def tapped_flow(**kwargs):
        if kwargs.get("anchor_indices_all") is not None:
            raise RuntimeError("reference flags reached the flow model")
        v, tap["hidden"] = flow(return_structure_hidden=True, **kwargs)
        return v

    model._flow_model_for_sampling = lambda: tapped_flow
    autocast = bool(autocast) and device.type == "cuda"
    results: dict[tuple[int, int], dict] = {}
    by_batch: dict[int, list[int]] = {}
    for bi, b in pack["selected"]:
        by_batch.setdefault(bi, []).append(b)
    with torch.inference_mode():
        for bi, bs in by_batch.items():
            batch = move_to_device(pack["batches"][bi], device)
            free_batch = to_anchor_free_batch(batch)
            torch.manual_seed(seed + bi)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast):
                pred = model._sample_all_parts_rectified_flow(free_batch)
            pred = pred.float()
            wall = time.time() - t0
            peak_gb = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
            logger.info("batch %d (%d tokens, %d collections) sampled in %.1fs, peak GPU memory %.2f GB",
                        bi, int(pred.shape[0]), len(bs), wall, peak_gb)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast):
                so_logits = model._predict_structural_heads(
                    structure_hidden=tap.pop("hidden"),
                    points_per_part=free_batch["points_per_part"],
                    cu_seqlens_batch=free_batch["cu_seqlens"].to(device, dtype=torch.int32),
                )["same_object_logits"].float().cpu().numpy()
            for b in bs:
                scene = scenes[(bi, b)]
                n = scene.n_parts
                pred_b = pred[scene.st:scene.ed]
                cond = batch["pointclouds"][scene.st:scene.ed].float()
                ppp_b = batch["points_per_part"][b:b + 1]
                rot, trans = fit_transformations(cond.view(1, -1, 3), pred_b.view(1, -1, 3), ppp_b)
                R = _np(rot[0, :n]).astype(np.float32)
                t = _np(trans[0, :n]).astype(np.float32)
                pred_np = _np(pred_b).astype(np.float32)
                pred_pts = [pred_np[scene.tok_offsets[i]:scene.tok_offsets[i + 1]] for i in range(n)]
                prob = 1.0 / (1.0 + np.exp(-so_logits[b, :n, :n].astype(np.float64)))
                labels = group_fragments(prob, group_threshold)
                R_raw, t_raw = R.copy(), t.copy()
                pose_diag = pose_diagnostics(scene, batch, b, R_raw, t_raw)
                align_objects_on_references(scene, R, t, pred_pts)
                results[(bi, b)] = {
                    "R": R, "t": t,                     # aligned on the reference fragments (for scoring)
                    "R_raw": R_raw, "t_raw": t_raw,     # model output
                    "labels": labels, "same_object_prob": prob,
                    **pose_diag,
                    "info": {"batch_tokens": int(pred.shape[0]), "batch_wall_s": wall, "peak_mem_gb": peak_gb,
                             "pred_objects": int(len(np.unique(labels)))},
                }
    return results


def cluster_subbatch(scene: Scene, batch: dict, members: list[int], anchor_local: int) -> tuple[dict, torch.Tensor, float]:
    """One-row batch holding only `members` of the collection, laid out as the data
    pipeline would lay out that group alone: token rows, surface rows and per-fragment
    rows re-packed in `members` order, `cu_seqlens` and `token_surface_indices` rebuilt.

    The group is brought back into a single-object frame by inverting the collection
    composition (see the comment below). Returns (sub-batch, offset, s): predicted
    tokens map back to the collection frame as pred / s + offset."""
    b = scene.batch_row
    n_tok = int(batch["pointclouds"].shape[0])
    n_rows, max_parts = (int(x) for x in batch["points_per_part"].shape[:2])
    n_surf = int(batch["surface_points"].shape[1])
    m = len(members)
    surf_offs = np.concatenate([[0], np.cumsum(scene.surf_counts)])
    tok_rows = np.concatenate([np.arange(scene.st + scene.tok_offsets[i], scene.st + scene.tok_offsets[i + 1]) for i in members])
    surf_rows = np.concatenate([np.arange(surf_offs[i], surf_offs[i + 1]) for i in members])
    new_tok_offs = np.concatenate([[0], np.cumsum([int(scene.ppp[i]) for i in members])])
    new_surf_offs = np.concatenate([[0], np.cumsum([int(scene.surf_counts[i]) for i in members])])
    tok_idx = torch.from_numpy(tok_rows).long()
    surf_idx = torch.from_numpy(surf_rows).long()

    sub: dict = {}
    for k, v in batch.items():
        if k == "cu_seqlens":
            continue
        if torch.is_tensor(v):
            if v.dim() >= 1 and int(v.shape[0]) == n_tok:                       # token level
                sub[k] = v[tok_idx].clone()
            elif v.dim() >= 2 and int(v.shape[0]) == n_rows and int(v.shape[1]) == max_parts:   # fragment level
                row = torch.zeros((1, max_parts) + tuple(v.shape[2:]), dtype=v.dtype)
                row[0, :m] = v[b, members]
                sub[k] = row
            elif v.dim() >= 2 and int(v.shape[0]) == n_rows and int(v.shape[1]) == n_surf:      # surface level
                sub[k] = v[b][surf_idx].unsqueeze(0).clone()
            elif v.dim() >= 1 and int(v.shape[0]) == n_rows:                    # collection level
                sub[k] = v[b:b + 1].clone()
            else:
                sub[k] = v
        elif isinstance(v, list) and len(v) == n_rows:
            sub[k] = [v[b]]
        else:
            sub[k] = v
    sub["cu_seqlens"] = torch.tensor([0, int(new_tok_offs[-1])], dtype=torch.long)
    # token -> surface row map is collection-relative; re-base it on the new surface layout
    tsi = sub["token_surface_indices"].clone()
    for j, i in enumerate(members):
        sl = slice(int(new_tok_offs[j]), int(new_tok_offs[j + 1]))
        tsi[sl] = tsi[sl] - int(surf_offs[i]) + int(new_surf_offs[j])
    sub["token_surface_indices"] = tsi
    anchor_parts = torch.zeros((1, max_parts), dtype=torch.bool)
    anchor_parts[0, anchor_local] = True
    sub["anchor_parts"] = anchor_parts
    anchor_indices = torch.zeros(int(new_tok_offs[-1]), dtype=torch.bool)
    anchor_indices[int(new_tok_offs[anchor_local]):int(new_tok_offs[anchor_local + 1])] = True
    sub["anchor_indices"] = anchor_indices
    if "object_parts" in sub:
        sub["object_parts"] = torch.zeros_like(sub["object_parts"])
    for j, i in enumerate(members):
        sl = slice(int(new_tok_offs[j]), int(new_tok_offs[j + 1]))
        if j == anchor_local and not scene.anchor_parts[i]:
            sub["pointclouds"][sl] = sub["pointclouds_gt"][sl]
            if "pointclouds_normals_gt" in sub:
                sub["pointclouds_normals"][sl] = sub["pointclouds_normals_gt"][sl]
        elif j != anchor_local and scene.anchor_parts[i]:
            sub["pointclouds"][sl] = sub["pointclouds"][sl] - sub["pointclouds"][sl].mean(dim=0, keepdim=True)
    o = scene.object_of_cluster(np.asarray(members))
    sub["num_parts"] = [m]
    sub["scene_object_part_counts"] = [[m]]
    sub["scene_object_names"] = [[scene.obj_names[o]]]
    if "scene_object_indices" in batch:
        sub["scene_object_indices"] = [[batch["scene_object_indices"][b][o]]]
    if "scene_target_k" in batch:
        sub["scene_target_k"] = [1]
    # Invert the collection composition, which takes each object's single-object sample
    # (floor at y = 0, xz centroid at the origin, coordinates in metres over the object's
    # own `coord_unscale`, kept per collection in `object_scales`) and rescales it into
    # the collection units. So: scale by collection-unscale / object-unscale, move the
    # group's xz centroid to the origin, keep y. The metres-per-unit factors become the
    # object's own; fragment areas are in m^2 and stay.
    obj_unscale = float(batch["object_scales"][b, o]) if "object_scales" in batch else float(batch["coord_unscale"][b])
    s = float(batch["coord_unscale"][b]) / max(obj_unscale, 1e-8)
    a = slice(int(new_tok_offs[anchor_local]), int(new_tok_offs[anchor_local + 1]))
    offset = sub["pointclouds_gt"].mean(dim=0, keepdim=True)
    offset[0, 1] = 0.0
    sub["pointclouds_gt"] = (sub["pointclouds_gt"] - offset) * s
    sub["pointclouds"] = sub["pointclouds"] * s
    sub["pointclouds"][a] = sub["pointclouds"][a] - offset * s
    sub["surface_points"] = sub["surface_points"] * s
    for k in ("coord_unscale", "scales", "point_scales"):
        if k in sub and torch.is_tensor(sub[k]):
            sub[k] = torch.full_like(sub[k], obj_unscale)
    if "object_scales" in sub:
        sub["object_scales"] = torch.tensor([[obj_unscale]], dtype=batch["object_scales"].dtype)
    return sub, offset, s


def anchor_free_subbatch(scene: Scene, batch: dict, members: np.ndarray):
    """`cluster_subbatch`, then made anchor-free: no reference flags, and every member's
    input is its own centred tokens, scaled like the rest."""
    members = [int(m) for m in members]
    anchor_local = int(np.argmax(scene.surf_counts[members]))
    sub, offset, s = cluster_subbatch(scene, batch, members, anchor_local)
    offs = np.concatenate([[0], np.cumsum([int(scene.ppp[i]) for i in members])])
    for j, i in enumerate(members):
        sl = slice(int(offs[j]), int(offs[j + 1]))
        rows = slice(scene.st + scene.tok_offsets[i], scene.st + scene.tok_offsets[i + 1])
        pts = batch["pointclouds"][rows].float()
        pts = pts - pts.mean(dim=0, keepdim=True)
        sub["pointclouds"][sl] = pts * s
        if "pointclouds_normals" in sub:
            sub["pointclouds_normals"][sl] = batch["pointclouds_normals"][rows]
    sub["anchor_parts"] = torch.zeros_like(sub["anchor_parts"])
    sub["anchor_indices"] = torch.zeros_like(sub["anchor_indices"])
    worst = max(float(sub["pointclouds"][int(offs[j]):int(offs[j + 1])].mean(dim=0).abs().max()) for j in range(len(members)))
    assert worst < 1e-3, f"sub-batch fragment not centred ({worst})"
    return sub, offset, s, offs


def run_moca_per_group(model, pack: dict, scenes: dict, device: torch.device, *, groups: dict | None = None,
                       seed: int = 0, autocast: bool = True) -> dict:
    """Two-stage control: every group is assembled alone by the same model, with no
    reference pose. `groups=None` uses the ground-truth objects ("GT -> Ours"); otherwise
    `groups[key]` holds the fragment labels of collection `key`."""
    from moca.procrustes import fit_transformations

    autocast = bool(autocast) and device.type == "cuda"
    results: dict[tuple[int, int], dict] = {}
    with torch.inference_mode():
        for key in pack["selected"]:
            key = tuple(key)
            sc = scenes[key]
            batch = pack["batches"][key[0]]
            labels = sc.obj_labels.copy() if groups is None else np.asarray(groups[key], dtype=np.int64)
            R = np.tile(np.eye(3, dtype=np.float32), (sc.n_parts, 1, 1))
            t = np.zeros((sc.n_parts, 3), dtype=np.float32)
            pred_pts: list = [None] * sc.n_parts
            t0 = time.time()
            for cid in np.unique(labels):
                members = np.flatnonzero(labels == cid)
                if len(members) == 1:   # a lone fragment: nothing to assemble, identity pose
                    i = int(members[0])
                    pred_pts[i] = _np(batch["pointclouds"][sc.st + sc.tok_offsets[i]:sc.st + sc.tok_offsets[i + 1]]).astype(np.float32)
                    continue
                sub, offset, s, offs = anchor_free_subbatch(sc, batch, members)
                subd = move_to_device(sub, device)
                torch.manual_seed(seed + sc.scene_idx * 1000 + int(cid))
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=autocast):
                    pred = model._sample_all_parts_rectified_flow(subd)
                pred = (pred.float().cpu() / s + offset)
                cond = torch.cat([batch["pointclouds"][sc.st + sc.tok_offsets[i]:sc.st + sc.tok_offsets[i + 1]].float() for i in members])
                ppp = torch.tensor([[int(sc.ppp[i]) for i in members]])
                rot, trans = fit_transformations(cond.view(1, -1, 3), pred.view(1, -1, 3), ppp)
                for j, i in enumerate(members):
                    R[i] = _np(rot[0, j]).astype(np.float32)
                    t[i] = _np(trans[0, j]).astype(np.float32)
                    pred_pts[i] = _np(pred[int(offs[j]):int(offs[j + 1])]).astype(np.float32)
            R_raw, t_raw = R.copy(), t.copy()
            align_objects_on_references(sc, R, t, pred_pts)
            results[key] = {"R": R, "t": t, "R_raw": R_raw, "t_raw": t_raw, "labels": labels,
                            "info": {"groups": int(len(np.unique(labels)))}}
            logger.info("collection %d: %d fragments, %d groups, %.1fs", sc.scene_idx, sc.n_parts,
                        len(np.unique(labels)), time.time() - t0)
    return results


# --------------------------------------------------------------------------- assembly metrics

def sample_surface_indices(scene: Scene, parts: np.ndarray, num_points: int, seed: int) -> list[np.ndarray]:
    """`num_points` across fragments proportional to surface area (floor
    MIN_POINTS_PER_PART), seeded so every method scores the same subsample."""
    from moca.data.dataset import _allocate_point_counts

    pools = [scene.surf_uniform[i] for i in parts]
    avail = np.asarray([p.shape[0] for p in pools], dtype=np.float64)
    counts = _allocate_point_counts(scene.areas[parts], int(num_points), MIN_POINTS_PER_PART)
    counts = np.minimum(counts, avail.astype(np.int64))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return [pool[torch.randperm(int(n), generator=gen)[: int(k)].numpy()] for pool, n, k in zip(pools, avail, counts)]


def object_frame(scene: Scene, o: int) -> tuple[np.ndarray, float, str]:
    """(center, scale, frame) of object o's metric frame.

    'unitbbox': object scaled to unit longest dimension, the units of Breaking Bad, in
    which PA (threshold 0.01) is conventionally reported; needs the size CSV.
    'maxabs': object scaled to max-abs 1 (fallback when the size is unknown)."""
    c, sc = scene.obj_center[o], scene.obj_scale[o]
    if Scene.metric_frame == "unitbbox" and scene.obj_longest_dim_m[o] is not None:
        return c, scene.obj_longest_dim_m[o] / scene.coord_unscale, "unitbbox"
    return c, sc, "maxabs"


def placed_object_sample(scene: Scene, o: int, R: np.ndarray, t: np.ndarray):
    """Seeded 5k surface sample of object o placed by the ground-truth and by the given
    poses (collection frame). Returns (parts, S, gt_placed_list, pred_placed_list)."""
    parts = np.flatnonzero(scene.obj_labels == o)
    idx = sample_surface_indices(scene, parts, POINTS_PER_OBJECT, seed=scene.scene_idx * 1000 + o)
    S = [scene.surf[i][ix] for i, ix in zip(parts, idx)]
    gt = [s @ scene.R_gt[i].T + scene.t_gt[i] for i, s in zip(parts, S)]
    pred = [s @ R[i].T + t[i] for i, s in zip(parts, S)]
    return parts, S, gt, pred


@torch.inference_mode()
def evaluate_object(scene: Scene, o: int, R: np.ndarray, t: np.ndarray, device: torch.device) -> dict:
    """PA / CD / RE / TE of one object, fragments matched within the object."""
    from pytorch3d.loss.chamfer import chamfer_distance
    from moca.eval.metrics import compute_part_acc, compute_transform_errors

    parts = np.flatnonzero(scene.obj_labels == o)
    c, sc, frame = object_frame(scene, o)
    _, S, gt_list, pred_list = placed_object_sample(scene, o, R, t)
    gt_placed = np.concatenate(gt_list, axis=0)
    pred_placed = np.concatenate(pred_list, axis=0)
    gt_of = torch.from_numpy((gt_placed - c) / sc).float().unsqueeze(0).to(device)
    pred_of = torch.from_numpy((pred_placed - c) / sc).float().unsqueeze(0).to(device)
    counts = np.asarray([s.shape[0] for s in S], dtype=np.int64)
    ppp = torch.from_numpy(counts).long().unsqueeze(0).to(device)

    cd, _ = chamfer_distance(gt_of, pred_of, single_directional=False, point_reduction="mean", batch_reduction=None)
    matched = None
    if len(parts) >= 2:
        pa, matched = compute_part_acc(gt_of, pred_of, ppp, threshold=PA_THRESHOLD)
        pa = float(pa.reshape(()))
    else:
        pa = 1.0

    # RE/TE in the object frame: cond_of = S / sc, pred_of = cond_of @ R.T + (t - c) / sc.
    # Predicted poses are re-ordered by the Hungarian fragment matching first.
    cond_of = torch.from_numpy(np.concatenate(S, axis=0) / sc).float().unsqueeze(0).to(device)
    rot = torch.from_numpy(R[parts]).float().unsqueeze(0).to(device)
    trans = torch.from_numpy((t[parts] - c) / sc).float().unsqueeze(0).to(device)
    anchors = torch.from_numpy(scene.anchor_parts[parts]).bool().unsqueeze(0).to(device)
    re_, te = compute_transform_errors(cond_of, gt_of, rot, trans, ppp, anchors, matched)
    re_, te = float(re_.reshape(())), float(te.reshape(()))
    return {
        "object_idx": int(o),
        "object_name": scene.obj_names[o],
        "n_parts": int(len(parts)),
        "pa_5k": pa,
        "cd_5k": float(cd.reshape(())),
        "re_deg": re_,                     # mean over all fragments (the reference counts as 0)
        "te_obj": te,                      # object-frame units
        "te_m": te * sc * scene.coord_unscale,
        "object_scale_m": scene.obj_scale[o] * scene.coord_unscale,
        "metric_frame": frame,
    }


def base_mesh_name(object_name: str) -> str:
    """'everyday/Ring/<hash>/fractured_15' -> 'everyday/Ring/<hash>' (the fracture id dropped)."""
    return re.sub(r"/(fractured|mode)_\d+$", "", object_name)


@torch.inference_mode()
def evaluate_copy_aware(scene: Scene, R: np.ndarray, t: np.ndarray, device: torch.device,
                        std_rows: dict[int, dict]) -> dict[int, dict]:
    """Copy-aware PA/CD/RE/TE: a placed fragment may fill the slot of any ground-truth
    fragment of an object that shares its base mesh (copies of one mesh with different
    fractures), never of a different mesh. Matching is a Hungarian assignment on the
    Chamfer cost within each mesh group, scored in the target object's own frame.
    Reference fragments keep their own slot. For an object whose mesh occurs once in the
    collection every value equals the per-object metric (taken from `std_rows`)."""
    from pytorch3d.loss.chamfer import chamfer_distance
    from pytorch3d.ops import iterative_closest_point
    from scipy.optimize import linear_sum_assignment

    out: dict[int, dict] = {}
    groups: dict[str, list[int]] = {}
    for o, name in enumerate(scene.obj_names):
        groups.setdefault(base_mesh_name(name), []).append(o)
    for objs in groups.values():
        if len(objs) == 1:
            r = std_rows[objs[0]]
            out[objs[0]] = {"pa_copy": r["pa_5k"], "cd_copy": r["cd_5k"], "re_copy": r["re_deg"],
                            "te_copy": r["te_obj"], "copy_group_size": 1, "copy_swaps": 0}
            continue
        parts, gt, pred, frame = [], {}, {}, {}
        for o in objs:
            p_o, _, gt_o, pred_o = placed_object_sample(scene, o, R, t)
            frame[o] = object_frame(scene, o)
            for j, i in enumerate(p_o):
                parts.append(int(i)); gt[int(i)] = gt_o[j]; pred[int(i)] = pred_o[j]
        n = len(parts)
        cost = np.full((n, n), np.inf)                    # [gt slot j, placed fragment i]
        for a, j in enumerate(parts):
            _, sc_j, _ = frame[int(scene.obj_labels[j])]
            g = torch.from_numpy(gt[j] / sc_j).float().unsqueeze(0).to(device)
            for b_, i in enumerate(parts):
                if (scene.anchor_parts[j] or scene.anchor_parts[i]) and i != j:
                    cost[a, b_] = 1e6                          # reference fragments keep their own slot
                    continue
                p = torch.from_numpy(pred[i] / sc_j).float().unsqueeze(0).to(device)
                cd, _ = chamfer_distance(g, p, single_directional=False, point_reduction="mean", batch_reduction=None)
                cost[a, b_] = float(cd.reshape(()))
        # Maximise the number of hits first (binary cost), then break ties by Chamfer
        # cost, so an object without cross-copy fills scores exactly its per-object PA.
        hungarian_cost = (cost >= PA_THRESHOLD).astype(np.float64) + 1e-6 * np.minimum(cost, 1e3)
        rows, cols = linear_sum_assignment(hungarian_cost)
        fill = {parts[a]: parts[b_] for a, b_ in zip(rows, cols)}   # gt slot -> placed fragment
        for o in objs:
            slots = [int(j) for j in np.flatnonzero(scene.obj_labels == o)]
            c, sc, _ = frame[o]
            hits, res_rot, res_trans, swaps = [], 0.0, 0.0, 0
            for j in slots:
                i = fill[j]
                swaps += int(scene.obj_labels[i] != scene.obj_labels[j])   # cross-copy fills only
                hits.append(cost[parts.index(j), parts.index(i)] < PA_THRESHOLD)
                if scene.anchor_parts[j]:
                    continue
                g = torch.from_numpy((gt[j] - c) / sc).float().unsqueeze(0).to(device)
                p = torch.from_numpy((pred[i] - c) / sc).float().unsqueeze(0).to(device)
                err = iterative_closest_point(g, p).RTs
                res_rot += float(torch.rad2deg(torch.acos(torch.clamp(0.5 * (torch.trace(err.R[0]) - 1), -1, 1))))
                res_trans += float(torch.norm(err.T[0]))
            g_all = torch.from_numpy((np.concatenate([gt[j] for j in slots]) - c) / sc).float().unsqueeze(0).to(device)
            p_all = torch.from_numpy((np.concatenate([pred[fill[j]] for j in slots]) - c) / sc).float().unsqueeze(0).to(device)
            cd_o, _ = chamfer_distance(g_all, p_all, single_directional=False, point_reduction="mean", batch_reduction=None)
            out[o] = {"pa_copy": float(np.mean(hits)), "cd_copy": float(cd_o.reshape(())),
                      "re_copy": res_rot / len(slots), "te_copy": res_trans / len(slots),
                      "copy_group_size": len(objs), "copy_swaps": swaps}
    return out


# --------------------------------------------------------------------------- joint metrics

@torch.inference_mode()
def fragment_hits(scene: Scene, o: int, R: np.ndarray, t: np.ndarray, device: torch.device):
    """Which fragments of object o are placed correctly: Hungarian matching on the exact
    per-fragment Chamfer distances, assignment maximising the number of pairs under the
    PA threshold. Returns (fragment indices, hit mask)."""
    from pytorch3d.loss.chamfer import chamfer_distance
    from scipy.optimize import linear_sum_assignment

    parts = np.flatnonzero(scene.obj_labels == o)
    c, sc, _ = object_frame(scene, o)
    _, S, gl, pl = placed_object_sample(scene, o, R, t)
    gt = torch.from_numpy((np.concatenate(gl) - c) / sc).float().unsqueeze(0).to(device)
    pr = torch.from_numpy((np.concatenate(pl) - c) / sc).float().unsqueeze(0).to(device)
    counts = np.asarray([s.shape[0] for s in S])
    if len(parts) < 2:
        return parts, np.ones(1, bool)
    n = len(parts)
    offs = np.concatenate([[0], np.cumsum(counts)])
    cdm = np.zeros((n, n))                                # [predicted fragment i, gt slot j]
    for i in range(n):
        for j in range(n):
            c_, _ = chamfer_distance(gt[:, offs[j]:offs[j + 1]], pr[:, offs[i]:offs[i + 1]], single_directional=False,
                                     point_reduction="mean", batch_reduction=None)
            cdm[i, j] = float(c_.reshape(()))
    ri, cj = linear_sum_assignment((cdm >= PA_THRESHOLD).astype(float))
    m = np.zeros(n, bool)
    m[ri] = cdm[ri, cj] < PA_THRESHOLD
    return parts, m


def match_groups(labels: np.ndarray, obj_labels: np.ndarray, num_objects: int) -> dict[int, int]:
    """Object -> predicted group, matched when the IoU of their fragment sets exceeds 0.5
    (at most one group can match an object, and vice versa)."""
    match: dict[int, int] = {}
    for g in np.unique(labels):
        ing = labels == g
        for o in range(num_objects):
            ino = obj_labels == o
            if (ing & ino).sum() / (ing | ino).sum() > 0.5:
                match[o] = g
    return match


def evaluate_object_recovery(results: dict, pack: dict, scenes: dict, device: torch.device) -> dict:
    """JPA, ORQ (= RQ x SQ), and the error of the predicted object count."""
    TP = FP = FN = 0
    sum_j = 0.0
    pa_all, jpa_all, d_count, exact_count, exact_obj = [], [], [], [], []
    for key in pack["selected"]:
        key = tuple(key)
        sc, r = scenes[key], results[key]
        G, L = sc.obj_labels, np.asarray(r["labels"])
        groups = np.unique(L)
        match = match_groups(L, G, sc.num_objects)
        TP += len(match); FP += len(groups) - len(match); FN += sc.num_objects - len(match)
        d_count.append(abs(len(groups) - sc.num_objects)); exact_count.append(len(groups) == sc.num_objects)
        for o in range(sc.num_objects):
            parts, m = fragment_hits(sc, o, r["R"], r["t"], device)
            pa_all.append(m.mean())
            j = (m & (L[parts] == match[o])).mean() if o in match else 0.0
            jpa_all.append(j)
            exact_obj.append(o in match and bool(m.all()) and bool((L == match[o]).sum() == len(parts)))
            if o in match:
                sum_j += j
    den = TP + 0.5 * FP + 0.5 * FN
    return {"jpa": float(np.mean(jpa_all)), "orq": sum_j / den, "rq": TP / den, "sq": sum_j / max(TP, 1),
            "count_error": float(np.mean(d_count)), "exact_count": float(np.mean(exact_count)),
            "exact_objects": float(np.mean(exact_obj)), "pa_exact_matching": float(np.mean(pa_all)),
            "TP": int(TP), "FP": int(FP), "FN": int(FN)}


# --------------------------------------------------------------------------- scoring

def evaluate(results: dict, pack: dict, scenes: dict, device: torch.device) -> tuple[list[dict], list[dict]]:
    """Per-object rows (assembly metrics) and per-collection rows (grouping metrics)."""
    from sklearn.metrics import adjusted_rand_score

    object_rows, scene_rows = [], []
    for key in pack["selected"]:
        key = tuple(key)
        scene, res = scenes[key], results[key]
        R, t = res["R"], res["t"]
        rows_o = {}
        for o in range(scene.num_objects):
            row = evaluate_object(scene, o, R, t, device)
            row["scene_idx"] = scene.scene_idx
            if "tilt_deg" in res:   # raw placement vs the target resting pose and its accepted alternatives
                row.update({"tilt_deg": float(res["tilt_deg"][o]),
                            "floor_offset_m": float(res["floor_offset"][o]) * scene.coord_unscale,
                            "upright_in_set": float(res["upright_in_set"][o])})
            rows_o[o] = row
        copy_rows = evaluate_copy_aware(scene, R, t, device, rows_o)
        for o in range(scene.num_objects):
            rows_o[o].update(copy_rows[o])
            object_rows.append(rows_o[o])
        labels = np.asarray(res["labels"])
        srow = {"scene_idx": scene.scene_idx, "n_parts": scene.n_parts, "num_objects": scene.num_objects,
                "n_tokens": scene.ed - scene.st, "ari": float(adjusted_rand_score(scene.obj_labels, labels)),
                "n_groups": int(len(np.unique(labels)))}
        srow.update({f"info_{k}": v for k, v in (res.get("info") or {}).items()})
        scene_rows.append(srow)
    return object_rows, scene_rows


def summarize(object_rows: list[dict], scene_rows: list[dict], recovery: dict) -> dict:
    """The numbers reported in the paper: PA / CD / RE are the copy-aware per-object
    values (PA and RE averaged over objects, CD as the median over objects)."""
    def mean(rows, k):
        vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        return float(np.mean(vals)) if vals else float("nan")

    def median(rows, k):
        vals = [r[k] for r in rows if k in r and np.isfinite(r[k])]
        return float(np.median(vals)) if vals else float("nan")

    return {
        "num_collections": len(scene_rows),
        "num_objects": len(object_rows),
        "fragments_per_collection": mean(scene_rows, "n_parts"),
        "tokens_per_collection": mean(scene_rows, "n_tokens"),
        "ARI": mean(scene_rows, "ari"),
        "JPA": recovery["jpa"],
        "ORQ": recovery["orq"],
        "PA": mean(object_rows, "pa_copy"),
        "CD_median": median(object_rows, "cd_copy"),
        "CD_mean": mean(object_rows, "cd_copy"),
        "RE_deg": mean(object_rows, "re_copy"),
        "TE": mean(object_rows, "te_copy"),
        "count_error": recovery["count_error"],
        "exact_count": recovery["exact_count"],
        "on_accepted_resting_face": mean(object_rows, "upright_in_set"),
        "tilt_deg": mean(object_rows, "tilt_deg"),
        "copy_swaps": float(np.sum([r.get("copy_swaps", 0) for r in object_rows])),
        "object_recovery": recovery,
    }


def format_table(rows: list[tuple[str, dict]]) -> str:
    lines = ["| Method | ARI | JPA (%) | PA (%) | CD (x1e-3, median) | RE (deg) | count error |",
             "|---|---|---|---|---|---|---|"]
    for label, s in rows:
        lines.append(f"| {label} | {s['ARI']:.2f} | {100 * s['JPA']:.1f} | {100 * s['PA']:.1f} | "
                     f"{1e3 * s['CD_median']:.2f} | {s['RE_deg']:.1f} | {s['count_error']:.2f} |")
    return "\n".join(lines)
