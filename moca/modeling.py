"""The MOCA model: joint rectified point flow over all fragments of a collection, with structural heads."""

import torch
import torch.nn.functional as F
from pytorch3d.loss.chamfer import chamfer_distance

from .modeling_base import FlowAssemblyBase
from .utils.logging import log_metrics_on_step, log_metrics_on_epoch, MetricsMeter


def compute_pose_metrics_5k(
    surface_parts: list[torch.Tensor],
    rot_gt: torch.Tensor,
    trans_gt: torch.Tensor,
    rot_pred: torch.Tensor,
    trans_pred: torch.Tensor,
    num_points: int = 5000,
    min_points_per_part: int = 20,
    threshold: float = 0.01,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Part accuracy and object chamfer in the convention of Rectified Point Flow, independent of the token budget.

    Scores rigid *placement* only: a fixed ~``num_points`` sample of the object's
    surface stream (allocated across parts proportional to surface area, with a
    per-part floor) is placed once with the GT per-part transforms and once with
    the Procrustes-fitted predicted transforms, then scored in normalized
    coordinates through ``compute_part_acc`` at the 0.01 threshold. The transported
    token count never enters, so models with different token budgets are directly
    comparable, unlike the raw ``part_accuracy``/``object_chamfer`` keys, which
    score the transported tokens themselves at the model's own density.

    Args:
        surface_parts: per-part input-frame surface clouds ``(n_i, 3)`` of one object.
        rot_gt/trans_gt: GT per-part transforms, ``gt = input @ R.T + t`` convention.
        rot_pred/trans_pred: fitted transforms in the same convention and frame.

    Returns:
        (part_accuracy, object_chamfer) scalar tensors.
    """
    from .eval.metrics import compute_part_acc
    from moca.data.dataset import _allocate_point_counts
    import numpy as np

    n_parts = len(surface_parts)
    if n_parts == 0:
        raise ValueError("compute_pose_metrics_5k needs at least one part.")
    device = surface_parts[0].device
    avail = np.asarray([int(p.shape[0]) for p in surface_parts], dtype=np.float64)
    counts = _allocate_point_counts(avail, int(num_points), int(min_points_per_part))
    counts = np.minimum(counts, avail.astype(np.int64))

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    gt_placed, pred_placed, kept = [], [], []
    for i, part in enumerate(surface_parts):
        n, k = int(part.shape[0]), int(counts[i])
        idx = torch.randperm(n, generator=generator)[:k].to(device)
        sample = part[idx].float()
        gt_placed.append(sample @ rot_gt[i].float().T + trans_gt[i].float())
        pred_placed.append(sample @ rot_pred[i].float().T + trans_pred[i].float())
        kept.append(k)

    gt_flat = torch.cat(gt_placed, dim=0).unsqueeze(0)
    pred_flat = torch.cat(pred_placed, dim=0).unsqueeze(0)
    cd, _ = chamfer_distance(
        gt_flat, pred_flat, single_directional=False,
        point_reduction="mean", batch_reduction=None,
    )
    if n_parts < 2:
        return torch.tensor(1.0, device=device), cd.reshape(())
    ppp = torch.tensor([kept], device=device, dtype=torch.long)
    pa, _ = compute_part_acc(gt_flat, pred_flat, ppp, threshold=threshold)
    return pa.reshape(()), cd.reshape(())


def align_objects_on_references(
    rot_pred: torch.Tensor,
    trans_pred: torch.Tensor,
    rot_gt: torch.Tensor,
    trans_gt: torch.Tensor,
    object_ids: torch.Tensor,
    reference_flags: torch.Tensor,
    return_gauges: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Fix each object's gauge on its reference part.

    Without anchors an object is assembled in a frame of the model's choosing, so
    its poses are only defined up to one rigid transform per object. This applies,
    per object, the transform that maps the reference part's fitted pose onto its
    GT pose to every part of that object (``gt = input @ R.T + t`` convention).
    Afterwards the reference scores as given, the accounting anchored runs have.

    Args:
        rot_pred/trans_pred, rot_gt/trans_gt: ``(P, 3, 3)`` / ``(P, 3)`` per-part poses.
        object_ids: ``(P,)`` object membership.
        reference_flags: ``(P,)`` bool, one reference per object (first one wins;
            objects without a flagged part are left untouched).
        return_gauges: also return the applied transforms, ``(O, 3, 3)`` and ``(O, 3)``,
            one per object that has a reference.
    """
    rot_pred, trans_pred = rot_pred.float(), trans_pred.float()
    rot_gt, trans_gt = rot_gt.float(), trans_gt.float()
    rot_out, trans_out = rot_pred.clone(), trans_pred.clone()
    gauge_rots, gauge_transs = [], []
    # Runs inside the mixed-precision val loop; keep the gauge maths in fp32.
    with torch.autocast(device_type=rot_pred.device.type, enabled=False):
        for obj in torch.unique(object_ids).tolist():
            members = torch.nonzero(object_ids == obj, as_tuple=False).flatten()
            refs = members[reference_flags[members]]
            if int(refs.numel()) == 0:
                continue
            a = int(refs[0])
            gauge_rot = rot_gt[a] @ rot_pred[a].T
            gauge_trans = trans_gt[a] - gauge_rot @ trans_pred[a]
            rot_out[members] = gauge_rot.unsqueeze(0) @ rot_pred[members]
            trans_out[members] = trans_pred[members] @ gauge_rot.T + gauge_trans
            gauge_rots.append(gauge_rot)
            gauge_transs.append(gauge_trans)
    if return_gauges:
        if gauge_rots:
            return rot_out, trans_out, torch.stack(gauge_rots), torch.stack(gauge_transs)
        return rot_out, trans_out, rot_pred.new_zeros(0, 3, 3), rot_pred.new_zeros(0, 3)
    return rot_out, trans_out


def yaw_align_targets(
    x0_pred: torch.Tensor,
    x0: torch.Tensor,
    object_ids: torch.Tensor,
    forgive_position: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate each object's target about the vertical to best match a prediction.

    An object standing on the floor in its canonical pose is only defined up to its
    yaw: nothing in a pile of loose parts says which way it faces. So the target is
    the whole family "this object, upright, at any yaw", and a prediction is scored
    against its closest member. Rows correspond one to one, which makes the best
    yaw closed-form (one atan2 per object) with no local minima. Height (y) is never
    touched: tilt and floor contact stay fully penalised.

    Args:
        x0_pred: ``(N, 3)`` predicted clean coordinates, y up.
        x0: ``(N, 3)`` target coordinates, row-aligned with ``x0_pred``.
        object_ids: ``(N,)`` integer id of the object each row belongs to.
        forgive_position: also forgive each object's position in the floor plane
            (the target is moved onto the prediction's xz centroid).

    Returns:
        (aligned targets ``(N, 3)``, fitted yaw in radians per object ``(O,)``).
        Nothing here carries gradient.
    """
    with torch.no_grad(), torch.autocast(device_type=x0.device.type, enabled=False):
        pred, target = x0_pred.detach().float(), x0.detach().float()
        _, inverse = torch.unique(object_ids, return_inverse=True)
        num_objects = int(inverse.max().item()) + 1 if int(inverse.numel()) > 0 else 0
        counts = torch.zeros(num_objects, device=target.device).index_add_(
            0, inverse, torch.ones_like(inverse, dtype=torch.float32)
        ).clamp_min(1.0)

        def _xz_centroid(points: torch.Tensor) -> torch.Tensor:
            sums = torch.zeros(num_objects, 2, device=target.device).index_add_(0, inverse, points[:, [0, 2]])
            return sums / counts[:, None]

        # Rotation axis: the vertical through the target object's own centre.
        pivot = _xz_centroid(target)
        landing = _xz_centroid(pred) if forgive_position else pivot
        a = target[:, [0, 2]] - pivot[inverse]
        b = pred[:, [0, 2]] - landing[inverse]
        # R_y(yaw): x' = x cos + z sin, z' = -x sin + z cos. Maximising sum(b . R a)
        # over yaw gives yaw = atan2(sum(b_x a_z - b_z a_x), sum(a . b)).
        cos_sum = torch.zeros(num_objects, device=target.device).index_add_(0, inverse, (a * b).sum(dim=1))
        sin_sum = torch.zeros(num_objects, device=target.device).index_add_(
            0, inverse, b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
        )
        yaw = torch.atan2(sin_sum, cos_sum)
        cos, sin = torch.cos(yaw)[inverse], torch.sin(yaw)[inverse]
        aligned = target.clone()
        aligned[:, 0] = landing[inverse, 0] + a[:, 0] * cos + a[:, 1] * sin
        aligned[:, 2] = landing[inverse, 1] - a[:, 0] * sin + a[:, 1] * cos
    return aligned, yaw


class MOCA(FlowAssemblyBase):
    """MOCA: anchor-free multi-object clustering and assembly.

    The tokens of all fragments of a collection form one flat sequence. Every block applies
    self-attention within each fragment, then across the whole collection. The flow loss
    supervises every token; structural heads on an intermediate block predict contact
    regions, fragment adjacency and object membership.
    """

    PART_ACC_CHAMFER_THRESHOLD = 0.0002
    # Pose metrics on a fixed 5k-point surface sample (token-budget-independent, normalized coords).
    PART_ACC_5K_THRESHOLD = 0.01
    VAL_5K_POINTS = 5000
    VAL_5K_MIN_POINTS_PER_PART = 20

    def __init__(self, unified_training: dict | None = None, **kwargs):
        kwargs.setdefault("structural_heads", {"enabled": False})
        super().__init__(**kwargs)
        self.unified_training = self._build_unified_training_config(unified_training)
        # Sampling-based val metrics (R/T + chamfer) run on the first N batches
        # per eligible val dataloader, with a reduced step count.
        _ut = dict(unified_training or {})
        self.val_sampling_batches = int(_ut.get("val_sampling_batches", 8))
        self.val_sampling_steps = int(_ut.get("val_sampling_steps", 10))
        self.meter = MetricsMeter(self, median_metrics={"object_chamfer", "object_chamfer_5k", "object_chamfer_5k_aligned", "chamfer_q1_0_25", "chamfer_q2_25_50", "chamfer_q3_50_75", "chamfer_q4_75_100"})

    @staticmethod
    def _build_unified_training_config(cfg: dict | None) -> dict:
        cfg = {} if cfg is None else dict(cfg)
        training_mode = str(cfg.get("training_mode", "all_parts"))
        if training_mode != "all_parts":
            raise ValueError(
                "unified_training.training_mode must be 'all_parts' (all fragments transported jointly), "
                f"got {training_mode!r}."
            )
        pose_invariance = str(cfg.get("pose_invariance", "none"))
        if pose_invariance not in {"none", "yaw"}:
            raise ValueError(
                f"unified_training.pose_invariance must be 'none' or 'yaw', got {pose_invariance!r}."
            )
        return {
            "enabled": bool(cfg.get("enabled", True)),
            "target_source": str(cfg.get("target_source", "token_radius")),
            "radius_factor": float(cfg.get("radius_factor", 2.0)),
            "target_chunk_size": int(cfg.get("target_chunk_size", 2048)),
            # No-anchor mode: the flow model never sees which part is the reference
            # (every token takes the "not an anchor" embedding row). The batch keeps
            # anchor_parts, so metrics still know each object's reference.
            "hide_anchor_flags": bool(cfg.get("hide_anchor_flags", False)),
            # 'yaw': the flow loss scores each object against its target at the
            # best-matching yaw about the vertical (see yaw_align_targets), so an
            # upright object on the floor is correct whichever way it faces.
            "pose_invariance": pose_invariance,
            "pose_invariance_position": bool(cfg.get("pose_invariance_position", False)),
        }

    def setup(self, stage: str | None = None):
        super().setup(stage)
        trainer = getattr(self, "trainer", None)
        dm = getattr(trainer, "datamodule", None) if trainer is not None else None
        if dm is not None and hasattr(dm, "structural_targets_config"):
            if dm.structural_targets_config is None:
                dm.structural_targets_config = {}
            dm.structural_targets_config.setdefault(
                "target_source", self.unified_training["target_source"]
            )
            dm.structural_targets_config.setdefault(
                "radius_factor", self.unified_training["radius_factor"]
            )
            dm.structural_targets_config["unified_preparation"] = {
                "prior_std": float(self.prior_std),
                "timestep_sampling": str(self.timestep_sampling),
                "clamp_anchor": not bool(self.anchor_free),
                # Online feature extractors (no precollated descriptors) need the
                # gather index from unified sequence positions to flat token rows.
                "emit_point_indices": bool(
                    getattr(self.feature_extractor, "requires_batch_context", False)
                ),
            }

    def forward(self, data_dict: dict):
        if "unified_x_all" not in data_dict:
            raise RuntimeError(
                "MOCA.forward() requires pre-computed "
                "unified tensors (unified_x_all etc.) in data_dict. "
                "Ensure the dataloader has unified_preparation enabled via setup()."
            )
        return self._forward_from_precomputed(data_dict)

    def _forward_from_precomputed(self, data_dict: dict):
        """Fast path: use tensors pre-computed by the dataloader."""
        x_all = data_dict["unified_x_all"]
        device = x_all.device

        timesteps_all = data_dict["unified_timesteps_all"].to(device)
        cond_coord_all = data_dict["unified_cond_all"].to(device)
        cond_normals_all = data_dict["unified_normals_all"].to(device)
        scales_all = data_dict["unified_scales_all"].to(device)
        role_ids = data_dict["unified_role_ids"].to(device, dtype=torch.long)
        anchor_indices_all = data_dict.get("unified_anchor_indices_all", None)
        if self.unified_training["hide_anchor_flags"]:
            anchor_indices_all = None
        if anchor_indices_all is not None:
            anchor_indices_all = anchor_indices_all.to(device, dtype=torch.bool)
        part_extents_all = data_dict.get("unified_part_extents_all", None)
        if part_extents_all is not None:
            part_extents_all = part_extents_all.to(device)
        cu_seqlens_parts = data_dict["unified_cu_seqlens_parts"].to(device, dtype=torch.int32)
        cu_seqlens_batch = data_dict["unified_cu_seqlens_batch"].to(device, dtype=torch.int32)
        q_mask = data_dict["unified_q_mask"].to(device, dtype=torch.bool)
        max_seqlen_part = int(data_dict["unified_max_seqlen_part"].item())
        max_seqlen_batch = int(data_dict["unified_max_seqlen_batch"].item())

        # Local features
        local_features_all = None
        if self.feature_extractor is not None and getattr(
            self.feature_extractor, "requires_batch_context", False
        ):
            # Online extractor: encode the flat token rows from the full batch,
            # then gather into the unified sequence layout.
            point_indices = data_dict.get("unified_point_indices", None)
            if point_indices is None:
                raise RuntimeError(
                    "Online feature extraction requires unified_point_indices in the batch; "
                    "unified_preparation.emit_point_indices was not enabled in the dataloader."
                )
            point_features = self.feature_extractor(data_dict)["features"].to(device)
            point_indices = point_indices.to(device, dtype=torch.long)
            if int(point_indices.shape[0]) != int(x_all.shape[0]):
                raise RuntimeError(
                    f"unified_point_indices length {int(point_indices.shape[0])} does not match "
                    f"the unified sequence length {int(x_all.shape[0])}."
                )
            local_features_all = point_features[point_indices]

        flow_out = self.flow_model(
            x_all=x_all,
            timesteps_all=timesteps_all,
            cond_coord_all=cond_coord_all,
            cond_normals_all=cond_normals_all,
            local_features_all=local_features_all,
            scales_all=scales_all,
            role_ids=role_ids,
            cu_seqlens_parts=cu_seqlens_parts,
            cu_seqlens_batch=cu_seqlens_batch,
            q_mask=q_mask,
            max_seqlen_part=max_seqlen_part,
            max_seqlen_batch=max_seqlen_batch,
            return_structure_hidden=self._structural_heads_enabled,
            anchor_indices_all=anchor_indices_all,
            part_extents_all=part_extents_all,
        )
        if self._structural_heads_enabled:
            v_pred, structure_hidden = flow_out
        else:
            v_pred = flow_out
            structure_hidden = None

        v_t_query = data_dict["unified_query_vt"].to(device)
        timesteps = data_dict["unified_query_timesteps"].to(device)
        x_t_query = data_dict["unified_query_xt"].to(device)
        x_0_query = data_dict["unified_query_x0"].to(device)
        scales = data_dict["unified_scales"].to(device)

        output_dict = {
            "v_pred": v_pred,
            "v_t": v_t_query,
            "t": timesteps,
            "x_t": x_t_query,
            "x_0": x_0_query,
            "scales": scales,
        }
        object_ids_all = data_dict.get("unified_object_ids_all", None)
        if object_ids_all is not None:
            output_dict["object_ids"] = object_ids_all.to(device, dtype=torch.long)
            output_dict["t_all"] = timesteps_all
            # Alternative resting poses per object (stable_poses.mode='most_stable'),
            # keyed by the same object id encoding; see _pose_forgiving_targets.
            if "unified_object_alt_ids" in data_dict:
                output_dict["alt_ids"] = data_dict["unified_object_alt_ids"].to(device, dtype=torch.long)
                output_dict["alt_rotations"] = data_dict["unified_object_alt_rotations"].to(device)
                output_dict["alt_counts"] = data_dict["unified_object_alt_counts"].to(device, dtype=torch.long)
                output_dict["alt_pivots"] = data_dict["unified_object_alt_pivots"].to(device)
        if self._structural_heads_enabled:
            required = (
                "unified_structural_points_per_part",
                "unified_structural_contact_region_target",
                "unified_structural_adjacency_target",
                "unified_structural_adjacency_valid_mask",
                "unified_structural_same_object_target",
                "unified_structural_same_object_valid_mask",
                "unified_structural_target_threshold",
            )
            missing = [key for key in required if key not in data_dict]
            if missing:
                raise RuntimeError(
                    "Unified structural heads require staged structural tensors from the dataloader; "
                    f"missing {missing}."
                )
            structural_points_per_part = data_dict["unified_structural_points_per_part"].to(
                device=device,
                dtype=torch.long,
            )
            output_dict.update(
                self._predict_structural_heads(
                    structure_hidden=structure_hidden,
                    points_per_part=structural_points_per_part,
                    cu_seqlens_batch=cu_seqlens_batch,
                )
            )
            structural_update = {
                "points_per_part": structural_points_per_part,
                "cu_seqlens_batch": cu_seqlens_batch,
                "contact_region_target": data_dict["unified_structural_contact_region_target"].to(
                    device=device,
                    dtype=x_0_query.dtype,
                ),
                "adjacency_target": data_dict["unified_structural_adjacency_target"].to(
                    device=device,
                    dtype=x_0_query.dtype,
                ),
                "adjacency_valid_mask": data_dict["unified_structural_adjacency_valid_mask"].to(device=device),
                "same_object_target": data_dict["unified_structural_same_object_target"].to(
                    device=device,
                    dtype=x_0_query.dtype,
                ),
                "same_object_valid_mask": data_dict["unified_structural_same_object_valid_mask"].to(device=device),
                "structural_target_threshold": data_dict["unified_structural_target_threshold"].to(
                    device=device,
                    dtype=x_0_query.dtype,
                ),
            }
            output_dict.update(structural_update)
        return output_dict

    # Below this noise level the yaw-forgiving target falls back to the plain one
    # (the 1/t in the velocity target is ill-conditioned, and x_t fixes the yaw anyway).
    POSE_ALIGN_MIN_T = 1e-3

    @staticmethod
    def alternative_pose_targets(
        x_0: torch.Tensor,
        object_ids: torch.Tensor,
        alt_ids: torch.Tensor,
        alt_rotations: torch.Tensor,
        alt_counts: torch.Tensor,
        alt_pivots: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Rebuild each object's alternative resting poses from its GT tokens.

        The dataset stands every object on its most stable face and records, per
        object, the faces that nearly tie with it as rotations ``Q_k`` in the final
        frame plus the pivot ``p`` (the point the pose rotation turned about). The
        object in pose k is ``(x_0 - p) @ Q_k.T + p`` re-floored (lowest token at
        y = 0, the dataset's own floor convention).

        Returns one ``(x_k (N, 3), has_k (N,) bool)`` per alternative index k, rows
        of objects without a k-th alternative flagged False (their values are
        meaningless and must be masked). Empty when nothing carries alternatives.
        """
        if alt_ids is None or int(alt_ids.numel()) == 0 or int(object_ids.numel()) == 0:
            return []
        x_0 = x_0.float()
        order = torch.argsort(alt_ids)
        sorted_ids = alt_ids[order]
        pos = torch.searchsorted(sorted_ids, object_ids).clamp(max=int(sorted_ids.numel()) - 1)
        found = sorted_ids[pos] == object_ids
        row = torch.where(found, order[pos], torch.zeros_like(pos))
        token_count = torch.where(found, alt_counts[row], torch.zeros_like(alt_counts[row]))
        max_k = int(token_count.max().item())
        if max_k <= 0:
            return []
        _, inverse = torch.unique(object_ids, return_inverse=True)
        num_objects = int(inverse.max().item()) + 1
        pivot = alt_pivots[row].float()
        centred = x_0 - pivot
        candidates = []
        for k in range(max_k):
            has = token_count > k
            q = alt_rotations[row, k].float()
            x_k = torch.einsum("nij,nj->ni", q, centred) + pivot
            min_y = torch.full((num_objects,), float("inf"), device=x_0.device, dtype=x_0.dtype)
            min_y = min_y.scatter_reduce(0, inverse, x_k[:, 1], reduce="amin", include_self=True)
            x_k = x_k.clone()
            x_k[:, 1] = x_k[:, 1] - min_y[inverse]
            candidates.append((x_k, has))
        return candidates

    def _yaw_forgiving_targets(self, output_dict: dict) -> tuple[dict, torch.Tensor, dict]:
        """Swap the velocity target for the one of the best-matching pose per object.

        With x_t = (1 - t) x0 + t x1 and v = x1 - x0, the model implies the clean
        scene x0_hat = x_t - t v_pred. Scoring it against the yaw-aligned target x0*
        instead of x0 is the same loss with v* = v + (x0 - x0*) / t, and never larger
        than the plain loss (zero yaw is always a candidate).

        When the batch carries alternative resting poses (stable_poses.mode=
        'most_stable'), every alternative is yaw-aligned too and each object keeps
        the candidate with the smallest residual. The choice is detached, like the
        yaw: the model is never pushed toward one member of a set of physically
        equivalent placements.
        """
        object_ids = output_dict.get("object_ids", None)
        v_pred, v_t = output_dict["v_pred"], output_dict["v_t"]
        if object_ids is None or int(object_ids.shape[0]) != int(v_pred.shape[0]):
            raise RuntimeError(
                "unified_training.pose_invariance='yaw' needs per-token object ids for every "
                "predicted token; they are only emitted in training_mode='all_parts'."
            )
        forgive_position = self.unified_training["pose_invariance_position"]
        t = output_dict["t_all"].float().view(-1, 1)
        x_0 = output_dict["x_0"].float()
        x0_pred = output_dict["x_t"].float() - t * v_pred.detach().float()
        x0_aligned, yaw = yaw_align_targets(x0_pred, x_0, object_ids, forgive_position=forgive_position)
        pose_stats: dict[str, torch.Tensor] = {}

        candidates = self.alternative_pose_targets(
            x_0,
            object_ids,
            output_dict.get("alt_ids", None),
            output_dict.get("alt_rotations", None),
            output_dict.get("alt_counts", None),
            output_dict.get("alt_pivots", None),
        )
        if candidates:
            with torch.no_grad():
                _, inverse = torch.unique(object_ids, return_inverse=True)
                num_objects = int(inverse.max().item()) + 1
                pred = x0_pred.detach().float()

                def _object_residual(aligned: torch.Tensor) -> torch.Tensor:
                    per_row = ((pred - aligned) ** 2).sum(dim=1)
                    return torch.zeros(num_objects, device=pred.device).index_add_(0, inverse, per_row)

                aligned_list, yaw_list, residuals = [x0_aligned], [yaw], [_object_residual(x0_aligned)]
                for x_k, has in candidates:
                    aligned_k, yaw_k = yaw_align_targets(x0_pred, x_k, object_ids, forgive_position=forgive_position)
                    has_object = torch.zeros(num_objects, dtype=torch.bool, device=pred.device)
                    has_object[inverse[has]] = True
                    residual_k = torch.where(
                        has_object, _object_residual(aligned_k), torch.full((num_objects,), float("inf"), device=pred.device)
                    )
                    aligned_list.append(aligned_k)
                    yaw_list.append(yaw_k)
                    residuals.append(residual_k)
                residual = torch.stack(residuals, dim=0)  # (C, O)
                best = residual.argmin(dim=0)  # (O,)
                rows = torch.arange(int(x_0.shape[0]), device=pred.device)
                x0_aligned = torch.stack(aligned_list, dim=0)[best[inverse], rows]
                yaw = torch.stack(yaw_list, dim=0)[best, torch.arange(num_objects, device=pred.device)]
                available = torch.isfinite(residual[1:])  # (C-1, O)
                has_alternative = available.any(dim=0)
                pose_stats["pose_alt_chosen_frac"] = (
                    ((best > 0) & has_alternative).float().sum() / has_alternative.float().sum().clamp_min(1.0)
                )
                pose_stats["pose_alt_mean_count"] = available.float().sum(dim=0).mean()

        shift = torch.where(
            t >= self.POSE_ALIGN_MIN_T,
            (x_0 - x0_aligned) / t.clamp_min(self.POSE_ALIGN_MIN_T),
            torch.zeros_like(x_0),
        )
        aligned_dict = dict(output_dict)
        aligned_dict["v_t"] = v_t.float() + shift
        return aligned_dict, yaw, pose_stats

    def loss(self, output_dict: dict) -> dict:
        yaw = None
        pose_stats: dict = {}
        plain_dict = output_dict
        if self.unified_training["pose_invariance"] == "yaw":
            output_dict, yaw, pose_stats = self._yaw_forgiving_targets(output_dict)
        if self._structural_heads_enabled:
            loss_dict = super().loss(output_dict)
        else:
            loss = F.mse_loss(output_dict["v_pred"], output_dict["v_t"])
            loss_dict = {"loss": loss, "loss_flow": loss}
        if yaw is not None:
            # How much of the freedom the model uses: ~0 when it follows the yaw of x_t.
            loss_dict["pose_align_yaw_deg"] = torch.rad2deg(yaw.abs()).mean()
            # The same prediction against the unrotated target, for reference: what the
            # flow loss would be without the forgiveness (always >= loss_flow).
            loss_dict["loss_flow_unaligned"] = F.mse_loss(plain_dict["v_pred"].detach(), plain_dict["v_t"])
            # Alternative resting poses: how often an object is scored against one of
            # its tied faces instead of the most stable one, and how many it has.
            loss_dict.update(pose_stats)
        return loss_dict

    def training_step(self, data_dict: dict, batch_idx: int, dataloader_idx: int = 0):
        output_dict = self.forward(data_dict)
        loss_dict = self.loss(output_dict)
        loss = loss_dict["loss"]
        if not torch.isfinite(loss):
            return loss * 0.0
        log_metrics_on_step(self, loss_dict, prefix="train")
        return loss

    def validation_step(self, data_dict: dict, batch_idx: int, dataloader_idx: int = 0):
        output_dict = self.forward(data_dict)
        loss_dict = self.loss(output_dict)
        batch_size = len(data_dict["dataset_name"])
        # With multiple val dataloaders, the pooled loader (idx 0) keeps the
        # canonical loss metric names; per-dataset loaders contribute sampled
        # eval metrics to the meter instead (bucketed by dataset_name).
        log_losses = dataloader_idx == 0
        if log_losses:
            self.log("val/loss", loss_dict["loss"], prog_bar=True, batch_size=batch_size, add_dataloader_idx=False)
            self.log("val/loss_flow", loss_dict["loss_flow"], batch_size=batch_size, add_dataloader_idx=False)
        structural_metric_keys = (
            "loss_structural",
            "loss_contact_region",
            "loss_adjacency",
            "loss_same_object",
            "contact_region_precision",
            "contact_region_recall",
            "contact_region_f1",
            "adjacency_precision",
            "adjacency_recall",
            "adjacency_f1",
            "same_object_precision",
            "same_object_recall",
            "same_object_f1",
        )
        for key in structural_metric_keys:
            if log_losses and key in loss_dict:
                self.log(f"val/{key}", loss_dict[key], batch_size=batch_size, add_dataloader_idx=False)

        num_val_loaders = 1
        if self.trainer is not None and isinstance(self.trainer.num_val_batches, (list, tuple)):
            num_val_loaders = len(self.trainer.num_val_batches)
        # Sampling-based eval: per-dataset loaders (or the sole loader in
        # single-dataset runs), capped in batches and sampling steps.
        run_sampling = (dataloader_idx > 0 or num_val_loaders == 1) and batch_idx < self.val_sampling_batches
        if run_sampling:
            steps_backup = self.inference_sampling_steps
            self.inference_sampling_steps = self.val_sampling_steps
            try:
                self._validate_all_parts(data_dict)
            finally:
                self.inference_sampling_steps = steps_backup
        return loss_dict["loss"]

    @staticmethod
    def _packed_all_parts_metadata(
        points_per_part: torch.Tensor,
        cu_seqlens_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int]:
        valid_lengths = points_per_part[points_per_part > 0].to(
            device=cu_seqlens_batch.device,
            dtype=torch.int32,
        )
        cu_seqlens_parts = torch.zeros(
            int(valid_lengths.numel()) + 1,
            device=cu_seqlens_batch.device,
            dtype=torch.int32,
        )
        if int(valid_lengths.numel()) > 0:
            cu_seqlens_parts[1:] = valid_lengths.cumsum(dim=0)
            max_seqlen_part = int(valid_lengths.max().item())
        else:
            max_seqlen_part = 0
        sample_lengths = cu_seqlens_batch[1:] - cu_seqlens_batch[:-1]
        max_seqlen_batch = int(sample_lengths.max().item()) if int(sample_lengths.numel()) > 0 else 0
        return cu_seqlens_parts, max_seqlen_part, max_seqlen_batch

    @torch.inference_mode()
    def _sample_all_parts_rectified_flow(self, data_dict: dict) -> torch.Tensor:
        """Sample every valid part as a query, matching all-parts training."""
        data_dict = self._ensure_online_features(data_dict)
        x_0 = data_dict["pointclouds_gt"]
        cond = data_dict["pointclouds"]
        cond_normals = data_dict["pointclouds_normals"]
        local_features = data_dict.get("features", None)
        points_per_part = data_dict["points_per_part"]
        cu_seqlens_batch = data_dict["cu_seqlens"].to(x_0.device, dtype=torch.int32)
        cu_seqlens_parts, max_seqlen_part, max_seqlen_batch = self._packed_all_parts_metadata(
            points_per_part,
            cu_seqlens_batch,
        )

        sample_lengths = (cu_seqlens_batch[1:] - cu_seqlens_batch[:-1]).to(dtype=torch.long)
        point_scales = data_dict.get("point_scales", None)
        if point_scales is not None:
            scales_all = point_scales.to(device=x_0.device, dtype=x_0.dtype)
        else:
            scales = data_dict["scales"].view(-1).to(device=x_0.device, dtype=x_0.dtype)
            scales_all = torch.repeat_interleave(scales, sample_lengths)

        # Per-point metric part extents from the cached surface areas, in the same
        # row-major valid-part order as cu_seqlens_parts.
        part_areas = data_dict.get("surface_area_per_part", None)
        part_extents_all = None
        if part_areas is not None:
            ppp = points_per_part.to(device=x_0.device, dtype=torch.long)
            valid = ppp > 0
            part_extents_all = torch.repeat_interleave(
                torch.sqrt(part_areas.to(device=x_0.device, dtype=x_0.dtype)[valid].clamp_min(0.0)),
                ppp[valid],
            )

        x_t = self._sample_prior_like(x_0)
        anchor_indices = data_dict.get("anchor_indices", None)
        if anchor_indices is not None:
            anchor_indices = anchor_indices.to(device=x_0.device, dtype=torch.bool)
        if not self.anchor_free and anchor_indices is not None:
            x_t[anchor_indices] = x_0[anchor_indices]
        anchor_flags = None if self.unified_training["hide_anchor_flags"] else anchor_indices

        role_ids = torch.ones((x_0.shape[0],), device=x_0.device, dtype=torch.long)
        q_mask = torch.ones((x_0.shape[0],), device=x_0.device, dtype=torch.bool)
        dt = 1.0 / self.inference_sampling_steps
        sample_flow_model = self._flow_model_for_sampling()

        for step in range(self.inference_sampling_steps):
            t_val = 1.0 - step * dt
            timesteps_all = torch.full((x_0.shape[0],), t_val, device=x_0.device, dtype=x_0.dtype)
            flow_pred = sample_flow_model(
                x_all=x_t,
                timesteps_all=timesteps_all,
                cond_coord_all=cond,
                cond_normals_all=cond_normals,
                local_features_all=local_features,
                scales_all=scales_all,
                role_ids=role_ids,
                cu_seqlens_parts=cu_seqlens_parts,
                cu_seqlens_batch=cu_seqlens_batch,
                q_mask=q_mask,
                max_seqlen_part=max_seqlen_part,
                max_seqlen_batch=max_seqlen_batch,
                anchor_indices_all=anchor_flags,
                part_extents_all=part_extents_all,
            )
            x_t = x_t - dt * self._velocity_for_sampling(flow_pred)
            if not self.anchor_free and anchor_indices is not None:
                x_t[anchor_indices] = x_0[anchor_indices]

        return x_t

    @staticmethod
    def _gauge_pose_diagnostics(
        data_dict: dict,
        b: int,
        object_ids: torch.Tensor,
        reference_flags: torch.Tensor,
        rot_gt: torch.Tensor,
        trans_gt: torch.Tensor,
        rot_pred: torch.Tensor,
        trans_pred: torch.Tensor,
        gauge_rot: torch.Tensor,
        gauge_trans: torch.Tensor,
        tokens_gt: torch.Tensor,
        points_per_part_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-object tilt (deg) and vertical offset of the gauge, against the best candidate pose.

        Without alternatives this is the plain gauge: a pure yaw has no tilt and no
        vertical shift. With alternative resting poses (``pose_alternatives`` in the
        batch) each object is also measured against its tied faces, candidate k
        having GT poses ``R' = Q_k R_gt`` and ``t' = Q_k (t_gt - p) + p + f_k`` (``f_k``
        the re-floor shift of its GT tokens), and the candidate with the least tilt
        is reported. The identity is always a candidate, so values can only drop.
        """
        tilt = torch.rad2deg(torch.acos(gauge_rot[:, 1, 1].clamp(-1.0, 1.0)))
        floor_offset = gauge_trans[:, 1].abs()
        alternatives = data_dict.get("pose_alternatives", None)
        if alternatives is None:
            return tilt, floor_offset
        alternatives = alternatives[b].to(device=gauge_rot.device, dtype=torch.float32)  # (O, A, 3, 3)
        counts = data_dict["pose_alternative_count"][b].to(gauge_rot.device)
        pivots = data_dict["pose_pivot"][b].to(device=gauge_rot.device, dtype=torch.float32)
        # Gauges come in torch.unique(object_ids) order, one per object with a reference.
        gauge_objects = [
            obj for obj in torch.unique(object_ids).tolist()
            if bool(reference_flags[object_ids == obj].any())
        ]
        # Token -> object map for the re-floor shift of each candidate.
        part_counts = points_per_part_b.to(gauge_rot.device, dtype=torch.long)
        valid_parts = torch.nonzero(part_counts > 0, as_tuple=False).flatten()
        token_part = torch.repeat_interleave(valid_parts, part_counts[valid_parts])
        token_part = token_part[: int(tokens_gt.shape[0])]
        part_object = torch.full((int(part_counts.shape[0]),), -1, dtype=torch.long, device=gauge_rot.device)
        object_parts = data_dict.get("object_parts", None)
        if object_parts is not None:
            part_object = object_parts[b].to(gauge_rot.device, dtype=torch.long)
        else:
            part_object[valid_parts] = 0
        token_object = part_object[token_part]
        tokens = tokens_gt.to(device=gauge_rot.device, dtype=torch.float32)
        for i, obj in enumerate(gauge_objects):
            if obj < 0 or obj >= int(counts.shape[0]) or int(counts[obj].item()) <= 0:
                continue
            members = torch.nonzero(object_ids == obj, as_tuple=False).flatten()
            a = int(members[reference_flags[members]][0])
            obj_tokens = tokens[token_object == obj]
            p = pivots[obj]
            best_tilt, best_offset = tilt[i], floor_offset[i]
            for k in range(int(counts[obj].item())):
                q = alternatives[obj, k]
                gauge_k = q @ gauge_rot[i]
                tilt_k = torch.rad2deg(torch.acos(gauge_k[1, 1].clamp(-1.0, 1.0)))
                if tilt_k < best_tilt:
                    floor_k = -((obj_tokens - p) @ q.T + p)[:, 1].min() if int(obj_tokens.shape[0]) > 0 else 0.0
                    t_k = q @ (trans_gt[a] - p) + p + torch.tensor([0.0, float(floor_k), 0.0], device=q.device)
                    gauge_trans_k = t_k - gauge_k @ trans_pred[a]
                    best_tilt, best_offset = tilt_k, gauge_trans_k[1].abs()
            tilt[i], floor_offset[i] = best_tilt, best_offset
        return tilt, floor_offset

    @torch.inference_mode()
    def _validate_all_parts(self, data_dict: dict) -> None:
        from scipy.optimize import linear_sum_assignment

        pointclouds_pred = self._sample_all_parts_rectified_flow(data_dict)
        x_0 = data_dict["pointclouds_gt"]
        # coord_unscale (not `scales`): this rescales sampled/GT coordinates back to
        # real meters for metric reporting only. `scales`/`point_scales` remain the
        # model's conditioning input and must not be touched here (see dataset.py's
        # coord_unscale comment for why the two diverge under scale_mode='real_world').
        scales = data_dict.get("coord_unscale", data_dict["scales"]).view(-1).to(device=x_0.device, dtype=x_0.dtype)
        cu_seqlens_batch = data_dict["cu_seqlens"].to(x_0.device, dtype=torch.long)
        points_per_part = data_dict["points_per_part"]
        dataset_names = data_dict["dataset_name"]

        object_cds = []
        part_accs = []
        rot_errors = []
        trans_errors = []
        pa_5ks = []
        cd_5ks = []
        pa_5ks_aligned = []
        cd_5ks_aligned = []
        upright_tilts = []
        floor_offsets = []
        metric_dataset_names = []
        surf_available = (
            "surface_points" in data_dict and "surface_points_per_part" in data_dict
        )
        if surf_available:
            # (B, max_rows, 3): per-sample padded, rows part-major within a sample.
            surf_points_all = data_dict["surface_points"].to(device=x_0.device, dtype=x_0.dtype)
            surf_counts_all = data_dict["surface_points_per_part"].to(
                device=x_0.device, dtype=torch.long
            )
            rotations_all = data_dict["rotations"].to(device=x_0.device, dtype=x_0.dtype)
            translations_all = data_dict["translations"].to(device=x_0.device, dtype=x_0.dtype)
        for b in range(int(scales.shape[0])):
            st = int(cu_seqlens_batch[b].item())
            ed = int(cu_seqlens_batch[b + 1].item())
            if ed <= st:
                continue
            scale_b = scales[b]
            gt_scaled = x_0[st:ed] * scale_b
            pred_scaled = pointclouds_pred[st:ed] * scale_b

            cd, _ = chamfer_distance(
                gt_scaled.unsqueeze(0),
                pred_scaled.unsqueeze(0),
                single_directional=False,
                point_reduction="mean",
                batch_reduction=None,
            )
            object_cds.append(cd.reshape(()))

            # Per-part accuracy via Hungarian matching
            lengths = points_per_part[b]
            valid_lengths = [int(l) for l in lengths if l > 0]
            n_parts = len(valid_lengths)
            if n_parts >= 2:
                gt_parts = torch.split(gt_scaled, valid_lengths, dim=0)
                pred_parts = torch.split(pred_scaled, valid_lengths, dim=0)
                from torch.nn.utils.rnn import pad_sequence
                max_len = max(valid_lengths)
                gt_padded = pad_sequence(list(gt_parts), batch_first=True)
                pred_padded = pad_sequence(list(pred_parts), batch_first=True)
                lens_t = torch.tensor(valid_lengths, device=x_0.device, dtype=torch.long)

                gt_exp = gt_padded.unsqueeze(1).expand(n_parts, n_parts, max_len, 3).reshape(-1, max_len, 3)
                pred_exp = pred_padded.unsqueeze(0).expand(n_parts, n_parts, max_len, 3).reshape(-1, max_len, 3)
                len_x = lens_t.unsqueeze(1).expand(n_parts, n_parts).reshape(-1)
                len_y = lens_t.unsqueeze(0).expand(n_parts, n_parts).reshape(-1)
                cd_all, _ = chamfer_distance(
                    x=gt_exp, y=pred_exp,
                    x_lengths=len_x, y_lengths=len_y,
                    single_directional=False,
                    point_reduction="mean",
                    batch_reduction=None,
                )
                cd_mat = cd_all.view(n_parts, n_parts)
                cost_mat = (cd_mat >= self.PART_ACC_CHAMFER_THRESHOLD).float().cpu().numpy()
                row_ind, col_ind = linear_sum_assignment(cost_mat)
                matched = (cd_mat[row_ind, col_ind] < self.PART_ACC_CHAMFER_THRESHOLD).sum().item()
                part_accs.append(torch.tensor(matched / n_parts, device=x_0.device))
            else:
                part_accs.append(torch.tensor(1.0, device=x_0.device))

            # Per-part rotation/translation errors: fit rigid transforms from the
            # sampled points (Procrustes), compare against GT via symmetry-aware
            # ICP. Clouds are pre-scaled to meters, so TE is metric; anchors are
            # excluded inside compute_transform_errors.
            from .eval.metrics import compute_transform_errors
            from .procrustes import fit_transformations

            cond_scaled = (
                data_dict["pointclouds"][st:ed].to(device=x_0.device, dtype=x_0.dtype) * scale_b
            )
            ppp_b = points_per_part[b : b + 1].to(x_0.device)
            anchors_b = data_dict["anchor_parts"][b : b + 1].to(device=x_0.device, dtype=torch.bool)
            rot_pred, trans_pred = fit_transformations(
                cond_scaled.view(1, -1, 3).float(), pred_scaled.view(1, -1, 3).float(), ppp_b
            )
            re_b, te_b = compute_transform_errors(
                cond_scaled.view(1, -1, 3).float(),
                gt_scaled.view(1, -1, 3).float(),
                rot_pred,
                trans_pred,
                ppp_b,
                anchors_b,
            )
            rot_errors.append(re_b.reshape(()))
            trans_errors.append(te_b.reshape(()))

            # Metrics on a fixed ~5k-point surface sample placed by the fitted vs GT
            # per-part rigid transforms, scored in normalized coordinates (no scale_b).
            # The token count never enters.
            if surf_available:
                surf_counts_b = surf_counts_all[b]
                sample_rows = surf_points_all[b]
                row = 0
                surface_parts = []
                part_ids = []
                rot_gt_l, trans_gt_l, rot_pred_l, trans_pred_l = [], [], [], []
                for p in range(int(surf_counts_b.shape[0])):
                    c = int(surf_counts_b[p].item())
                    if c <= 0:
                        continue
                    surface_parts.append(sample_rows[row : row + c])
                    row += c
                    part_ids.append(p)
                    rot_gt_l.append(rotations_all[b, p])
                    trans_gt_l.append(translations_all[b, p])
                    rot_pred_l.append(rot_pred[0, p])
                    # fitted on scale_b-scaled clouds: R is scale-invariant, t scales
                    trans_pred_l.append(trans_pred[0, p] / scale_b)
                pa_5k, cd_5k = compute_pose_metrics_5k(
                    surface_parts,
                    torch.stack(rot_gt_l),
                    torch.stack(trans_gt_l),
                    torch.stack(rot_pred_l),
                    torch.stack(trans_pred_l),
                    num_points=self.VAL_5K_POINTS,
                    min_points_per_part=self.VAL_5K_MIN_POINTS_PER_PART,
                    threshold=self.PART_ACC_5K_THRESHOLD,
                )
                pa_5ks.append(pa_5k)
                cd_5ks.append(cd_5k)

                # Unclamped runs: the same metrics after fixing each object's gauge on
                # its reference part. The gap to the raw pair above is how often the
                # model assembled an object correctly but in another frame.
                if self.anchor_free:
                    part_ids_t = torch.tensor(part_ids, device=x_0.device, dtype=torch.long)
                    object_parts = data_dict.get("object_parts", None)
                    if object_parts is not None:
                        object_ids = object_parts[b].to(x_0.device)[part_ids_t]
                    else:
                        object_ids = torch.zeros_like(part_ids_t)
                    rot_al, trans_al, gauge_rot, gauge_trans = align_objects_on_references(
                        torch.stack(rot_pred_l).float(),
                        torch.stack(trans_pred_l).float(),
                        torch.stack(rot_gt_l).float(),
                        torch.stack(trans_gt_l).float(),
                        object_ids,
                        anchors_b[0][part_ids_t],
                        return_gauges=True,
                    )
                    # The aligned metrics forgive any rigid offset, so they
                    # cannot tell whether objects come out upright on the floor. The
                    # gauge itself can: a pure yaw has no tilt and no vertical shift.
                    if self.unified_training["pose_invariance"] == "yaw" and int(gauge_rot.shape[0]) > 0:
                        tilt, floor_offset = self._gauge_pose_diagnostics(
                            data_dict, b, object_ids, anchors_b[0][part_ids_t],
                            torch.stack(rot_gt_l).float(), torch.stack(trans_gt_l).float(),
                            torch.stack(rot_pred_l).float(), torch.stack(trans_pred_l).float(),
                            gauge_rot, gauge_trans, x_0[st:ed], points_per_part[b],
                        )
                        upright_tilts.append(tilt.mean())
                        floor_offsets.append((floor_offset * scale_b).mean())
                    pa_al, cd_al = compute_pose_metrics_5k(
                        surface_parts,
                        torch.stack(rot_gt_l),
                        torch.stack(trans_gt_l),
                        rot_al,
                        trans_al,
                        num_points=self.VAL_5K_POINTS,
                        min_points_per_part=self.VAL_5K_MIN_POINTS_PER_PART,
                        threshold=self.PART_ACC_5K_THRESHOLD,
                    )
                    pa_5ks_aligned.append(pa_al)
                    cd_5ks_aligned.append(cd_al)

            metric_dataset_names.append(dataset_names[b])

        if object_cds:
            extra_5k = (
                dict(
                    part_accuracy_5k=torch.stack(pa_5ks),
                    object_chamfer_5k=torch.stack(cd_5ks),
                )
                if pa_5ks
                else {}
            )
            if pa_5ks_aligned:
                extra_5k.update(
                    part_accuracy_5k_aligned=torch.stack(pa_5ks_aligned),
                    object_chamfer_5k_aligned=torch.stack(cd_5ks_aligned),
                )
            if upright_tilts and len(upright_tilts) == len(object_cds):
                extra_5k.update(
                    upright_tilt_deg=torch.stack(upright_tilts),
                    floor_offset_m=torch.stack(floor_offsets),
                )
            self.meter.add_metrics(
                dataset_names=metric_dataset_names,
                object_chamfer=torch.stack(object_cds),
                part_accuracy=torch.stack(part_accs),
                rotation_error_deg=torch.stack(rot_errors),
                translation_error_m=torch.stack(trans_errors),
                **extra_5k,
            )

    def on_validation_epoch_end(self):
        metrics = self.meter.compute_average()
        log_metrics_on_epoch(self, metrics, prefix="val")
        # Reset so each val epoch reports its own averages; without this the
        # meter accumulates across the entire run (pre-existing behavior).
        self.meter.reset()
        return metrics
