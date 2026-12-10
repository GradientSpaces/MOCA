"""Base Lightning module: structural heads, losses and optimiser for variable-length token batches."""

import inspect
import logging
from functools import partial

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils.checkpoint import get_rng_state, set_rng_state
from .utils.logging import MetricsMeter


logger = logging.getLogger(__name__)


class FlowAssemblyBase(L.LightningModule):
    """Flow model base operating on flattened variable-length token batches."""

    def __init__(
        self,
        flow_model: nn.Module,
        optimizer: "partial[torch.optim.Optimizer]",
        feature_extractor: nn.Module | None = None,
        lr_scheduler: "partial[torch.optim.lr_scheduler._LRScheduler]" = None,
        frozen_encoder: bool = True,
        anchor_free: bool = True,
        timestep_sampling: str = "u_shaped",
        inference_sampling_steps: int = 20,
        prior_std: float = 1.0,
        structural_heads: dict | None = None,
    ):
        super().__init__()
        self.flow_model = flow_model
        self.feature_extractor = feature_extractor
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.frozen_encoder = bool(frozen_encoder)
        self.anchor_free = anchor_free
        self.timestep_sampling = timestep_sampling
        self.inference_sampling_steps = inference_sampling_steps
        self.prior_std = float(prior_std)
        if self.prior_std <= 0.0:
            raise ValueError(f"model.prior_std must be positive, got {self.prior_std}.")
        self.structural_heads = self._build_structural_heads_config(structural_heads)
        self._structural_heads_enabled = bool(self.structural_heads["enabled"])
        flow_forward_params = inspect.signature(self.flow_model.forward).parameters
        flow_forward_accepts_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in flow_forward_params.values()
        )
        self._flow_model_supports_structure_hidden = (
            "return_structure_hidden" in flow_forward_params or flow_forward_accepts_kwargs
        )
        self._flow_model_supports_object_indices = (
            "object_indices" in flow_forward_params or flow_forward_accepts_kwargs
        )
        if self._structural_heads_enabled and not self._flow_model_supports_structure_hidden:
            raise ValueError(
                "structural_heads.enabled=true requires a flow_model that supports "
                "forward(..., return_structure_hidden=True)."
            )
        if self._structural_heads_enabled:
            self._configure_flow_structural_layer()
            self._build_structural_heads()

        if self.feature_extractor is not None:
            flow_local_dim = getattr(getattr(self.flow_model, "encoding_manager", None), "local_feat_dim", None)
            encoder_dim = getattr(self.feature_extractor, "pc_feat_dim", None)
            if flow_local_dim is not None and encoder_dim is not None and int(flow_local_dim) != int(encoder_dim):
                raise ValueError(
                    f"Feature dim mismatch: feature_extractor.pc_feat_dim={int(encoder_dim)} "
                    f"but flow_model.local_feat_dim={int(flow_local_dim)}."
                )

        self.meter = MetricsMeter(self)
        self._freeze_encoder()

    @staticmethod
    def _velocity_for_sampling(flow_pred):
        if isinstance(flow_pred, tuple):
            return flow_pred[0]
        return flow_pred

    def _flow_model_for_sampling(self):
        return self.flow_model

    @staticmethod
    def _build_structural_heads_config(cfg: dict | None) -> dict:
        cfg = {} if cfg is None else dict(cfg)
        target_source = str(cfg.get("target_source", "token_radius"))
        if target_source not in {"token_radius", "overlap_threshold"}:
            raise ValueError(
                "structural_heads.target_source must be one of "
                "{'token_radius', 'overlap_threshold'}, "
                f"got {target_source!r}."
            )
        return {
            "enabled": bool(cfg.get("enabled", False)),
            "layer": int(cfg.get("layer", 3)),
            "contact_loss_weight": float(cfg.get("contact_loss_weight", 0.1)),
            "adjacency_loss_weight": float(cfg.get("adjacency_loss_weight", 0.1)),
            "same_object_loss_weight": float(cfg.get("same_object_loss_weight", 0.0)),
            "contact_pos_weight": cfg.get("contact_pos_weight", "auto"),
            "adjacency_pos_weight": cfg.get("adjacency_pos_weight", "auto"),
            "same_object_pos_weight": cfg.get("same_object_pos_weight", "auto"),
            "target_source": target_source,
            "radius_factor": float(cfg.get("radius_factor", 2.0)),
            "target_chunk_size": int(cfg.get("target_chunk_size", 2048)),
        }

    @staticmethod
    def structural_head_modules(embed_dim: int) -> dict[str, nn.Module]:
        """Build the structural heads for a given width; returns ``{attribute_name: module}``."""
        embed_dim = int(embed_dim)
        if embed_dim <= 0:
            raise ValueError(f"flow_model.embed_dim must be > 0 for structural heads, got {embed_dim}.")

        def _pair_head() -> nn.Module:
            return nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, 256),
                nn.SiLU(),
                nn.Linear(256, 128),
            )

        modules: dict[str, nn.Module] = {
            "contact_region_head": nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, 1),
            ),
            "adjacency_head": _pair_head(),
            "same_object_head": _pair_head(),
        }
        return modules

    def _build_structural_heads(self) -> None:
        embed_dim = int(getattr(self.flow_model, "embed_dim", 512))
        modules = self.structural_head_modules(embed_dim)

        # Assignment order matches the original implementation so that a fresh
        # model built with a given seed initializes identically.
        self.contact_region_head = modules["contact_region_head"]
        self.adjacency_head = modules["adjacency_head"]
        self.adjacency_affine = nn.Parameter(torch.empty(128, 128))
        nn.init.xavier_uniform_(self.adjacency_affine)
        self.floor_adjacency_embedding = nn.Parameter(torch.empty(128))
        nn.init.normal_(self.floor_adjacency_embedding, std=0.02)
        self.same_object_head = modules["same_object_head"]
        self.same_object_affine = nn.Parameter(torch.empty(128, 128))
        nn.init.xavier_uniform_(self.same_object_affine)

    def _configure_flow_structural_layer(self) -> None:
        layer = int(self.structural_heads["layer"])
        transformer_layers = getattr(self.flow_model, "transformer_layers", None)
        if transformer_layers is not None:
            num_layers = len(transformer_layers)
            if layer <= 0 or layer > num_layers:
                raise ValueError(
                    "structural_heads.layer must be in [1, flow_model.num_layers], "
                    f"got layer={layer}, num_layers={num_layers}."
                )
        if hasattr(self.flow_model, "structural_layer"):
            self.flow_model.structural_layer = layer

    def _freeze_encoder(self, eval_mode: bool = False):
        if self.feature_extractor is None:
            return
        should_freeze_backbone = self.frozen_encoder or eval_mode
        if should_freeze_backbone:
            self.feature_extractor.eval()
            if hasattr(self.feature_extractor, "set_backbone_trainable"):
                self.feature_extractor.set_backbone_trainable(False)
            else:
                for module in self.feature_extractor.modules():
                    module.eval()
                for param in self.feature_extractor.parameters():
                    param.requires_grad = False
        else:
            self.feature_extractor.train()
            if hasattr(self.feature_extractor, "set_backbone_trainable"):
                self.feature_extractor.set_backbone_trainable(True)
            else:
                for module in self.feature_extractor.modules():
                    module.train()
                for param in self.feature_extractor.parameters():
                    param.requires_grad = True

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self._freeze_encoder()

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()
        self._freeze_encoder(eval_mode=True)

    def _ensure_online_features(self, data_dict: dict) -> dict:
        if self.feature_extractor is None:
            return data_dict
        encoded = self.feature_extractor(data_dict)
        out = dict(data_dict)
        out["features"] = encoded["features"]
        return out

    def _sample_prior_like(self, reference: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(reference) * self.prior_std

    @staticmethod
    def _part_ranges_for_sample(
        counts: torch.Tensor,
        sample_start: int,
    ) -> list[tuple[int, int, int]]:
        ranges: list[tuple[int, int, int]] = []
        cursor = int(sample_start)
        for part_idx, count in enumerate(counts.to(torch.long).tolist()):
            count = int(count)
            if count <= 0:
                continue
            ranges.append((part_idx, cursor, cursor + count))
            cursor += count
        return ranges

    def _predict_structural_heads(
        self,
        structure_hidden: torch.Tensor,
        points_per_part: torch.Tensor,
        cu_seqlens_batch: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        contact_logits = self.contact_region_head(structure_hidden).squeeze(-1)
        token_part_features = self.adjacency_head(structure_hidden)
        token_same_object_features = self.same_object_head(structure_hidden)
        batch_size, max_parts = int(points_per_part.shape[0]), int(points_per_part.shape[1])
        part_features = token_part_features.new_zeros((batch_size, max_parts, token_part_features.shape[-1]))
        same_object_part_features = token_same_object_features.new_zeros(
            (batch_size, max_parts, token_same_object_features.shape[-1])
        )
        part_valid = torch.zeros((batch_size, max_parts), device=structure_hidden.device, dtype=torch.bool)

        for b in range(batch_size):
            sample_start = int(cu_seqlens_batch[b].item())
            for part_idx, st, ed in self._part_ranges_for_sample(points_per_part[b], sample_start):
                part_features[b, part_idx] = token_part_features[st:ed].mean(dim=0)
                same_object_part_features[b, part_idx] = token_same_object_features[st:ed].mean(dim=0)
                part_valid[b, part_idx] = True

        with torch.amp.autocast(structure_hidden.device.type, enabled=False):
            floor_feature = self.floor_adjacency_embedding.to(
                device=part_features.device,
                dtype=part_features.dtype,
            ).view(1, 1, -1).expand(batch_size, 1, -1)
            node_features_f = torch.cat([part_features, floor_feature], dim=1).float()
            left = torch.matmul(node_features_f, self.adjacency_affine.float())
            adjacency_logits = torch.matmul(left, node_features_f.transpose(-1, -2))
            adjacency_logits = 0.5 * (adjacency_logits + adjacency_logits.transpose(-1, -2))

            so_f = same_object_part_features.float()
            so_left = torch.matmul(so_f, self.same_object_affine.float())
            same_object_logits = torch.matmul(so_left, so_f.transpose(-1, -2))
            same_object_logits = 0.5 * (same_object_logits + same_object_logits.transpose(-1, -2))
        node_valid = torch.cat(
            [part_valid, torch.ones((batch_size, 1), device=part_valid.device, dtype=torch.bool)],
            dim=1,
        )
        return {
            "contact_region_logits": contact_logits,
            "adjacency_logits": adjacency_logits,
            "adjacency_part_valid": part_valid,
            "adjacency_node_valid": node_valid,
            "same_object_logits": same_object_logits,
            "same_object_part_valid": part_valid,
        }

    @staticmethod
    def _binary_classification_metrics(
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        prefix: str = "",
        threshold: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        pred = torch.sigmoid(logits) >= threshold
        target_bool = target >= 0.5
        valid = None if mask is None else mask.to(device=logits.device, dtype=target.dtype)
        tp_values = (pred & target_bool).to(dtype=target.dtype)
        fp_values = (pred & ~target_bool).to(dtype=target.dtype)
        fn_values = (~pred & target_bool).to(dtype=target.dtype)
        if valid is not None:
            tp_values = tp_values * valid
            fp_values = fp_values * valid
            fn_values = fn_values * valid
        tp = tp_values.sum()
        fp = fp_values.sum()
        fn = fn_values.sum()
        precision = tp / (tp + fp).clamp_min(1.0)
        recall = tp / (tp + fn).clamp_min(1.0)
        f1 = (2.0 * precision * recall) / (precision + recall).clamp_min(torch.finfo(target.dtype).eps)
        return {
            f"{prefix}_precision": precision,
            f"{prefix}_recall": recall,
            f"{prefix}_f1": f1,
        }

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return values.mean() if int(values.numel()) > 0 else values.new_zeros(())
        mask_f = mask.to(device=values.device, dtype=values.dtype)
        return (values * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    @staticmethod
    def _masked_binary_cross_entropy_with_logits(
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        pos_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss = F.binary_cross_entropy_with_logits(
            logits,
            target,
            pos_weight=pos_weight,
            reduction="none",
        )
        mask_f = mask.to(device=loss.device, dtype=loss.dtype)
        return (loss * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    @staticmethod
    def _resolve_pos_weight(
        setting,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if isinstance(setting, str) and setting == "auto":
            if mask is not None:
                mask_f = mask.to(device=target.device, dtype=target.dtype)
                positives = (target * mask_f).sum()
                selected_count = mask_f.sum()
            else:
                positives = target.sum()
                selected_count = target.new_tensor(float(target.numel()))
            negatives = selected_count - positives
            ratio = negatives / positives.clamp_min(torch.finfo(target.dtype).eps)
            valid = (selected_count > 0.0) & (positives > 0.0) & (negatives > 0.0)
            return torch.where(valid, ratio, target.new_tensor(1.0)).detach()
        if setting is None:
            return target.new_tensor(1.0)
        return target.new_tensor(float(setting))

    def _structural_loss(self, output_dict: dict) -> dict[str, torch.Tensor]:
        if not self._structural_heads_enabled:
            return {}

        contact_logits = output_dict["contact_region_logits"].float()
        contact_target = output_dict["contact_region_target"].to(device=contact_logits.device, dtype=torch.float32)
        contact_pos_weight = self._resolve_pos_weight(
            self.structural_heads["contact_pos_weight"],
            contact_target,
        )
        contact_loss = F.binary_cross_entropy_with_logits(
            contact_logits,
            contact_target,
            pos_weight=contact_pos_weight,
            reduction="mean",
        )

        adjacency_logits = output_dict["adjacency_logits"].float()
        adjacency_target = output_dict["adjacency_target"].to(device=adjacency_logits.device, dtype=torch.float32)
        adjacency_valid_mask = output_dict["adjacency_valid_mask"].to(device=adjacency_logits.device, dtype=torch.bool)
        adjacency_pos_weight = self._resolve_pos_weight(
            self.structural_heads["adjacency_pos_weight"],
            adjacency_target,
            mask=adjacency_valid_mask,
        )
        adjacency_loss = self._masked_binary_cross_entropy_with_logits(
            adjacency_logits,
            adjacency_target,
            adjacency_valid_mask,
            pos_weight=adjacency_pos_weight,
        )

        same_object_loss = adjacency_logits.new_zeros(())
        same_object_loss_weight = float(self.structural_heads["same_object_loss_weight"])
        if same_object_loss_weight > 0.0 and "same_object_logits" in output_dict:
            same_object_logits = output_dict["same_object_logits"].float()
            same_object_target = output_dict["same_object_target"].to(device=same_object_logits.device, dtype=torch.float32)
            same_object_valid_mask = output_dict["same_object_valid_mask"].to(device=same_object_logits.device, dtype=torch.bool)
            same_object_pos_weight = self._resolve_pos_weight(
                self.structural_heads["same_object_pos_weight"],
                same_object_target,
                mask=same_object_valid_mask,
            )
            same_object_loss = self._masked_binary_cross_entropy_with_logits(
                same_object_logits,
                same_object_target,
                same_object_valid_mask,
                pos_weight=same_object_pos_weight,
            )

        structural_loss = (
            float(self.structural_heads["contact_loss_weight"]) * contact_loss
            + float(self.structural_heads["adjacency_loss_weight"]) * adjacency_loss
            + same_object_loss_weight * same_object_loss
        )
        contact_positive_rate = contact_target.mean() if int(contact_target.numel()) > 0 else contact_target.new_zeros(())
        adjacency_positive_rate = self._masked_mean(adjacency_target, adjacency_valid_mask)
        structural_target_threshold = output_dict.get("structural_target_threshold", None)
        if isinstance(structural_target_threshold, torch.Tensor) and int(structural_target_threshold.numel()) > 0:
            structural_target_threshold_mean = structural_target_threshold.float().mean()
        else:
            structural_target_threshold_mean = contact_target.new_zeros(())
        metrics = {}
        metrics.update(
            self._binary_classification_metrics(
                contact_logits,
                contact_target,
                prefix="contact_region",
            )
        )
        metrics.update(
            self._binary_classification_metrics(
                adjacency_logits,
                adjacency_target,
                mask=adjacency_valid_mask,
                prefix="adjacency",
            )
        )
        result = {
            "loss_contact_region": contact_loss,
            "loss_adjacency": adjacency_loss,
            "loss_structural": structural_loss,
            "contact_region_positive_rate": contact_positive_rate,
            "adjacency_positive_rate": adjacency_positive_rate,
            "structural_target_threshold_mean": structural_target_threshold_mean,
            **metrics,
        }
        if same_object_loss_weight > 0.0 and "same_object_logits" in output_dict:
            result["loss_same_object"] = same_object_loss
            result.update(
                self._binary_classification_metrics(
                    output_dict["same_object_logits"].float(),
                    output_dict["same_object_target"].to(device=adjacency_logits.device, dtype=torch.float32),
                    mask=output_dict["same_object_valid_mask"].to(device=adjacency_logits.device, dtype=torch.bool),
                    prefix="same_object",
                )
            )
        return result

    def loss(self, output_dict: dict):
        v_pred = output_dict["v_pred"]
        v_t = output_dict["v_t"]

        loss = F.mse_loss(v_pred, v_t, reduction="mean")
        total_loss = loss
        structural_loss_dict = self._structural_loss(output_dict)
        if structural_loss_dict:
            total_loss = total_loss + structural_loss_dict["loss_structural"]
        loss_dict = {
            "loss": total_loss,
            "norm_v_pred": v_pred.norm(dim=-1).mean(),
            "norm_v_t": v_t.norm(dim=-1).mean(),
        }
        if structural_loss_dict:
            loss_dict["loss"] = total_loss
            loss_dict["loss_total"] = total_loss
            loss_dict["loss_flow"] = loss
            loss_dict.update(structural_loss_dict)
        return loss_dict

    def on_save_checkpoint(self, checkpoint):
        checkpoint["rng_state"] = get_rng_state()
        return super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint):
        if "rng_state" in checkpoint:
            set_rng_state(checkpoint["rng_state"])
        super().on_load_checkpoint(checkpoint)

    def configure_optimizers(self):
        optimizer = self.optimizer(self.parameters())
        if self.lr_scheduler is None:
            return {"optimizer": optimizer}
        lr_scheduler = self.lr_scheduler(optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
        }
