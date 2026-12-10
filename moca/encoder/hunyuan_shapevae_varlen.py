"""Online frozen Hunyuan ShapeVAE features for the varlen pipeline.

The varlen flow model's tokens are FPS-selected surface points chosen by the
dataset (``use_online_hunyuan_tokens``). ``encode_cross`` + ``encode_post``
drive the ShapeVAE point encoder with those externally chosen query points
instead of its internal randperm+FPS selection, so latent ``i`` corresponds
exactly to query point ``i`` and the whole path is RNG-free.
``HunyuanShapeVAEVarLenFeatures`` wraps them as a zero-parameter varlen
feature extractor: one latent per token (64/128/1024-d, see `readout`),
encoded per part in the
observed (augmented) pose.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .hunyuan_shapevae import HUNYUAN_SCALE, VAE_KWARGS, _import_shapevae


@torch.no_grad()
def encode_cross(
    vae,
    pc: torch.Tensor,
    feats: torch.Tensor,
    query_index: torch.Tensor,
) -> torch.Tensor:
    """Run the per-query half of the ShapeVAE encoder with injected queries.

    Reproduces ``PointCrossAttentionEncoder.forward`` (Hunyuan3D-2
    ``attention_blocks.py``) up to and including ``cross_attn``, with
    ``sample_points_and_latents`` replaced by direct gathering: the query set
    is ``pc[b, query_index[b]]`` and the cross-attention context is the full
    input cloud. Every op on the query axis here (LayerNorm, cross-attention,
    MLP) treats query rows independently, so padding a row's query set never
    perturbs its real queries.

    Args:
        vae: frozen ShapeVAE in eval mode (fp16 expected).
        pc: ``(B, N, 3)`` surface points in Hunyuan's normalized bbox frame.
        feats: ``(B, N, C)`` per-point features, ``[normal(3), sharp_flag(1)]``.
        query_index: ``(B, K)`` int64 indices into the ``N`` axis.

    Returns:
        ``(B, K, width)`` cross-attention latents, latent i <-> query i.
    """
    encoder = vae.encoder
    if int(encoder.point_feats) != int(feats.shape[-1]):
        raise ValueError(
            f"feats last dim {int(feats.shape[-1])} does not match "
            f"encoder.point_feats {int(encoder.point_feats)}"
        )
    if getattr(encoder, "normal_pe", False):
        raise NotImplementedError("normal_pe ShapeVAE encoders are not supported")
    batch_index = torch.arange(pc.shape[0], device=pc.device).unsqueeze(-1)
    query = torch.cat(
        (encoder.fourier_embedder(pc[batch_index, query_index]), feats[batch_index, query_index]),
        dim=-1,
    )
    data = torch.cat((encoder.fourier_embedder(pc), feats), dim=-1)
    return encoder.cross_attn(encoder.input_proj(query), encoder.input_proj(data))


READOUT_DIMS = {"mean": 64, "moments": 128, "hidden": 1024}


@torch.no_grad()
def encode_post(vae, latents: torch.Tensor, readout: str = "mean") -> torch.Tensor:
    """Finish the encode: self-attention over each row's latents, then read it out.

    ``self_attn`` mixes information across the ``K`` axis, so every row must
    hold exactly one part's real latents - never padding. The stack
    (``self_attn`` -> ``ln_post`` -> ``pre_kl``) carries no positional tables,
    so any K is valid.

    Three readouts are available, all from the same forward pass:

        mean     the 64-d posterior mean (``moments`` first half). What the flow
                 model has consumed so far.
        moments  the full 128-d ``pre_kl`` output, mean and log-variance. Free:
                 it is the same tensor, and the discarded half turns out to carry
                 most of the fracture-vs-non-fracture signal (a linear probe on
                 held-out parts goes from 0.71 to 0.91 AUROC).
        hidden   the 1024-d ``ln_post`` activation, before the KL bottleneck. The
                 bottleneck was trained so the latent decodes back to geometry,
                 not so it is informative about where fragments mate.

    Args:
        vae: frozen ShapeVAE in eval mode (fp16 expected).
        latents: ``(B, K, width)`` cross-attention latents from ``encode_cross``.
        readout: one of ``mean`` / ``moments`` / ``hidden``.

    Returns:
        ``(B, K, READOUT_DIMS[readout])`` fp32 features.
    """
    if readout not in READOUT_DIMS:
        raise ValueError(f"readout must be one of {sorted(READOUT_DIMS)}, got {readout!r}")
    encoder = vae.encoder
    if encoder.self_attn is not None:
        latents = encoder.self_attn(latents)
    if encoder.ln_post is not None:
        latents = encoder.ln_post(latents)
    if readout == "hidden":
        return latents.float()
    moments = vae.pre_kl(latents)
    if readout == "moments":
        return moments.float()
    return moments[..., : moments.shape[-1] // 2].float()


@torch.no_grad()
def encode_injected(
    vae,
    pc: torch.Tensor,
    feats: torch.Tensor,
    query_index: torch.Tensor,
) -> torch.Tensor:
    """Encode ``pc`` with the frozen ShapeVAE, one latent per injected query.

    Single-call form of ``encode_cross`` + ``encode_post`` for callers that
    encode one part per batch row with no query padding.
    """
    return encode_post(vae, encode_cross(vae, pc, feats, query_index))


class HunyuanShapeVAEVarLenFeatures(nn.Module):
    """Zero-parameter online feature extractor for the unified varlen model.

    Consumes the varlen batch produced by ``use_online_hunyuan_tokens``: the
    flat token rows (``pointclouds``), the padded observed-frame surface
    stream (``surface_*``), and ``token_surface_indices`` mapping each
    token to its surface row. Each part is bbox-normalized to Hunyuan's
    convention and encoded by the frozen ShapeVAE with the tokens injected as
    latent queries; latent i lands on token i.

    The encode runs in two batched stages: cross-attention grouped by padded
    context length (query sets padded to the group max - exact, because
    ``encode_cross`` treats query rows independently), then the self-attention
    stack grouped by exact token count (padding must never enter it).

    The VAE lives in ``self._holder`` (a plain list), so it never appears in
    ``state_dict()``, ``parameters()``, or DDP buckets. Use with
    ``frozen_encoder: true``; there is nothing to train either way.
    """

    requires_batch_context = True
    raw_descriptor_dim = None

    def __init__(
        self,
        hunyuan_root: str,
        checkpoint: str,
        append_sharp_flag_to_flow_features: bool = False,
        encode_chunk: int = 64,
        surface_bucket_quantum: int = 1024,
        readout: str = "mean",
        latent_fraction: float = 1.0,
        min_latents_per_part: int = 8,
    ) -> None:
        super().__init__()
        self.hunyuan_root = hunyuan_root
        self.checkpoint = checkpoint
        self.append_sharp_flag_to_flow_features = bool(append_sharp_flag_to_flow_features)
        self.readout = str(readout)
        if self.readout not in READOUT_DIMS:
            raise ValueError(f"readout must be one of {sorted(READOUT_DIMS)}, got {self.readout!r}")
        # keep model.flow_model.local_feat_dim in sync; the model checks it at setup
        self.feature_dim = READOUT_DIMS[self.readout]
        self.pc_feat_dim = self.feature_dim + (1 if self.append_sharp_flag_to_flow_features else 0)
        self.encode_chunk = int(encode_chunk)
        self.surface_bucket_quantum = int(surface_bucket_quantum)
        # Decouples the number of latents from the number of transported tokens: with
        # latent_fraction < 1 only a subset of a part's tokens is encoded, and every
        # token takes the feature of its nearest encoded anchor. The flow model still
        # sees (and transports) every token, so sequence length, batching and output
        # resolution are unchanged -- only how many distinct latents those tokens carry.
        self.latent_fraction = float(latent_fraction)
        self.min_latents_per_part = int(min_latents_per_part)
        if not 0.0 < self.latent_fraction <= 1.0:
            raise ValueError(f"latent_fraction must be in (0, 1], got {self.latent_fraction}")
        if self.min_latents_per_part <= 0:
            raise ValueError(f"min_latents_per_part must be > 0, got {self.min_latents_per_part}")
        if self.encode_chunk <= 0:
            raise ValueError(f"encode_chunk must be > 0, got {self.encode_chunk}")
        if self.surface_bucket_quantum <= 0:
            raise ValueError(f"surface_bucket_quantum must be > 0, got {self.surface_bucket_quantum}")
        self._holder: list = []  # [vae]; hidden from parameters()/modules()

    def _vae(self, device: torch.device):
        if not self._holder:
            ShapeVAE = _import_shapevae(self.hunyuan_root)
            from safetensors.torch import load_file

            # The nominal pc/latent sizes are constructor requirements only;
            # encode_cross/encode_post never consult them.
            model = ShapeVAE(
                **VAE_KWARGS,
                num_latents=512,
                downsample_ratio=8,
                pc_size=4096,
                pc_sharpedge_size=0,
            )
            state = load_file(self.checkpoint, device="cpu")
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing:
                raise RuntimeError(f"ShapeVAE checkpoint missing keys: {missing[:5]}")
            model = model.eval().to(device=device, dtype=torch.float16)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self._holder.append(model)
        return self._holder[0]

    def _select_anchors(self, points, query_idx, token_count: int):
        """Which tokens get their own latent, and where the rest read theirs from.

        Returns ``(anchor_idx, assign)``. With ``latent_fraction == 1`` every token is
        its own anchor and ``assign`` is None (the fast path, bit-identical to before).
        Otherwise a uniform subset of the tokens is encoded and each token is mapped to
        its nearest anchor by Euclidean distance in the part's normalised frame.

        The tokens are already an FPS set over the surface, so a uniform subset of them
        stays spread; taking every n-th would be biased by the loader's per-part shuffle.
        """
        if self.latent_fraction >= 1.0:
            return query_idx, None
        n_anchor = max(self.min_latents_per_part, int(round(token_count * self.latent_fraction)))
        if n_anchor >= token_count:
            return query_idx, None
        generator = torch.Generator(device="cpu").manual_seed(int(token_count))
        pick = torch.randperm(token_count, generator=generator)[:n_anchor].to(query_idx.device)
        anchor_idx = query_idx[pick]
        token_xyz = points[query_idx]
        anchor_xyz = points[anchor_idx]
        assign = torch.cdist(token_xyz, anchor_xyz).argmin(dim=1)
        return anchor_idx, assign

    @staticmethod
    def _raise_out_of_bounds(parts: list[dict]) -> None:
        """Slow path after the vectorized bounds check failed: find and report."""
        for part in parts:
            query_idx = part["query_idx"]
            q_min, q_max = int(query_idx.min()), int(query_idx.max())
            if q_min < 0 or q_max >= part["surface_count"]:
                raise ValueError(
                    f"token_surface_indices out of bounds for part {part['part']} in batch row "
                    f"{part['row']}: range [{q_min}, {q_max}] vs surface {part['surface_count']}"
                )
        raise AssertionError("vectorized bounds check failed but no offending part found")

    @torch.no_grad()
    def forward(self, data_dict: dict) -> dict:
        required = (
            "pointclouds",
            "points_per_part",
            "cu_seqlens",
            "token_surface_indices",
            "surface_points",
            "surface_normals",
            "surface_sharp_flags",
            "surface_points_per_part",
        )
        missing = [key for key in required if data_dict.get(key, None) is None]
        if missing:
            raise KeyError(
                f"HunyuanShapeVAEVarLenFeatures requires batch keys {missing}; enable "
                "data.use_online_hunyuan_tokens with hunyuan_varlen_batching and the "
                "surface_* absolute-density stream."
            )
        pointclouds = data_dict["pointclouds"]
        device = pointclouds.device
        token_surface_indices = data_dict["token_surface_indices"].to(device, dtype=torch.long)
        surface_points = data_dict["surface_points"].to(device)
        surface_normals = data_dict["surface_normals"].to(device)
        surface_flags = data_dict["surface_sharp_flags"].to(device)
        # Per-part bookkeeping as host lists: one transfer per tensor here
        # instead of a blocking CPU<->GPU sync per part below.
        points_per_part = torch.as_tensor(data_dict["points_per_part"]).cpu().tolist()
        cu_seqlens = torch.as_tensor(data_dict["cu_seqlens"]).cpu().tolist()
        surface_counts = torch.as_tensor(data_dict["surface_points_per_part"]).cpu().tolist()

        total_tokens = int(pointclouds.shape[0])
        parts: list[dict] = []
        for row in range(len(points_per_part)):
            token_cursor = int(cu_seqlens[row])
            surface_cursor = 0
            for part in range(len(points_per_part[row])):
                token_count = int(points_per_part[row][part])
                surface_count = int(surface_counts[row][part])
                if token_count == 0:
                    surface_cursor += surface_count
                    continue
                if surface_count <= 0:
                    raise ValueError(
                        f"part {part} in batch row {row} has {token_count} tokens but no surface points"
                    )
                surface = surface_points[row, surface_cursor : surface_cursor + surface_count].float()
                normals = surface_normals[row, surface_cursor : surface_cursor + surface_count].float()
                flags = surface_flags[row, surface_cursor : surface_cursor + surface_count].reshape(-1, 1).float()
                low = surface.min(dim=0).values
                high = surface.max(dim=0).values
                center = (low + high) * 0.5
                scale = 2.0 * HUNYUAN_SCALE / (high - low).max().clamp_min(1e-6)
                query_idx = token_surface_indices[token_cursor : token_cursor + token_count] - surface_cursor
                anchor_idx, assign = self._select_anchors(
                    (surface - center) * scale, query_idx, token_count
                )
                parts.append(
                    {
                        "row": row,
                        "part": part,
                        "row_start": token_cursor,
                        "count": token_count,
                        "surface_start": surface_cursor,
                        "surface_count": surface_count,
                        "surface": torch.cat(((surface - center) * scale, normals, flags), dim=-1),
                        "query_idx": query_idx,
                        "anchor_idx": anchor_idx,
                        "anchor_count": int(anchor_idx.shape[0]),
                        "assign": assign,
                    }
                )
                token_cursor += token_count
                surface_cursor += surface_count

        features = torch.zeros(total_tokens, self.feature_dim, device=device)
        token_flags = torch.zeros(total_tokens, device=device)
        if parts:
            # Vectorized bounds check: one device sync per batch. Must run
            # before any gather indexed by token_surface_indices, so malformed
            # batches raise a ValueError instead of a device-side assert.
            counts = torch.tensor([part["count"] for part in parts])
            positions = torch.cat(
                [torch.arange(part["row_start"], part["row_start"] + part["count"]) for part in parts]
            ).to(device)
            lows = torch.repeat_interleave(
                torch.tensor([part["surface_start"] for part in parts]), counts
            ).to(device)
            highs = torch.repeat_interleave(
                torch.tensor([part["surface_start"] + part["surface_count"] for part in parts]), counts
            ).to(device)
            tokens = token_surface_indices[positions]
            if not bool(((tokens >= lows) & (tokens < highs)).all()):
                self._raise_out_of_bounds(parts)
            row_ids = torch.repeat_interleave(
                torch.tensor([part["row"] for part in parts]), counts
            ).to(device)
            token_flags[positions] = surface_flags[row_ids, tokens].reshape(-1).float()

            vae = self._vae(device)
            quantum = self.surface_bucket_quantum

            # Stage 1 - cross-attention, bucketed by padded context length
            # only. Query sets are padded to the bucket max with a valid dummy
            # index; encode_cross treats query rows independently, so the real
            # queries' latents are exact and the padding is sliced off below.
            # This merges parts with unequal token counts into one encode.
            context_groups: dict[int, list[dict]] = {}
            for part in parts:
                padded = int(math.ceil(part["surface_count"] / quantum) * quantum)
                context_groups.setdefault(padded, []).append(part)

            with torch.autocast(device.type, enabled=False):
                for padded, group in context_groups.items():
                    surfaces = []
                    for part in group:
                        surface = part["surface"]
                        n = int(surface.shape[0])
                        if n < padded:
                            # Cyclic tiling: deterministic, and duplicated surface points
                            # are in-distribution for the VAE (it resamples with
                            # replacement itself). Queries stay exact.
                            reps = (padded + n - 1) // n
                            surface = surface.repeat(reps, 1)[:padded]
                        surfaces.append(surface)
                    stack = torch.stack(surfaces).to(torch.float16)
                    max_count = max(part["anchor_count"] for part in group)
                    query_stack = torch.zeros(len(group), max_count, dtype=torch.long, device=device)
                    for offset, part in enumerate(group):
                        query_stack[offset, : part["anchor_count"]] = part["anchor_idx"]
                    for start in range(0, len(stack), self.encode_chunk):
                        chunk = stack[start : start + self.encode_chunk]
                        latents = encode_cross(
                            vae,
                            chunk[:, :, :3],
                            chunk[:, :, 3:],
                            query_stack[start : start + self.encode_chunk],
                        )
                        for offset, part in enumerate(group[start : start + self.encode_chunk]):
                            part["cross_latents"] = latents[offset, : part["anchor_count"]]

                # Stage 2 - self-attention onward, bucketed by exact token
                # count: self_attn mixes latents within a row, so rows hold
                # exactly one part's latents and no padding may enter.
                token_groups: dict[int, list[dict]] = {}
                for part in parts:
                    token_groups.setdefault(part["anchor_count"], []).append(part)
                for count, group in token_groups.items():
                    stack = torch.stack([part.pop("cross_latents") for part in group])
                    for start in range(0, len(stack), self.encode_chunk):
                        chunk = encode_post(vae, stack[start : start + self.encode_chunk], self.readout)
                        for offset, part in enumerate(group[start : start + self.encode_chunk]):
                            encoded = chunk[offset]
                            if part["assign"] is not None:
                                encoded = encoded[part["assign"]]   # nearest-anchor transfer
                            features[part["row_start"] : part["row_start"] + part["count"]] = encoded

        if self.append_sharp_flag_to_flow_features:
            features = torch.cat((features, token_flags.unsqueeze(-1)), dim=-1)
        return {"features": features}
