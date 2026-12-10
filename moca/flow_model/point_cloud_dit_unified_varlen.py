"""Unified Point Cloud DiT: all parts in one sequence with intra-part + global attention."""

import torch
import torch.nn as nn

from .embedding_varlen import PointCloudEncodingManagerVarLen
from .layer_unified_varlen import DiTUnifiedLayerVarLen


class PointCloudDiTUnifiedVarLen(nn.Module):
    """DiT that processes the tokens of all fragments of a collection in one flat sequence.

    Attention pattern per layer:
        1. Intra-fragment self-attention (each fragment attends within itself)
        2. Global self-attention (all tokens of the collection attend to each other)
        3. FFN

    ``q_mask`` selects the tokens whose velocity is returned (all of them in MOCA).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        softcap: float = 0.0,
        qk_norm: bool = True,
        attn_dtype: str = "float16",
        final_mlp_act: nn.Module = nn.SiLU,
        scale_emb_on: bool = True,
        coord_fourier_scale: float = 1.0,
        local_feat_concat_on: bool = True,
        local_feat_dim: int = 32,
        max_object_embeddings: int = 2,
        structural_layer: int = 3,
        role_emb_on: bool = True,
        anchor_emb_on: bool = False,
        part_extent_emb_on: bool = False,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.embed_dim = int(embed_dim)
        self.max_object_embeddings = int(max_object_embeddings)
        self.structural_layer = int(structural_layer)
        if self.structural_layer <= 0 or self.structural_layer > int(num_layers):
            raise ValueError(
                "structural_layer must be in [1, num_layers], "
                f"got structural_layer={self.structural_layer}, num_layers={int(num_layers)}."
            )

        if attn_dtype in {"float16", "fp16"}:
            self.attn_dtype = torch.float16
        elif attn_dtype in {"bfloat16", "bf16"}:
            self.attn_dtype = torch.bfloat16
        elif attn_dtype in {"float32", "fp32"}:
            self.attn_dtype = torch.float32
        else:
            raise ValueError(f"Unsupported attn_dtype: {attn_dtype}")

        # Optional per-token role embedding. Off in MOCA: every token has the same role,
        # so the embedding would only be a constant bias.
        self.role_emb_on = bool(role_emb_on)
        if self.role_emb_on:
            self.role_emb = nn.Embedding(3, self.embed_dim)

        # Anchor-identity embedding: always additive, decoupled from role/noise -- mirrors
        # vanilla RPF's anchor_part_emb (stays on even when anchor_free=true).
        self.anchor_emb_on = bool(anchor_emb_on)
        if self.anchor_emb_on:
            self.anchor_part_emb = nn.Embedding(2, self.embed_dim)

        # Shared encoding for all points
        self.encoding_manager = PointCloudEncodingManagerVarLen(
            in_dim=self.in_dim,
            embed_dim=self.embed_dim,
            multires=10,
            coord_fourier_scale=coord_fourier_scale,
            scale_emb_on=scale_emb_on,
            local_feat_concat_on=local_feat_concat_on,
            local_feat_dim=local_feat_dim,
            part_extent_emb_on=part_extent_emb_on,
        )

        # Transformer layers with unified attention
        self.transformer_layers = nn.ModuleList(
            [
                DiTUnifiedLayerVarLen(
                    dim=self.embed_dim,
                    num_attention_heads=num_heads,
                    attention_head_dim=self.embed_dim // num_heads,
                    dropout=dropout_rate,
                    softcap=softcap,
                    qk_norm=qk_norm,
                    attn_dtype=self.attn_dtype,
                )
                for _ in range(num_layers)
            ]
        )

        # Output head (applied to all tokens, but loss masked to query only)
        self.final_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            final_mlp_act(),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            final_mlp_act(),
            nn.Linear(self.embed_dim // 2, out_dim, bias=False),
        )

    def forward(
        self,
        x_all: torch.Tensor,
        timesteps_all: torch.Tensor,
        cond_coord_all: torch.Tensor,
        cond_normals_all: torch.Tensor,
        local_features_all: torch.Tensor | None,
        scales_all: torch.Tensor,
        role_ids: torch.Tensor,
        cu_seqlens_parts: torch.Tensor,
        cu_seqlens_batch: torch.Tensor,
        q_mask: torch.Tensor,
        max_seqlen_part: int | None = None,
        max_seqlen_batch: int | None = None,
        return_structure_hidden: bool = False,
        anchor_indices_all: torch.Tensor | None = None,
        part_extents_all: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x_all: (N_total, 3) current-state positions. Only query tokens use the x embedding.
            timesteps_all: (N_total,) per-point timestep (0 for A/F clean, t for Q).
            cond_coord_all: (N_total, 3) conditioning coordinates.
            cond_normals_all: (N_total, 3) conditioning normals.
            local_features_all: (N_total, feat_dim) or None.
            scales_all: (N_total,) per-point scales.
            role_ids: (N_total,) int: 0=assembly, 1=query, 2=future. Ignored if role_emb_on=False.
            cu_seqlens_parts: (num_parts_total+1,) cumulative part lengths.
            cu_seqlens_batch: (B+1,) cumulative sample lengths.
            q_mask: (N_total,) bool, True at query positions.
            max_seqlen_part: Pre-computed max part size.
            max_seqlen_batch: Pre-computed max sample size.
            anchor_indices_all: (N_total,) bool, True at anchor-part points. Required if
                anchor_emb_on=True; defaults to "no anchor" (all False) if not provided.
            part_extents_all: (N_total,) per-point metric part extent in meters
                (sqrt of the part's surface area). Required if part_extent_emb_on=True.

        Returns:
            (Q_total, out_dim) predicted velocity for query points only.
        """
        # Encode all points
        embed = self.encoding_manager(
            x_all, cond_coord_all, cond_normals_all,
            local_features_all, None, scales_all,
            x_embedding_mask=q_mask,
            part_extents=part_extents_all,
        )

        # Add role embeddings
        if self.role_emb_on:
            embed = embed + self.role_emb(role_ids)

        # Add anchor-identity embedding (always additive, orthogonal to role)
        if self.anchor_emb_on:
            if anchor_indices_all is None:
                anchor_indices_all = torch.zeros(
                    embed.shape[0], dtype=torch.bool, device=embed.device
                )
            embed = embed + self.anchor_part_emb(anchor_indices_all.long())

        structure_hidden = None
        for idx, layer in enumerate(self.transformer_layers):
            embed = layer(
                embed,
                timesteps_all,
                cu_seqlens_parts,
                cu_seqlens_batch,
                max_seqlen_part,
                max_seqlen_batch,
            )
            if idx + 1 == self.structural_layer:
                structure_hidden = embed

        # Output: extract query tokens and predict velocity
        query_embed = embed[q_mask]
        with torch.amp.autocast(x_all.device.type, enabled=False):
            flow_pred = self.final_mlp(query_embed.float())
        if return_structure_hidden:
            if structure_hidden is None:
                structure_hidden = embed
            return flow_pred, structure_hidden
        return flow_pred
