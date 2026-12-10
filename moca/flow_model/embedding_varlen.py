"""Point embedding utilities for flattened variable-length batches."""

import torch
import torch.nn as nn

from .embedding import PointCloudEmbedding


class PointCloudEncodingManagerVarLen(nn.Module):
    """Generate embeddings for flattened point clouds (TP, C)."""

    def __init__(
        self,
        in_dim: int,
        embed_dim: int,
        multires: int = 10,
        coord_fourier_scale: float = 1.0,
        scale_emb_on: bool = True,
        local_feat_concat_on: bool = True,
        local_feat_dim: int = 32,
        part_extent_emb_on: bool = False,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.embed_dim = int(embed_dim)
        self.coord_fourier_scale = float(coord_fourier_scale)
        if self.coord_fourier_scale <= 0.0:
            raise ValueError(f"coord_fourier_scale must be positive, got {self.coord_fourier_scale}.")
        self.scale_emb_on = bool(scale_emb_on)
        self.local_feat_concat_on = bool(local_feat_concat_on)
        self.local_feat_dim = int(local_feat_dim)
        self.part_extent_emb_on = bool(part_extent_emb_on)

        self.coord_embedding = PointCloudEmbedding(
            input_dims=3,
            max_freq_log2=multires - 1,
            num_freqs=multires,
        )
        self.noise_embedding = PointCloudEmbedding(
            input_dims=3,
            max_freq_log2=multires - 1,
            num_freqs=multires,
        )
        self.normal_embedding = PointCloudEmbedding(
            input_dims=3,
            max_freq_log2=multires - 1,
            num_freqs=multires,
        )
        self.scale_embedding = PointCloudEmbedding(
            input_dims=1,
            max_freq_log2=multires - 1,
            num_freqs=multires,
        )
        if self.part_extent_emb_on:
            self.extent_embedding = PointCloudEmbedding(
                input_dims=1,
                max_freq_log2=multires - 1,
                num_freqs=multires,
            )

        embed_input_dim = (
            self.coord_embedding.out_dim
            + self.noise_embedding.out_dim
            + self.normal_embedding.out_dim
            + self.in_dim
        )
        if self.scale_emb_on:
            embed_input_dim += self.scale_embedding.out_dim
        if self.part_extent_emb_on:
            embed_input_dim += self.extent_embedding.out_dim
        if self.local_feat_concat_on:
            embed_input_dim += self.local_feat_dim
        self.emb_proj = nn.Linear(embed_input_dim, self.embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        cond_coord: torch.Tensor,
        cond_normals: torch.Tensor,
        local_features: torch.Tensor | None,
        latent_features: torch.Tensor | None,
        scales: torch.Tensor,
        x_embedding_mask: torch.Tensor | None = None,
        part_extents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tp = x.shape[0]
        coord_scale = self.coord_fourier_scale
        x_pos_emb = self.noise_embedding.embed(x * coord_scale)          # (TP, Cx)
        if x_embedding_mask is not None:
            x_pos_emb = x_pos_emb * x_embedding_mask.view(tp, 1).to(dtype=x_pos_emb.dtype)
        c_pos_emb = self.coord_embedding.embed(
            cond_coord.view(tp, 3) * coord_scale
        )  # (TP, Cc)
        normal_emb = self.normal_embedding.embed(cond_normals.view(tp, 3))  # (TP, Cn)
        embed = torch.cat([c_pos_emb, x_pos_emb, normal_emb], dim=-1)

        if self.in_dim > 0:
            if latent_features is None:
                raise ValueError("latent_features is required when in_dim > 0.")
            embed = torch.cat([embed, latent_features.view(tp, -1)], dim=-1)

        if self.scale_emb_on:
            scale_emb = self.scale_embedding.embed(scales.view(tp, 1))   # (TP, Cs)
            embed = torch.cat([embed, scale_emb], dim=-1)

        if self.part_extent_emb_on:
            if part_extents is None:
                raise ValueError("part_extents is required when part_extent_emb_on=True.")
            # Per-part metric extent (sqrt of surface area, meters); log-spaced because
            # extents span ~3 decades. Floor of 1e-4 m guards padded/degenerate parts.
            extent = torch.log(part_extents.view(tp, 1).clamp_min(1e-4))
            embed = torch.cat([embed, self.extent_embedding.embed(extent)], dim=-1)

        if self.local_feat_concat_on:
            if local_features is None:
                raise ValueError("local_features is required when local_feat_concat_on=True.")
            embed = torch.cat([embed, local_features.view(tp, -1)], dim=-1)

        return self.emb_proj(embed)
