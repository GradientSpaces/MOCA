"""Normalization layers for DiT point cloud model.

This module provides various normalization techniques including RMS normalization
and adaptive layer normalization with timestep conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from ..utils.point_clouds import repeat_by_cu_seqlens


class MultiHeadRMSNorm(nn.Module):
    """Multi-head RMS normalization layer. 

    Ref: 
        https://github.com/lucidrains/mmdit/blob/main/mmdit/mmdit_pytorch.py

    Args:
        dim: Feature dimension.
        heads: Number of attention heads.
    """

    def __init__(self, dim: int, heads: int = 1):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-head RMS normalization."""
        orig = x.dtype
        x = F.normalize(x.float(), dim=-1, eps=1e-6)
        return (x * self.gamma * self.scale).to(orig)


class AdaptiveLayerNorm(nn.Module):
    """Adaptive layer normalization with timestep conditioning."""

    def __init__(
        self, dim: int, act_fn: nn.Module = nn.SiLU, num_channels: int = 256
    ):
        """Initialize the adaptive layer normalization.
        
        Args:
            dim (int): Dimension of embeddings.
            act_fn (nn.Module): Activation function. Default: nn.SiLU.
            num_channels (int): Number of channels for timestep projection. Default: 256.
        """
        super().__init__()
        self.timestep_proj = Timesteps(
            num_channels=num_channels, flip_sin_to_cos=True, downscale_freq_shift=0
        )
        self.timestep_embedder = TimestepEmbedding(
            in_channels=num_channels, time_embed_dim=dim
        )
        self.activation = act_fn()
        self.linear = nn.Linear(dim, dim * 2)                       # for scale and shift
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        cu_seqlens_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply adaptive layer normalization.
        
        Args:
            x (B, N, dim) or (TP, dim): Input tensor.
            timestep (B,): Timestep tensor.
            cu_seqlens_batch: Optional cumulative lengths for flattened varlen inputs.

        Returns:
            Normalized tensor with the same shape as x.
        """
        if cu_seqlens_batch is None:
            if timestep.ndim == 1:
                emb = self.timestep_embedder(self.timestep_proj(timestep))
                emb = self.linear(self.activation(emb))
                scale, shift = emb.chunk(2, dim=-1)
                scale = scale.unsqueeze(1)                            # (B, 1, dim)
                shift = shift.unsqueeze(1)                            # (B, 1, dim)
            elif timestep.ndim == 2:
                if x.ndim != 3:
                    raise ValueError(
                        f"Dense per-point timestep requires x with shape (B, N, dim), got {tuple(x.shape)}."
                    )
                bsz, num_points = x.shape[:2]
                if tuple(timestep.shape) != (bsz, num_points):
                    raise ValueError(
                        "Dense per-point timestep must match x shape prefix (B, N): "
                        f"timestep={tuple(timestep.shape)}, x[:2]={tuple(x.shape[:2])}."
                    )
                flat_t = timestep.reshape(-1)
                emb = self.timestep_embedder(self.timestep_proj(flat_t))
                emb = self.linear(self.activation(emb))
                scale, shift = emb.chunk(2, dim=-1)
                scale = scale.view(bsz, num_points, -1)               # (B, N, dim)
                shift = shift.view(bsz, num_points, -1)               # (B, N, dim)
            else:
                raise ValueError(
                    "Dense AdaptiveLayerNorm expected timestep shaped (B,) or (B, N), "
                    f"got {tuple(timestep.shape)}."
                )
        else:
            if timestep.ndim != 1:
                raise ValueError(
                    "Varlen AdaptiveLayerNorm expects 1D timestep tensor shaped (B,) or (TP,), "
                    f"got {tuple(timestep.shape)}."
                )
            emb = self.timestep_embedder(self.timestep_proj(timestep))
            emb = self.linear(self.activation(emb))
            scale, shift = emb.chunk(2, dim=-1)
            batch_size = int(cu_seqlens_batch.shape[0] - 1)
            tp = int(x.shape[0])
            num_t = int(timestep.shape[0])
            if num_t == batch_size:
                scale = repeat_by_cu_seqlens(scale, cu_seqlens_batch)     # (TP, dim)
                shift = repeat_by_cu_seqlens(shift, cu_seqlens_batch)     # (TP, dim)
            elif num_t == tp:
                # SRM-style schedules may provide per-point timesteps directly.
                pass
            else:
                raise ValueError(
                    "AdaptiveLayerNorm expected timesteps shaped (B,) or (TP,) for varlen inputs, "
                    f"got ({num_t},) with B={batch_size}, TP={tp}."
                )
        return self.norm(x) * (1 + scale) + shift
