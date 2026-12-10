"""DiT layer with intra-fragment + global self-attention over one flat token sequence."""

import flash_attn
import torch
import torch.nn as nn
from diffusers.models.attention import FeedForward

from .norm import AdaptiveLayerNorm, MultiHeadRMSNorm

torch._dynamo.config.optimize_ddp = False


class DiTUnifiedLayerVarLen(nn.Module):
    """DiT block: intra-fragment self-attention + global self-attention + FFN."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float = 0,
        softcap: float = 0,
        activation_fn: str = "geglu",
        qkv_proj_bias: bool = False,
        qk_norm: bool = True,
        attn_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        assert dim == attention_head_dim * num_attention_heads

        self.dim = dim
        self.num_heads = num_attention_heads
        self.head_dim = attention_head_dim
        self.softcap = softcap
        self.qk_norm = qk_norm
        self.attn_dtype = attn_dtype

        # Intra-part self-attention (each part attends within itself)
        self.intra_prenorm = AdaptiveLayerNorm(dim)
        self.intra_qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_proj_bias)
        self.intra_out_proj = nn.Linear(dim, dim)
        if qk_norm:
            self.intra_q_norm = MultiHeadRMSNorm(self.head_dim, self.num_heads)
            self.intra_k_norm = MultiHeadRMSNorm(self.head_dim, self.num_heads)

        # Global self-attention (all tokens in the sample attend to each other)
        self.global_prenorm = AdaptiveLayerNorm(dim)
        self.global_qkv_proj = nn.Linear(dim, dim * 3, bias=qkv_proj_bias)
        self.global_out_proj = nn.Linear(dim, dim)
        if qk_norm:
            self.global_q_norm = MultiHeadRMSNorm(self.head_dim, self.num_heads)
            self.global_k_norm = MultiHeadRMSNorm(self.head_dim, self.num_heads)

        # Feed-forward
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn)

    @staticmethod
    def _qk_norm(qkv: torch.Tensor, q_norm: nn.Module, k_norm: nn.Module) -> torch.Tensor:
        q, k, v = qkv.unbind(dim=1)
        q, k = q_norm(q).to(v.dtype), k_norm(k).to(v.dtype)
        return torch.stack([q, k, v], dim=1)

    def _varlen_self_attention(
        self,
        x: torch.Tensor,
        qkv_proj: nn.Module,
        out_proj: nn.Module,
        q_norm: nn.Module | None,
        k_norm: nn.Module | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        qkv = qkv_proj(x).reshape(-1, 3, self.num_heads, self.head_dim)
        if self.qk_norm and q_norm is not None and k_norm is not None:
            qkv = self._qk_norm(qkv, q_norm, k_norm)
        if max_seqlen is None:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        out = flash_attn.flash_attn_varlen_qkvpacked_func(
            qkv=qkv.to(self.attn_dtype),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            softcap=self.softcap,
        ).to(x.dtype)
        return out_proj(out.view(-1, self.dim))

    @torch.compile(dynamic=True)
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        cu_seqlens_parts: torch.Tensor,
        cu_seqlens_batch: torch.Tensor,
        max_seqlen_part: int | None = None,
        max_seqlen_batch: int | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (N_total, dim) hidden states for all tokens.
            timesteps: (N_total,) per-point timesteps.
            cu_seqlens_parts: (num_parts+1,) cumulative part lengths (for intra-part attn).
            cu_seqlens_batch: (B+1,) cumulative sample lengths (for global attn).
            max_seqlen_part: Pre-computed max part size.
            max_seqlen_batch: Pre-computed max sample size.

        Returns:
            (N_total, dim) updated hidden states.
        """
        # 1. Intra-part self-attention
        h = self.intra_prenorm(x, timesteps, cu_seqlens_parts)
        x = x + self._varlen_self_attention(
            h, self.intra_qkv_proj, self.intra_out_proj,
            self.intra_q_norm if self.qk_norm else None,
            self.intra_k_norm if self.qk_norm else None,
            cu_seqlens_parts, max_seqlen_part,
        )

        # 2. Global self-attention
        h = self.global_prenorm(x, timesteps, cu_seqlens_batch)
        x = x + self._varlen_self_attention(
            h, self.global_qkv_proj, self.global_out_proj,
            self.global_q_norm if self.qk_norm else None,
            self.global_k_norm if self.qk_norm else None,
            cu_seqlens_batch, max_seqlen_batch,
        )

        # 3. FFN
        x = x + self.ff(self.ff_norm(x))
        return x
