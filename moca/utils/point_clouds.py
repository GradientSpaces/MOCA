"""Utility functions for point cloud reshaping."""

import torch


def split_parts(
    pointclouds: torch.Tensor,
    points_per_part: torch.Tensor,
    cu_seqlens_batch: torch.Tensor | None = None,
) -> list[list[torch.Tensor]]:
    """Split fixed or flattened point tensors into per-part point clouds.

    Args:
        pointclouds: Tensor of shape (B, N, 3) or flattened (TP, 3).
        points_per_part: Tensor of shape (B, P).
        cu_seqlens_batch: Required for flattened input, shape (B + 1,).
    """
    B, _ = points_per_part.shape
    counts_per_batch = points_per_part.tolist()
    parts: list[list[torch.Tensor]] = []

    if pointclouds.ndim == 2:
        if cu_seqlens_batch is None:
            raise ValueError("cu_seqlens_batch is required for flattened point tensors.")
        cu = cu_seqlens_batch.to(device=pointclouds.device, dtype=torch.long)
        for b, counts in enumerate(counts_per_batch):
            st = int(cu[b].item())
            ed = int(cu[b + 1].item())
            batch_points = pointclouds[st:ed]
            assert sum(counts) == batch_points.size(0), (
                f"Mismatch detected: sum(counts)={sum(counts)} does not equal "
                f"batch_points.size(0)={batch_points.size(0)} for batch {b}."
            )
            splits = torch.split(batch_points, counts, dim=0)
            parts.append([s for s in splits if s.size(0) > 0])
        return parts

    if pointclouds.ndim == 3 and pointclouds.shape[0] != B:
        pointclouds = pointclouds.view(B, -1, 3)

    for b, counts in enumerate(counts_per_batch):
        assert sum(counts) == pointclouds[b].size(0), (
            f"Mismatch detected: sum(counts)={sum(counts)} does not equal "
            f"pointclouds[b].size(0)={pointclouds[b].size(0)} for batch {b}."
        )
        splits = torch.split(pointclouds[b], counts, dim=0)
        parts.append([s for s in splits if s.size(0) > 0])
    return parts


def repeat_by_cu_seqlens(x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Repeat each row in x according to lengths encoded by cu_seqlens."""
    cu = cu_seqlens.to(device=x.device, dtype=torch.int64)
    if cu.ndim != 1 or cu.numel() != x.shape[0] + 1:
        raise ValueError(
            f"Bad cu_seqlens shape {tuple(cu.shape)} for x shape {tuple(x.shape)}"
        )
    lens = cu[1:] - cu[:-1]
    idx = torch.repeat_interleave(torch.arange(x.shape[0], device=x.device), lens)
    return x.index_select(0, idx)
