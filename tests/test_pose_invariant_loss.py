"""Yaw-forgiving flow loss: an upright object on the floor is correct at any yaw."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moca.modeling import (
    MOCA,
    yaw_align_targets,
)


def _yaw_matrix(angle: float) -> torch.Tensor:
    c, s = float(np.cos(angle)), float(np.sin(angle))
    # same convention as yaw_align_targets: x' = x cos + z sin, z' = -x sin + z cos
    return torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _scene(seed: int = 0, sizes=(40, 25, 60)):
    g = torch.Generator().manual_seed(seed)
    x0 = torch.cat([torch.randn(n, 3, generator=g) * 0.3 + torch.randn(1, 3, generator=g) for n in sizes])
    # ids need not be contiguous: the collate emits sample * (max_parts + 1) + object + 1
    object_ids = torch.cat([torch.full((n,), 7 + 101 * i, dtype=torch.long) for i, n in enumerate(sizes)])
    return x0, object_ids


def _rotate_objects_about_own_axis(x0, object_ids, yaws):
    out = x0.clone()
    for obj, yaw in zip(torch.unique(object_ids).tolist(), yaws):
        rows = object_ids == obj
        pivot = x0[rows].mean(dim=0) * torch.tensor([1.0, 0.0, 1.0])
        out[rows] = (x0[rows] - pivot) @ _yaw_matrix(yaw).T + pivot
    return out


def test_perfect_prediction_at_any_yaw_per_object_is_free():
    x0, object_ids = _scene()
    yaws = [0.7, -2.4, 3.0]
    pred = _rotate_objects_about_own_axis(x0, object_ids, yaws)
    aligned, fitted = yaw_align_targets(pred, x0, object_ids)
    torch.testing.assert_close(aligned, pred, atol=1e-5, rtol=0)
    torch.testing.assert_close(fitted, torch.tensor(yaws), atol=1e-5, rtol=0)


def test_tilt_and_height_stay_penalised():
    x0, object_ids = _scene(sizes=(50,))
    tilt = torch.tensor([[1.0, 0.0, 0.0], [0.0, np.cos(0.4), -np.sin(0.4)], [0.0, np.sin(0.4), np.cos(0.4)]]).float()
    pivot = x0.mean(dim=0)
    tilted = (x0 - pivot) @ tilt.T + pivot
    aligned, _ = yaw_align_targets(tilted, x0, object_ids)
    assert float((aligned - tilted).pow(2).mean()) > 1e-3

    lifted = x0 + torch.tensor([0.0, 0.1, 0.0])
    aligned, yaw = yaw_align_targets(lifted, x0, object_ids)
    torch.testing.assert_close(aligned, x0, atol=1e-6, rtol=0)      # y is never touched
    assert float(yaw.abs().max()) < 1e-5


def test_aligned_residual_never_exceeds_plain_residual():
    for seed in range(5):
        x0, object_ids = _scene(seed)
        pred = x0 + torch.randn_like(x0) * 0.5
        aligned, _ = yaw_align_targets(pred, x0, object_ids)
        for obj in torch.unique(object_ids).tolist():
            rows = object_ids == obj
            assert float((pred[rows] - aligned[rows]).pow(2).sum()) <= float((pred[rows] - x0[rows]).pow(2).sum()) + 1e-6


def test_position_is_only_forgiven_with_the_switch():
    x0, object_ids = _scene()
    pred = _rotate_objects_about_own_axis(x0, object_ids, [0.3, 1.1, -0.9])
    for i, obj in enumerate(torch.unique(object_ids).tolist()):
        pred[object_ids == obj] += torch.tensor([0.2 * (i + 1), 0.0, -0.15])
    aligned, _ = yaw_align_targets(pred, x0, object_ids)
    assert float((aligned - pred).pow(2).mean()) > 1e-3
    aligned, _ = yaw_align_targets(pred, x0, object_ids, forgive_position=True)
    torch.testing.assert_close(aligned, pred, atol=1e-5, rtol=0)


def _loss_inputs(x0, object_ids, x0_hat, t_value):
    g = torch.Generator().manual_seed(1)
    x1 = torch.randn(x0.shape, generator=g) * 0.5
    t = torch.full((x0.shape[0],), float(t_value))
    x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
    v_pred = ((x_t - x0_hat) / t[:, None]).requires_grad_(True)     # implies x0_hat exactly
    return {"v_pred": v_pred, "v_t": x1 - x0, "x_t": x_t, "x_0": x0, "t_all": t, "object_ids": object_ids}


def _fake_model(position: bool = False):
    return SimpleNamespace(
        unified_training={"pose_invariance": "yaw", "pose_invariance_position": position},
        POSE_ALIGN_MIN_T=MOCA.POSE_ALIGN_MIN_T,
        alternative_pose_targets=MOCA.alternative_pose_targets,
    )


def test_velocity_target_swap_makes_any_yaw_free_and_carries_no_gradient():
    x0, object_ids = _scene()
    x0_hat = _rotate_objects_about_own_axis(x0, object_ids, [1.3, -0.4, 2.2])
    out = _loss_inputs(x0, object_ids, x0_hat, t_value=0.6)
    plain = F.mse_loss(out["v_pred"], out["v_t"])
    aligned_out, yaw, _ = MOCA._yaw_forgiving_targets(_fake_model(), out)
    aligned = F.mse_loss(aligned_out["v_pred"], aligned_out["v_t"])
    assert float(plain) > 1e-2
    assert float(aligned) < 1e-8
    assert not aligned_out["v_t"].requires_grad
    assert out["v_t"] is not aligned_out["v_t"]                      # caller's dict is not mutated
    torch.testing.assert_close(yaw.abs(), torch.tensor([1.3, 0.4, 2.2]), atol=1e-4, rtol=0)


def test_velocity_target_swap_is_never_worse_and_skips_tiny_t():
    x0, object_ids = _scene(3)
    noisy_hat = x0 + torch.randn_like(x0) * 0.3
    out = _loss_inputs(x0, object_ids, noisy_hat, t_value=0.35)
    aligned_out, _, _ = MOCA._yaw_forgiving_targets(_fake_model(), out)
    assert float(F.mse_loss(aligned_out["v_pred"], aligned_out["v_t"])) <= float(F.mse_loss(out["v_pred"], out["v_t"])) + 1e-6

    x0_hat = _rotate_objects_about_own_axis(x0, object_ids, [0.5, 0.5, 0.5])
    tiny = _loss_inputs(x0, object_ids, x0_hat, t_value=1e-4)
    aligned_tiny, _, _ = MOCA._yaw_forgiving_targets(_fake_model(), tiny)
    torch.testing.assert_close(aligned_tiny["v_t"], tiny["v_t"])


def test_missing_object_ids_raise():
    import pytest

    x0, object_ids = _scene()
    out = _loss_inputs(x0, object_ids, x0, t_value=0.5)
    out.pop("object_ids")
    with pytest.raises(RuntimeError, match="all_parts"):
        MOCA._yaw_forgiving_targets(_fake_model(), out)


def test_pose_invariance_value_is_validated():
    import pytest

    cfg = MOCA._build_unified_training_config({"training_mode": "all_parts"})
    assert cfg["pose_invariance"] == "none" and cfg["pose_invariance_position"] is False
    with pytest.raises(ValueError, match="pose_invariance"):
        MOCA._build_unified_training_config({"pose_invariance": "roll"})
