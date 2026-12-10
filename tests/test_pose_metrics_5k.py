"""Tests for the token-budget-independent vanilla-RPF val metrics (part_accuracy_5k)."""

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from moca.modeling import compute_pose_metrics_5k


def _rot(axis, deg):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    a = np.deg2rad(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return torch.tensor(np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K, dtype=torch.float32)


def _object(n_parts=3, points_per_part=800, seed=0):
    rng = np.random.default_rng(seed)
    surface = [torch.tensor(rng.normal(scale=0.1, size=(points_per_part, 3)), dtype=torch.float32)
               for _ in range(n_parts)]
    rot_gt = torch.stack([_rot(rng.normal(size=3), rng.uniform(0, 180)) for _ in range(n_parts)])
    trans_gt = torch.tensor(rng.normal(scale=0.2, size=(n_parts, 3)), dtype=torch.float32)
    return surface, rot_gt, trans_gt


def test_perfect_pose_scores_full():
    surface, rot_gt, trans_gt = _object()
    pa, cd = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_gt.clone(), trans_gt.clone())
    assert pa.item() == 1.0
    assert cd.item() < 1e-10


def test_misplaced_part_fails_only_that_part():
    surface, rot_gt, trans_gt = _object(n_parts=3)
    trans_pred = trans_gt.clone()
    trans_pred[1] += torch.tensor([0.5, 0.0, 0.0])  # huge in normalized units
    pa, cd = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_gt.clone(), trans_pred)
    assert abs(pa.item() - 2.0 / 3.0) < 1e-6
    assert cd.item() > 1e-3


def test_independent_of_surface_density():
    # The whole point of the metric: score must not depend on how many points an
    # arm produced. It never sees tokens, and even the surface stream density
    # only changes the sample pool -- a clear pass/fail is unaffected.
    surface, rot_gt, trans_gt = _object(points_per_part=2000, seed=1)
    sparse = [p[::4] for p in surface]
    trans_pred = trans_gt.clone()
    trans_pred[0] += torch.tensor([0.0, 0.3, 0.0])
    pa_dense, _ = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_gt.clone(), trans_pred)
    pa_sparse, _ = compute_pose_metrics_5k(sparse, rot_gt, trans_gt, rot_gt.clone(), trans_pred)
    assert pa_dense.item() == pa_sparse.item()
    assert abs(pa_dense.item() - 2.0 / 3.0) < 1e-6


def test_symmetric_part_is_forgiven():
    # Chamfer-based matching keeps the RPF convention's symmetry forgiveness: a
    # ring rotated about its symmetry axis is still a correct placement.
    theta = torch.linspace(0, 2 * np.pi, 2000)
    ring = torch.stack([0.3 * torch.cos(theta), 0.3 * torch.sin(theta), torch.zeros_like(theta)], dim=1)
    rng = np.random.default_rng(2)
    blob = torch.tensor(rng.normal(scale=0.1, size=(800, 3)), dtype=torch.float32)
    surface = [ring, blob]
    rot_gt = torch.stack([torch.eye(3), torch.eye(3)])
    trans_gt = torch.zeros(2, 3)
    trans_gt[1, 0] = 1.0
    rot_pred = torch.stack([_rot([0, 0, 1], 90.0), torch.eye(3)])  # spin the ring
    pa, _ = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_pred, trans_gt.clone())
    assert pa.item() == 1.0


def test_single_part_object():
    surface, rot_gt, trans_gt = _object(n_parts=1)
    pa, cd = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_gt.clone(), trans_gt.clone())
    assert pa.item() == 1.0
    assert cd.item() < 1e-10


def test_deterministic():
    surface, rot_gt, trans_gt = _object(seed=3)
    out1 = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_gt.clone(), trans_gt.clone())
    out2 = compute_pose_metrics_5k(surface, rot_gt, trans_gt, rot_gt.clone(), trans_gt.clone())
    assert out1[0].item() == out2[0].item() and out1[1].item() == out2[1].item()
