"""moca.eval.layout: the predicted objects are spread on a floor without overlap, and a
large object does not push small ones apart."""

import numpy as np

from moca.eval.layout import ground_and_layout, pack_footprints


def _pair_distances(centers):
    diff = centers[:, None, :] - centers[None, :, :]
    return np.linalg.norm(diff, axis=2)


def test_pairs_keep_their_own_spacing():
    diameters = np.array([0.62, 0.29, 0.27, 0.25, 0.21, 0.07])
    centers = pack_footprints(diameters, min_spacing=0.20, spacing_factor=1.5)
    need = np.maximum(0.20, 1.5 * 0.5 * (diameters[:, None] + diameters[None, :]))
    dist = _pair_distances(centers)
    off_diagonal = ~np.eye(len(diameters), dtype=bool)
    assert (dist[off_diagonal] >= need[off_diagonal] - 1e-6).all()


def test_small_objects_stay_close_next_to_a_large_one():
    diameters = np.array([0.80, 0.05, 0.05, 0.05])
    centers = pack_footprints(diameters, min_spacing=0.20, spacing_factor=1.5)
    dist = _pair_distances(centers)
    np.fill_diagonal(dist, np.inf)
    # every small object has a neighbour far closer than the large footprint would allow
    assert (dist[1:].min(axis=1) < 0.80).all()
    radii = 0.5 * diameters
    extent = (centers + radii[:, None]).max(axis=0) - (centers - radii[:, None]).min(axis=0)
    assert extent.max() < 2.0 * 0.80


def test_layout_is_deterministic_and_centred():
    diameters = np.array([0.3, 0.1, 0.2, 0.15, 0.05])
    a = pack_footprints(diameters, min_spacing=0.2, spacing_factor=1.5)
    b = pack_footprints(diameters, min_spacing=0.2, spacing_factor=1.5)
    assert np.array_equal(a, b)
    radii = 0.5 * diameters
    lo, hi = (a - radii[:, None]).min(axis=0), (a + radii[:, None]).max(axis=0)
    assert np.allclose(lo + hi, 0.0, atol=1e-9)
    assert pack_footprints(np.array([0.4]), min_spacing=0.2, spacing_factor=1.5).shape == (1, 2)


def test_objects_stand_on_the_floor_without_overlap():
    rng = np.random.default_rng(0)
    sizes = [(0.3, 0.1, 0.3), (0.1, 0.4, 0.1), (0.05, 0.05, 0.05)]
    parts, labels = [], []
    for obj, size in enumerate(sizes):
        for _ in range(2):      # two fragments per object, all objects on one spot
            parts.append((rng.random((500, 3)) - 0.5) * np.array(size))
            labels.append(obj)
    labels = np.asarray(labels)
    G_R, G_t = ground_and_layout(parts, labels, keep_pose=True)
    assert np.allclose(G_R, np.eye(3))
    boxes = []
    for obj in range(len(sizes)):
        points = np.concatenate([parts[i] @ G_R[obj].T + G_t[obj] for i in np.flatnonzero(labels == obj)])
        assert abs(points[:, 1].min()) < 1e-6
        boxes.append((points[:, [0, 2]].min(axis=0), points[:, [0, 2]].max(axis=0)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            separated = (boxes[i][0] > boxes[j][1]) | (boxes[j][0] > boxes[i][1])
            assert separated.any()
