"""Tests of classify_vortices against the rules of Reeves et al. (arXiv:1209.5824),
of the cluster statistics and of ck."""

import math

import numpy as np
import pytest

from PhaseUtils.velocity import ck
from PhaseUtils.vortices import (
    classify_vortices,
    cluster_barycenters,
    cluster_histogram,
    cluster_radii,
)

N_VORTICES = 80
N_SEEDS = 50


def as_sets(groups) -> set:
    return {frozenset(int(i) for i in g) for g in groups}


def nearest(xs, ys, i, among, want_opposite, q):
    """Distance and index of the nearest vortex of `among` (opposite sign or not)."""
    best = (math.inf, -1)
    for j in among:
        if j != i and (q[j] != q[i]) == want_opposite:
            best = min(best, (math.hypot(xs[i] - xs[j], ys[i] - ys[j]), j))
    return best


def brute_dipoles(xs, ys, q):
    alive = list(range(len(q)))
    found = []
    while True:
        pairs = []
        for i in alive:
            d, j = min(
                (math.hypot(xs[i] - xs[k], ys[i] - ys[k]), k) for k in alive if k != i
            ) if len(alive) > 1 else (math.inf, -1)
            if j > i and q[i] != q[j]:
                d2, j2 = min(
                    (math.hypot(xs[j] - xs[k], ys[j] - ys[k]), k)
                    for k in alive
                    if k != j
                )
                if j2 == i:
                    pairs.append((i, j))
        if not pairs:
            return found, alive
        found.extend(pairs)
        gone = {i for p in pairs for i in p}
        alive = [i for i in alive if i not in gone]


def classify(vortices):
    """Return classify_vortices' dipoles and clusters of (x, y, charge) rows."""
    return classify_vortices(vortices[:, :2], vortices[:, 2])


def root(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def brute_clusters(xs, ys, q, alive):
    d_opp = {i: nearest(xs, ys, i, alive, True, q)[0] for i in alive}
    parent = {i: i for i in alive}
    for i in alive:
        for j in alive:
            if i < j and q[i] == q[j]:
                d = math.hypot(xs[i] - xs[j], ys[i] - ys[j])
                if d < min(d_opp[i], d_opp[j]):
                    parent[root(parent, i)] = root(parent, j)
    groups = {}
    for i in alive:
        groups.setdefault(root(parent, i), []).append(i)
    return list(groups.values())


def test_two_round_dipoles():
    vortices = np.array(
        [
            [0, 0, 1],
            [1, 0, -1],
            [-3, 0, 1],
            [4, 0, -1],
            [100, 0, 1],
            [101, 0, 1],
            [0, 100, -1],
            [1, 100, -1],
        ],
        dtype=np.float64,
    )
    dipoles, clusters = classify(vortices)
    assert as_sets(dipoles) == {frozenset({0, 1}), frozenset({2, 3})}
    assert as_sets(clusters) == {frozenset({4, 5}), frozenset({6, 7})}


def test_matches_brute_force():
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(seed)
        vortices = np.empty((N_VORTICES, 3), dtype=np.float64)
        vortices[:, :2] = rng.random((N_VORTICES, 2))
        vortices[:, 2] = rng.choice([-1.0, 1.0], N_VORTICES)
        xs, ys, q = vortices[:, 0], vortices[:, 1], vortices[:, 2]
        found, alive = brute_dipoles(xs, ys, q)
        expected = brute_clusters(xs, ys, q, alive)
        dipoles, clusters = classify(vortices)
        assert as_sets(dipoles) == as_sets(found), seed
        assert as_sets(clusters) == as_sets(expected), seed


def test_small_and_single_sign():
    rng = np.random.default_rng(0)
    for n in (0, 1, 2, 3):
        vortices = np.empty((n, 3), dtype=np.float64)
        vortices[:, :2] = rng.random((n, 2))
        vortices[:, 2] = [1.0, -1.0, 1.0][:n]
        dipoles, clusters = classify(vortices)
        members = [int(i) for g in [*dipoles, *clusters] for i in g]
        assert sorted(members) == list(range(n))
    vortices = np.ones((10, 3), dtype=np.float64)
    vortices[:, :2] = rng.random((10, 2))
    dipoles, clusters = classify(vortices)
    assert len(dipoles) == 0
    assert as_sets(clusters) == {frozenset(range(10))}


def test_ck_same_sign():
    rng = np.random.default_rng(0)
    vortices = np.ones((200, 3), dtype=np.float32)
    vortices[:, :2] = rng.random((200, 2))
    assert ck(vortices, 4) == pytest.approx(1.0, abs=1e-6)


def test_ck_checkerboard():
    ix, iy = np.meshgrid(np.arange(20), np.arange(20))
    vortices = np.stack(
        [ix.ravel(), iy.ravel(), (-1.0) ** (ix + iy).ravel()], axis=1
    ).astype(np.float32)
    assert ck(vortices, 2) == pytest.approx(0.0, abs=1e-6)


def test_ck_random_signs():
    rng = np.random.default_rng(0)
    vortices = np.empty((4000, 3), dtype=np.float32)
    vortices[:, :2] = rng.random((4000, 2))
    vortices[:, 2] = rng.choice([-1.0, 1.0], 4000)
    assert abs(ck(vortices, 4) - 0.5) < 0.05


def test_ties_alternating_square():
    vortices = np.array(
        [[0, 0, 1], [1, 1, 1], [1, 0, -1], [0, 1, -1]], dtype=np.float64
    )
    dipoles, clusters = classify(vortices)
    assert as_sets(dipoles) == {frozenset({0, 2}), frozenset({1, 3})}
    assert len(clusters) == 0


def test_tie_between_rules():
    vortices = np.array(
        [[0, 0, 1], [0, 5, 1], [-5, 0, -1], [-5, 1, -1]], dtype=np.float64
    )
    dipoles, clusters = classify(vortices)
    assert len(dipoles) == 0
    assert as_sets(clusters) == {frozenset({0}), frozenset({1}), frozenset({2, 3})}


def test_ck_refuses_too_many_neighbours():
    vortices = np.ones((3, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        ck(vortices, 3)


def test_equal_size_clusters_through_barycenters():
    vortices = np.array(
        [[0, 0, 1], [1, 0, 1], [100, 100, -1], [101, 100, -1]], dtype=np.float64
    )
    dipoles, clusters = classify(vortices)
    assert len(dipoles) == 0
    assert [c.tolist() for c in sorted(clusters, key=min)] == [[0, 1], [2, 3]]
    order = sorted(clusters, key=min)
    barys = cluster_barycenters(vortices, order)
    assert barys.tolist() == [[0.5, 0.0], [100.5, 100.0]]
    assert cluster_radii(vortices, order, barys).tolist() == [0.5, 0.5]
    hist, edges = cluster_histogram(clusters)
    assert hist.tolist() == [0, 2]
    assert edges.tolist() == [0.5, 1.5, 2.5]


def test_one_cluster_through_barycenters():
    vortices = np.array([[x, 0, 1] for x in range(4)], dtype=np.float64)
    _, clusters = classify(vortices)
    assert [c.tolist() for c in clusters] == [[0, 1, 2, 3]]
    barys = cluster_barycenters(vortices, clusters)
    assert barys.tolist() == [[1.5, 0.0]]
    # mean distance to the barycenter: (1.5 + 0.5 + 0.5 + 1.5) / 4
    assert cluster_radii(vortices, clusters, barys).tolist() == [1.0]
    assert cluster_histogram(clusters)[0].tolist() == [0, 0, 0, 1]


def test_no_vortex():
    vortices = np.empty((0, 3), dtype=np.float64)
    dipoles, clusters = classify(vortices)
    assert dipoles.shape == (0, 2)
    assert clusters == ()
    hist, edges = cluster_histogram(clusters)
    assert hist.size == 0
    assert edges.tolist() == [0.5]
    assert cluster_barycenters(vortices, clusters).shape == (0, 2)
