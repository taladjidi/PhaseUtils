"""Tests that classify_vortices sorts vortices by the rules, on every backend.

From NLSE 2c34fb64 tests/test_classify_vortices.py. Small sets go against the
dense reference: every pair's distance at once, rule 1 until no dipole is
left, then rule 2; large ones against the k-d tree version the kernels
replaced (classify_reference.py). Both compare dx * dx + dy * dy in float64,
as the CPU and CUDA do: there, sets without ties give the reference's very
indices. MLX compares float32 distances, so near ties may go otherwise:
there, and on sets full of ties on any backend, the result must follow the
rules within float32 round-off (assert_valid), and on sets without ties have
the reference's clusters and as many dipoles. Each test runs on numpy, and
on MLX (positions rounded to float32 first, the references given the same
values) and cupy where installed. The CPU and CUDA give the reference's
very indices on tie sets too (the least indices pair first), and skewed
frames cost the CPU's k-d trees about what uniform ones do.
"""

import os
from pathlib import Path

import classify_reference
import numpy as np
import pytest
from classify_reference import groups
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from PhaseUtils.kernels import Backend, classify
from PhaseUtils.vortices import VortexClusters, classify_vortices, detect_vortices

# Random sets: how many vortices, and how many sets of each size.
SIZES = (0, 1, 2, 3, 7, 40, 300)
SEEDS = range(20)
# Larger sets, against the k-d tree reference: a frame's worth (22k, the
# live target) and a thousand.
LARGE = (1000, 22000)
# A 3840 x 2160 camera frame, pixels.
FRAME = (3840.0, 2160.0)
# Lattice sets put vortices on integer points of a small square, so equal
# distances, the ties the rules settle, are everywhere.
LATTICE = 6
# Half-integer points of a 150-pixel square: ties at 22k vortices.
WIDE_LATTICE = 300
# A real field (Superfluidity simulation, (100, 1028, 1232) complex64), its
# last frame's 9900 vortices; field_defect.npy in the directory this
# environment variable names, and the test skips where it is unset or absent.
REAL_FIELD_DIRECTORY = "PHASEUTILS_SCAN_08301817"
REAL_FRAME = 99
# Skewed sets: a few vortices of one sign among many of the other, or a
# dense core (normal, sigma CORE pixels) with OUTLIERS at frame corners.
MINORITY = 2
CORE = 30.0
OUTLIERS = ((0.0, 0.0), FRAME, (FRAME[0], 0.0))
# Vortices of the skewed frames the work guard runs: a frame's worth.
SKEWED_SIZE = 22000
# Work (k-d tree nodes opened and distances computed) a skewed frame may take
# against a uniform one as large: measured 1.41 at 22k-100k, the minority
# case; rule 2's walk to the nearest opposite vortex made it ~n/200.
SKEW_WORK = 2.0
# Work an absolute bound allows per n log2 n: measured at SKEWED_SIZE, the
# uniform frame 4.82, the core 4.91 and the minority frame 7.77 (the largest),
# twice that rounded up. A prune or a node-join check dropped goes far past it.
WORK_PER_VORTEX_LOG = 16
# Skewed fuzz: FUZZ_CASES seeds (the most that keeps the test near 2 s), each a set of FUZZ_SIZES vortices (uniform integers) in
# 1 to 5 clumps of positions (a square of 10, spread 0.1, 0.5 or 1), one
# third rounded to quarters (ties), 1 to n/8 charges of the minority sign.
FUZZ_CASES = 1000
FUZZ_SIZES = (20, 300)
CLUMPS = 5
CLUMP_SQUARE = 10.0
CLUMP_SPREAD = (0.1, 0.5, 1.0)
MINORITY_FRACTION = 8
TIED_EVERY = 3
TIE_GRID = 4
# Tie chains: an alternating line and a checkerboard, each vortex as near
# two opposite ones; every pairing pass pairs one dipole of a line.
CHAIN = 4000
CHECKERBOARD = 150
# Device-path frames: a uniform random one (vortex count, box side in pixels,
# seed) and a nested line (point count, ratio between successive gaps).
UNIFORM_COUNT = 5000
UNIFORM_BOX = 1000.0
UNIFORM_SEED = 0
GEOMETRIC_POINTS = 40
GEOMETRIC_RATIO = 1.5
BACKENDS = ("numpy", "mlx", "cupy")
DEVICE_BACKENDS = {"mlx": Backend.METAL, "cupy": Backend.CUDA}
# The backends whose distances are the references' float64 ones.
EXACT = ("numpy", "cupy")
# How far float32 distances may stray from float64 ones, relative: dx, dy,
# the squares and the sum round by half a float32 epsilon each (2.4e-7), with
# room.
TOLERANCE = 1e-6


@pytest.fixture(params=BACKENDS)
def backend(request):
    """The array library under test, skipped where it is not installed."""
    match request.param:
        case "numpy":
            return request.param
        case "mlx":
            pytest.importorskip("mlx.core")
            return request.param
        case _:
            pytest.importorskip("cupy")
            return request.param


def held(positions, backend: str) -> np.ndarray:
    """Return positions as float64 values the backend holds exactly."""
    dtype = np.float32 if backend == "mlx" else np.float64
    return np.asarray(positions, dtype=dtype).astype(np.float64).reshape(-1, 2)


def on(a, backend: str):
    """Return a numpy array on the backend (positions as float32 on MLX)."""
    match backend:
        case "numpy":
            return np.asarray(a)
        case "mlx":
            import mlx.core as mx

            a = np.asarray(a)
            return mx.array(a.astype(np.float32) if a.dtype.kind == "f" else a)
        case _:
            import cupy as cp

            return cp.asarray(a)


def classify_on(positions, charges, backend: str) -> VortexClusters:
    """Return classify_vortices on the backend, its arrays brought back to numpy."""
    got = classify_vortices(on(positions, backend), on(charges, backend))
    kind = type(on(np.zeros(1, dtype=np.int64), backend))
    assert all(type(a) is kind for a in got)
    host = np.asarray if backend != "cupy" else __import__("cupy").asnumpy
    return VortexClusters(*(host(a) for a in got))


def clusters_of(found: VortexClusters) -> set:
    """Return the clusters as a set of sorted index tuples."""
    return {tuple(c.tolist()) for c in groups(found.members, found.offsets)}


def dense_reference(positions, charges):
    """Return the dipoles and the clusters (as sorted tuples) by dense squared distances."""
    n = len(charges)
    dx = positions[:, None, 0] - positions[None, :, 0]
    dy = positions[:, None, 1] - positions[None, :, 1]
    dist = dx * dx + dy * dy
    np.fill_diagonal(dist, np.inf)
    alive, found = np.arange(n), []
    while len(alive) > 1:
        d, q = dist[np.ix_(alive, alive)], charges[alive]
        nearest = d.min(axis=1)
        tied = (
            (d == nearest[:, None])
            & (d == nearest[None, :])
            & (q[:, None] * q[None, :] < 0)
        )
        used = np.zeros(len(alive), dtype=bool)
        pairs = []
        for i, j in np.argwhere(np.triu(tied, k=1)):
            if not (used[i] or used[j]):
                used[i] = used[j] = True
                pairs.append((i, j))
        if not pairs:
            break
        pairs = np.array(pairs)
        found.extend(alive[pairs].tolist())
        alive = np.delete(alive, pairs.ravel())
    d, q = dist[np.ix_(alive, alive)], charges[alive]
    same = q[:, None] * q[None, :] > 0
    other = q[:, None] * q[None, :] < 0
    opposite = np.where(other, d, np.inf).min(axis=1, initial=np.inf)
    linked = same & (d < np.minimum(opposite[:, None], opposite[None, :]))
    i, j = np.nonzero(np.triu(linked, k=1))
    graph = coo_array((np.ones(len(i)), (i, j)), shape=(len(alive),) * 2)
    count, label = (
        connected_components(graph, directed=False) if len(alive) else (0, [])
    )
    clusters = {tuple(alive[np.asarray(label) == c].tolist()) for c in range(count)}
    return np.array(found, dtype=np.int64).reshape(-1, 2), clusters


def tree_reference(positions, charges):
    """Return the k-d tree reference's dipoles and clusters, as dense_reference."""
    want = classify_reference.classify_vortices(positions, charges)
    return want.dipoles, clusters_of(want)


def assert_complete(got: VortexClusters, n: int) -> None:
    """Every vortex is in one dipole or one cluster, each sorted; clusters by first."""
    assert got.dipoles.shape[1:] == (2,)
    assert np.all(got.dipoles[:, 0] < got.dipoles[:, 1])
    assert got.offsets[0] == 0 and got.offsets[-1] == len(got.members)
    assert np.all(np.diff(got.offsets) > 0)
    clusters = groups(got.members, got.offsets)
    assert all(np.all(np.diff(c) > 0) for c in clusters)
    assert [c[0] for c in clusters] == sorted(c[0] for c in clusters)
    every = np.concatenate([got.dipoles.ravel(), got.members]).astype(np.int64)
    np.testing.assert_array_equal(np.sort(every), np.arange(n))


def squared(d: np.ndarray) -> np.ndarray:
    """Return dx * dx + dy * dy of (..., 2) differences."""
    return d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1]


def neighbours(tree: KDTree, points: np.ndarray, radius2: np.ndarray):
    """Return pairs (a, b): b of the tree within sqrt(radius2[a]) of points[a]."""
    found = tree.query_ball_point(points, np.sqrt(radius2), return_sorted=False)
    sizes = np.array([len(f) for f in found], dtype=np.int64)
    flat = np.concatenate([np.asarray(f, dtype=np.int64) for f in found] + [[]])
    return np.repeat(np.arange(len(points)), sizes), flat.astype(np.int64)


def assert_valid_dipoles(p: np.ndarray, q: np.ndarray, dipoles: np.ndarray) -> None:
    """Each dipole is of opposite signs, and nothing it left was clearly nearer.

    Dipoles come by round: one in place k pairs i and j, so every vortex
    clearly nearer either (by over TOLERANCE) must be in a dipole before k.
    """
    i, j = dipoles[:, 0], dipoles[:, 1]
    assert np.all(q[i] * q[j] < 0)
    place = np.full(len(q), len(dipoles))
    place[i] = place[j] = np.arange(len(dipoles))
    d = squared(p[i] - p[j])
    tree = KDTree(p)
    for ends in (i, j):
        at, k = neighbours(tree, p[ends], d)
        closer = (squared(p[k] - p[ends[at]]) < d[at] * (1 - TOLERANCE)) & (
            k != ends[at]
        )
        assert np.all(place[k[closer]] < at[closer])


def assert_no_dipole_left(p: np.ndarray, q: np.ndarray) -> None:
    """No two vortices left are of opposite signs and clearly each other's nearest."""
    m = len(q)
    if m < 2:
        return
    dist, index = KDTree(p).query(p, k=min(3, m))
    # Each one's two nearest others, itself set aside wherever it came.
    order = np.argsort(index == np.arange(m)[:, None], axis=1, kind="stable")
    dist, index = (np.take_along_axis(a, order, axis=1) for a in (dist, index))
    nearest, d = index[:, 0], dist[:, 0] ** 2
    second = dist[:, 1] ** 2 if m > 2 else np.full(m, np.inf)
    clear = second > d * (1 + TOLERANCE)
    mutual = clear & clear[nearest] & (nearest[nearest] == np.arange(m))
    assert not np.any(mutual & (q * q[nearest] < 0))


def components(m: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return each of m nodes' connected component under the links (a, b)."""
    graph = coo_array((np.ones(len(a)), (a, b)), shape=(m, m))
    return connected_components(graph, directed=False)[1]


def assert_valid_clusters(p: np.ndarray, q: np.ndarray, offsets: np.ndarray) -> None:
    """Clusters (of p and q in members' order) hold one sign, 0 alone; every
    clear link joins one cluster, and each cluster is linked within TOLERANCE.
    """
    cluster = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    assert np.all(q == q[offsets[:-1]][cluster])
    assert np.all(np.diff(offsets)[q[offsets[:-1]] == 0] == 1)
    opposite = np.full(len(q), np.inf)
    for sign in (1, -1):
        own, other = q == sign, q == -sign
        if other.any():
            opposite[own] = KDTree(p[other]).query(p[own])[0] ** 2
    a, b = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    for sign in (1, -1):
        own = np.flatnonzero(q == sign)
        if own.size:
            at, k = neighbours(KDTree(p[own]), p[own], opposite[own] * (1 + TOLERANCE))
            a, b = np.concatenate((a, own[at])), np.concatenate((b, own[k]))
    d, reach = squared(p[a] - p[b]), np.minimum(opposite[a], opposite[b])
    clear = (a != b) & (d < reach * (1 - TOLERANCE))
    assert np.all(cluster[a[clear]] == cluster[b[clear]])
    loose = components(
        len(q), a[d < reach * (1 + TOLERANCE)], b[d < reach * (1 + TOLERANCE)]
    )
    assert np.all(loose == loose[offsets[:-1]][cluster])


def assert_valid(p: np.ndarray, charges: np.ndarray, got: VortexClusters) -> None:
    """got follows the two rules, with distances within TOLERANCE."""
    q = np.sign(charges).astype(np.int64)
    assert_valid_dipoles(p, q, got.dipoles)
    assert_no_dipole_left(p[got.members], q[got.members])
    assert_valid_clusters(p[got.members], q[got.members], got.offsets)


def assert_classified(positions, charges, backend: str, reference, ties: bool):
    """classify_vortices is the reference's on the CPU and CUDA, follows the rules on MLX.

    Args:
        positions: ``(n, 2)`` positions.
        charges: ``(n,)`` charges.
        backend (str): The array library.
        reference: dense_reference or tree_reference.
        ties (bool): Whether the set is full of ties: then MLX's float32
            distances need only follow the rules.
    """
    p, q = held(positions, backend), np.asarray(charges)
    got = classify_on(p, q, backend)
    assert_complete(got, len(q))
    dipoles, clusters = reference(p, q)
    if backend in EXACT:
        np.testing.assert_array_equal(got.dipoles, dipoles)
        assert clusters_of(got) == clusters
    else:
        assert_valid(p, q, got)
        if not ties:
            assert len(got.dipoles) == len(dipoles)
            assert clusters_of(got) == clusters


def skewed(kind: str, size: int, rng: np.random.Generator):
    """Return a skewed set's positions and charges (see MINORITY and CORE)."""
    match kind:
        case "minority":
            charges = np.ones(size, dtype=np.int64)
            charges[rng.choice(size, MINORITY, replace=False)] = -1
            return rng.random((size, 2)) * FRAME, charges
        case "core":
            core = (
                rng.normal(size=(size - len(OUTLIERS), 2)) * CORE + np.array(FRAME) / 2
            )
            return np.concatenate([core, OUTLIERS]), rng.choice([-1, 1], size)
        case _:
            raise ValueError(kind)


def tie_chain(kind: str):
    """Return a tie chain's positions and charges (see CHAIN and CHECKERBOARD)."""
    match kind:
        case "line":
            x = np.arange(CHAIN)
            return np.stack([x, np.zeros(CHAIN)], axis=1), np.where(x % 2 == 0, 1, -1)
        case "checkerboard":
            y, x = np.mgrid[0:CHECKERBOARD, 0:CHECKERBOARD]
            positions = np.stack([x.ravel(), y.ravel()], axis=1).astype(float)
            return positions, np.where((x + y).ravel() % 2 == 0, 1, -1)
        case _:
            raise ValueError(kind)


@pytest.mark.parametrize("size", SIZES)
def test_random_sets_are_the_reference_s(size, backend):
    """Uniform random positions and charges."""
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        positions, charges = rng.random((size, 2)), rng.choice([-1, 1], size)
        assert_classified(positions, charges, backend, dense_reference, ties=False)


@pytest.mark.parametrize("size", SIZES)
def test_lattice_sets_follow_the_rules(size, backend):
    """Integer positions, some shared, some charges 0: equal distances throughout."""
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        points = rng.integers(0, LATTICE, (size, 2)).astype(float)
        charges = rng.choice([-1, 0, 1], size)
        assert_classified(points, charges, backend, dense_reference, ties=True)


@pytest.mark.parametrize("size", LARGE)
def test_large_random_sets_are_the_tree_reference_s(size, backend):
    """A camera frame's worth of vortices, uniform."""
    rng = np.random.default_rng(size)
    positions = rng.random((size, 2)) * FRAME
    charges = rng.choice([-1, 1], size)
    assert_classified(positions, charges, backend, tree_reference, ties=False)


@pytest.mark.parametrize("size", LARGE)
def test_large_lattice_sets_follow_the_rules(size, backend):
    """Half-integer points, many shared: ties everywhere, in every round."""
    rng = np.random.default_rng(size)
    positions = rng.integers(0, WIDE_LATTICE, (size, 2)) / 2
    charges = rng.choice([-1, 1], size)
    assert_classified(positions, charges, backend, tree_reference, ties=True)


@pytest.mark.parametrize("kind", ["minority", "core"])
def test_skewed_sets_are_the_reference_s(kind, backend):
    """A few vortices of one sign, or a dense core and far outliers."""
    for seed in SEEDS:
        positions, charges = skewed(kind, SIZES[-1], np.random.default_rng(seed))
        assert_classified(positions, charges, backend, dense_reference, ties=False)


@pytest.mark.parametrize("kind", ["minority", "core"])
def test_skewed_frames_cost_what_uniform_ones_do(kind):
    """The CPU's work per vortex on a skewed frame is within SKEW_WORK of a uniform one's."""
    rng = np.random.default_rng(SKEWED_SIZE)
    uniform = rng.random((SKEWED_SIZE, 2)) * FRAME, rng.choice([-1, 1], SKEWED_SIZE)
    positions, charges = skewed(kind, SKEWED_SIZE, rng)
    work = [
        classify.on_host(p, np.sign(q).astype(np.int8))[3]
        for p, q in (uniform, (positions, charges))
    ]
    assert work[1] <= SKEW_WORK * work[0]
    bound = WORK_PER_VORTEX_LOG * SKEWED_SIZE * np.log2(SKEWED_SIZE)
    assert max(work) <= bound


def fuzzed(seed: int):
    """Positions and charges of one random skewed set: clumps, a few minority charges."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(*FUZZ_SIZES))
    g = int(rng.integers(1, CLUMPS + 1))
    centers = rng.random((g, 2)) * CLUMP_SQUARE
    spread = rng.choice(CLUMP_SPREAD)
    p = centers[rng.integers(0, g, n)] + rng.normal(size=(n, 2)) * spread
    q = np.ones(n, int)
    k = int(rng.integers(1, max(2, n // MINORITY_FRACTION)))
    q[rng.choice(n, k, replace=False)] = -1
    if seed % TIED_EVERY == 0:
        p = np.round(p * TIE_GRID) / TIE_GRID
    return p, q


def test_fuzzed_skewed_sets_are_the_dense_reference_s():
    """Random clumped sets with a few minority charges, on the numpy backend."""
    for seed in range(FUZZ_CASES):
        positions, charges = fuzzed(seed)
        assert_classified(positions, charges, "numpy", dense_reference, ties=False)


def spy_on_handover(monkeypatch):
    """Return the calls of classify.on_host (their first rounds) and clusters_on_host."""
    host_rounds, cluster_calls = [], []
    on_host, clusters_on_host = classify.on_host, classify.clusters_on_host

    def spied_on_host(host, sign, first_round=0, *args):
        host_rounds.append(first_round)
        return on_host(host, sign, first_round, *args)

    def spied_clusters(*args):
        cluster_calls.append(args)
        return clusters_on_host(*args)

    monkeypatch.setattr(classify, "on_host", spied_on_host)
    monkeypatch.setattr(classify, "clusters_on_host", spied_clusters)
    return host_rounds, cluster_calls


def assert_same_clusters(got: VortexClusters, expected: VortexClusters):
    """Assert two results have the same dipoles, members and offsets."""
    for name in ("dipoles", "members", "offsets"):
        assert getattr(got, name).tolist() == getattr(expected, name).tolist(), name


def geometric_line():
    """Return a nested line: gaps grow by GEOMETRIC_RATIO, charges alternate."""
    gaps = GEOMETRIC_RATIO ** np.arange(GEOMETRIC_POINTS - 1)
    x = np.concatenate([[0.0], np.cumsum(gaps)])
    charges = np.where(np.arange(GEOMETRIC_POINTS) % 2 == 0, 1, -1)
    return np.stack([x, np.zeros(GEOMETRIC_POINTS)], axis=1), charges


@pytest.mark.parametrize("kind", ["line", "checkerboard"])
def test_tie_chains_hand_over_to_the_cpu_from_round_0_and_pair_by_index(
    kind, backend, monkeypatch
):
    """A device hands a tie chain to the CPU from round 0; each vortex pairs with the next."""
    positions, charges = tie_chain(kind)
    host_rounds, cluster_calls = spy_on_handover(monkeypatch)
    got = classify_on(positions, charges, backend)
    assert got.dipoles.tolist() == [[i, i + 1] for i in range(0, len(charges), 2)]
    assert got.offsets.tolist() == [0]
    if backend in DEVICE_BACKENDS:
        assert host_rounds == [0]
        assert not cluster_calls


def test_a_uniform_frame_finishes_rule_1_on_the_device(backend, monkeypatch):
    """A uniform random frame reaches DONE on the device: no handover, the CPU's result."""
    if backend not in DEVICE_BACKENDS:
        pytest.skip("device path only")
    rng = np.random.default_rng(UNIFORM_SEED)
    positions = held(rng.random((UNIFORM_COUNT, 2)) * UNIFORM_BOX, backend)
    charges = rng.choice([-1, 1], UNIFORM_COUNT)
    expected = classify_on(positions, charges, "numpy")
    host_rounds, cluster_calls = spy_on_handover(monkeypatch)
    got = classify_on(positions, charges, backend)
    assert len(cluster_calls) == 1
    assert not host_rounds
    assert_same_clusters(got, expected)


def test_a_nested_line_resumes_on_the_cpu_past_round_0(backend, monkeypatch):
    """A geometric line exhausts the device's passes: the CPU resumes at MOST_PASSES."""
    if backend not in DEVICE_BACKENDS:
        pytest.skip("device path only")
    positions, charges = geometric_line()
    positions = held(positions, backend)
    expected = classify_on(positions, charges, "numpy")
    host_rounds, cluster_calls = spy_on_handover(monkeypatch)
    got = classify_on(positions, charges, backend)
    assert host_rounds == [classify.MOST_PASSES]
    assert not cluster_calls
    assert_same_clusters(got, expected)


def test_the_kernel_refuses_bad_arguments():
    """libphaseutils_cpu checks its signs, positions, first round and dipoles."""
    p, sign = np.array([(0.0, 0.0), (1.0, 0.0), (5.0, 0.0)]), np.array([1, -1, 1])
    bad = {
        "sign": (p, sign * 2, 0, None),
        "position": (np.where(p == 5.0, np.nan, p), sign, 0, None),
        "first round": (p, sign, -1, None),
        "one-sided dipole": (p, sign, 1, np.array([1, -1, -1])),
        "same-sign dipole": (p, sign, 1, np.array([2, -1, 0])),
    }
    for name, (positions, s, first_round, partner) in bad.items():
        rounds = None if partner is None else np.where(partner >= 0, 0, -1)
        with pytest.raises(RuntimeError, match="classify_vortices"):
            classify.on_host(positions, s.astype(np.int8), first_round, partner, rounds)
            pytest.fail(name)
    partner, rounds, root, _ = classify.on_host(
        p, sign.astype(np.int8), 1, np.array([1, 0, -1]), np.array([0, 0, -1])
    )
    assert partner.tolist() == [1, 0, -1] and root.tolist() == [-1, -1, 2]


def test_rule_two_alone_refuses_bad_arguments():
    """libphaseutils_cpu's classify_clusters checks its signs, positions and dipoles."""
    p, sign = np.array([(0.0, 0.0), (1.0, 0.0), (5.0, 0.0)]), np.array([1, -1, 1])
    alone = np.array([-1, -1, -1])
    bad = {
        "sign": (p, sign * 2, alone),
        "position": (np.where(p == 5.0, np.nan, p), sign, alone),
        "one-sided dipole": (p, sign, np.array([1, -1, -1])),
        "same-sign dipole": (p, sign, np.array([2, -1, 0])),
        "partner out of range": (p, sign, np.array([3, -1, -1])),
    }
    for name, (positions, s, partner) in bad.items():
        with pytest.raises(RuntimeError, match="classify_clusters"):
            classify.clusters_on_host(positions, s, partner)
            pytest.fail(name)
    root, _ = classify.clusters_on_host(p, sign, np.array([1, 0, -1]))
    assert root.tolist() == [-1, -1, 2]


def test_near_ties_one_ulp_apart_are_told_apart(backend):
    """Two opposite vortices at 1 + 1 float32 ulp and 1 from 0: the nearer pairs."""
    positions = [
        (0.0, 0.0),
        (np.nextafter(1.0, 2.0, dtype=np.float32), 0.0),
        (0.0, 1.0),
    ]
    assert_classified(positions, [1, -1, -1], backend, dense_reference, ties=False)
    got = classify_on(held(positions, backend), np.array([1, -1, -1]), backend)
    assert got.dipoles.tolist() == [[0, 2]]


def test_real_frame_is_the_tree_reference_s(backend):
    """A simulated fluid's vortices (detect_vortices, smoothing 1, floor 0)."""
    directory = os.environ.get(REAL_FIELD_DIRECTORY)
    if directory is None:
        pytest.skip(f"{REAL_FIELD_DIRECTORY} is not set")
    path = Path(directory) / "field_defect.npy"
    if not path.exists():
        pytest.skip(f"{path} is not on this machine")
    field = np.load(path, mmap_mode="r")
    found = detect_vortices(field[REAL_FRAME], smoothing=1.0, floor=0.0)
    positions = np.asarray(found.positions).reshape(-1, 2)
    charges = np.asarray(found.charges).ravel()
    assert_classified(positions, charges, backend, tree_reference, ties=False)


def test_a_lone_dipole(backend):
    """Two opposite vortices: one dipole, no cluster."""
    got = classify_on(np.array([(3.0, 4.0), (0.0, 0.0)]), np.array([-1, 1]), backend)
    np.testing.assert_array_equal(got.dipoles, [[0, 1]])
    assert got.offsets.tolist() == [0]


def test_two_separated_same_sign_clusters(backend):
    """Two tight + pairs, a tight - pair between them farther off: three clusters."""
    positions = np.array(
        [(0, 0), (1, 0), (100, 0), (101, 0), (50, 40), (51, 40)], float
    )
    got = classify_on(positions, np.array([1, 1, 1, 1, -1, -1]), backend)
    assert got.dipoles.shape == (0, 2)
    assert [c.tolist() for c in groups(got.members, got.offsets)] == [
        [0, 1],
        [2, 3],
        [4, 5],
    ]


def test_one_sign_left_is_one_cluster(backend):
    """With no opposite vortex, every one of a sign is in one cluster, however far."""
    positions = np.array([(0, 0), (1000, 0), (0, 7), (3, 3)], float)
    got = classify_on(positions, np.array([1, 1, 1, 0]), backend)
    assert [c.tolist() for c in groups(got.members, got.offsets)] == [[0, 1, 2], [3]]


def test_a_square_of_four_pairs_the_lowest_indices(backend):
    """Each vortex is as near two opposite ones: the lowest indices pair first."""
    positions = np.array([(0, 0), (1, 1), (1, 0), (0, 1)], float)
    got = classify_on(positions, np.array([1, 1, -1, -1]), backend)
    np.testing.assert_array_equal(got.dipoles, [[0, 2], [1, 3]])
    assert got.offsets.tolist() == [0]


def test_a_symmetric_lattice_pairs_by_index(backend):
    """A 4 x 4 checkerboard, every vortex 1 from 2 to 4 opposite ones: rows pair up."""
    y, x = np.mgrid[0:4, 0:4]
    positions = np.stack([x.ravel(), y.ravel()], axis=1).astype(float)
    charges = np.where((x + y).ravel() % 2 == 0, 1, -1)
    assert_classified(positions, charges, backend, dense_reference, ties=True)
    got = classify_on(positions, charges, backend)
    assert got.dipoles.tolist() == [[i, i + 1] for i in range(0, 16, 2)]


def test_a_pair_as_far_as_an_opposite_one_is_not_linked(backend):
    """(0, 0) and (0, 5) are 5 apart, and 5 from (-5, 0): no link, no dipole."""
    positions = np.array([(0, 0), (0, 5), (-5, 0), (-5, 1)], float)
    got = classify_on(positions, np.array([1, 1, -1, -1]), backend)
    assert got.dipoles.shape == (0, 2)
    assert [c.tolist() for c in groups(got.members, got.offsets)] == [[0], [1], [2, 3]]


def test_a_tied_opposite_neighbour_is_a_nearest_neighbour(backend):
    """Vortex 4 is 1 away from both 0 (same sign) and 2 (opposite): 2 and 4 pair."""
    positions = np.array([(2, 3), (3, 0), (0, 3), (3, 0), (1, 3), (1, 1)], float)
    found = classify_on(positions, np.array([1, -1, -1, 1, 1, -1]), backend)
    assert found.dipoles.tolist() == [[1, 3], [2, 4], [0, 5]]
    assert found.offsets.tolist() == [0]


def test_a_dipole_found_in_the_second_round(backend):
    """Round 1 takes {0, 1}; then 2 and 3, each nearer 1 before, pair up."""
    positions = np.array(
        [(0, 0), (1, 0), (2.5, 0), (-2, 0), (20, 0), (21, 0), (20, 10), (21, 10)], float
    )
    charges = np.array([1, -1, 1, -1, 1, 1, -1, -1])
    assert_classified(positions, charges, backend, dense_reference, ties=False)
    got = classify_on(positions, charges, backend)
    np.testing.assert_array_equal(got.dipoles, [[0, 1], [2, 3]])
    assert [c.tolist() for c in groups(got.members, got.offsets)] == [[4, 5], [6, 7]]


def test_lists_and_float64_mlx_are_taken():
    """A list goes to the CPU; float64 MLX positions are taken, as float32."""
    got = classify_vortices([(0, 0), (0.1, 0)], [1, -1])
    assert got.dipoles.tolist() == [[0, 1]]
    mx = pytest.importorskip("mlx.core")
    positions = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.5)])
    got = classify_vortices(
        mx.array(positions, dtype=mx.float64), mx.array([1, -1, -1])
    )
    assert np.asarray(got.dipoles).tolist() == [[0, 1]]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_positions_not_finite_raise(bad, backend):
    """A position not finite raises ValueError."""
    positions = np.array([(0.0, 0.0), (bad, 1.0)])
    with pytest.raises(ValueError, match="finite"):
        classify_vortices(on(positions, backend), on(np.array([1, -1]), backend))


def test_positions_spanning_more_than_float64_raise():
    """Finite positions whose box is wider than float64 holds raise ValueError."""
    positions = np.array([(-1e308, 0.0), (1e308, 1.0)])
    with pytest.raises(ValueError, match="finite extent"):
        classify_vortices(positions, np.array([1, -1]))


def test_shapes_that_do_not_fit_raise():
    """Positions not (n, 2), or as many charges as positions, raise ValueError."""
    with pytest.raises(ValueError):
        classify_vortices(np.zeros((3, 2)), np.ones(2))
    with pytest.raises(ValueError):
        classify_vortices(np.zeros((3, 3)), np.ones(3))


def test_clusters_on_host_rejects_mismatched_lengths():
    """Three positions and signs with two partners raise ValueError."""
    with pytest.raises(ValueError):
        classify.clusters_on_host(
            np.zeros((3, 2)), np.ones(3, dtype=np.int8), np.full(2, -1, np.int32)
        )
