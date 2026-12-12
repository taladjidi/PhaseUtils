"""The reference classify_vortices: the Python k-d tree version it replaced.

PhaseUtils/vortices.py at the stage-1 commit (NLSE 2c34fb64's), kept for the
tests. One change: the distance compared is ``dx * dx + dy * dy`` (squared)
rather than ``np.hypot(dx, dy)``, the formula the CPU and CUDA use: hypot
rounds differently on each libm, the square is IEEE's everywhere. On a
half-integer lattice of 160000 pairs, hypot keeps 108652 ties on macOS 27 and
108479 on glibc 2.43; the square keeps 108652 on both (measured 2026-12-12).
"""

import itertools

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from PhaseUtils.vortices import VortexClusters

# How far past a k-d tree's distance the exact one may lie, relative: the
# tree and the square round differently by a few ulps. Only widens the set of
# candidates the exact distances are taken over.
TREE_SLACK = 1e-9
# Vortices a k-d tree query is asked for: the source itself, when it is in
# the tree, and its nearest.
NEIGHBOURS = 2
# Indices in a dipole or a link.
PAIR = 2
# A charge's two signs, in the order rule 2 takes them.
SIGNS = (1, -1)
# The positions' axes.
PLANE_AXES = 2


def _distances(positions: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Return the squared distances of pairs (i, j): the one formula every rule compares."""
    dx = positions[i, 0] - positions[j, 0]
    dy = positions[i, 1] - positions[j, 1]
    return dx * dx + dy * dy


def _within(p, tree: KDTree, sources, targets, reach):
    """Return the pairs (source, another target) within each source's reach.

    Args:
        p (np.ndarray): ``(n, 2)`` positions.
        tree (KDTree): The tree of ``p[targets]``.
        sources (np.ndarray): Indices searched from.
        targets (np.ndarray): The tree's indices.
        reach (np.ndarray): Each source's radius; TREE_SLACK is added.

    Returns:
        tuple: The pairs' i (a source) and j (a target), ``i != j``.
    """
    balls = tree.query_ball_point(p[sources], reach * (1 + TREE_SLACK))
    i = np.repeat(sources, [len(ball) for ball in balls])
    members = np.fromiter((m for ball in balls for m in ball), np.int64, len(i))
    j = targets[members]
    return i[i != j], j[i != j]


def _nearest(p: np.ndarray, sources: np.ndarray, targets: np.ndarray):
    """Return each source's squared distance to its nearest other target, and the pairs.

    Args:
        p (np.ndarray): ``(n, 2)`` positions.
        sources (np.ndarray): Indices searched from.
        targets (np.ndarray): Indices searched; they may hold the sources.

    Returns:
        tuple: ``(n,)`` distances, inf off the sources and where there is no
            other target; and the candidate pairs' i, j and distance.
    """
    nearest = np.full(len(p), np.inf)
    if len(sources) == 0 or len(targets) == 0:
        empty = np.empty(0, dtype=np.int64)
        return nearest, (empty, empty, np.empty(0))
    tree = KDTree(p[targets])
    # The farthest of the neighbours found: past the source itself where it is
    # a target (a missing neighbour comes back at inf).
    near = tree.query(p[sources], k=NEIGHBOURS)[0]
    reach = np.where(np.isfinite(near), near, 0).max(axis=1)
    i, j = _within(p, tree, sources, targets, reach)
    d = _distances(p, i, j)
    np.minimum.at(nearest, i, d)
    return nearest, (i, j, d)


def _mutual_opposite_pairs(positions: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Return rule 1's pairs: opposite signs, each at the other's nearest distance.

    A vortex's nearest neighbours are all those at its least distance, so a
    tie does not hide an opposite-sign partner behind a same-sign one. Where
    a vortex has several such partners, the pairs are taken in (i, j) order,
    each vortex once: the lowest indices win.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions.
        signs (np.ndarray): ``(n,)`` signs of the charges.

    Returns:
        np.ndarray: ``(m, 2)`` int64 local index pairs ``i < j``.
    """
    everyone = np.arange(len(signs))
    nearest, (i, j, d) = _nearest(positions, everyone, everyone)
    tied = (i < j) & (d == nearest[i]) & (d == nearest[j]) & (signs[i] * signs[j] < 0)
    i, j = i[tied], j[tied]
    order = np.lexsort((j, i))
    used = np.zeros(len(signs), dtype=bool)
    pairs = []
    for a, b in zip(i[order].tolist(), j[order].tolist(), strict=True):
        if not (used[a] or used[b]):
            used[a] = used[b] = True
            pairs.append((a, b))
    return np.array(pairs, dtype=np.int64).reshape(-1, PAIR)


def _dipoles(positions: np.ndarray, signs: np.ndarray):
    """Return rule 1's dipoles, repeated until it finds none, and those left.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions.
        signs (np.ndarray): ``(n,)`` signs of the charges.

    Returns:
        tuple: ``(m, 2)`` int64 index pairs in the order found, and the
            indices in no dipole.
    """
    alive = np.arange(len(signs))
    dipoles = [np.empty((0, PAIR), dtype=np.int64)]
    pairs = _mutual_opposite_pairs(positions, signs)
    while len(pairs):
        dipoles.append(alive[pairs])
        alive = np.delete(alive, pairs.ravel())
        pairs = _mutual_opposite_pairs(positions[alive], signs[alive])
    return np.concatenate(dipoles), alive


def _same_sign_links(p: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Return rule 2's links: same-sign pairs closer than either's opposite.

    Args:
        p (np.ndarray): ``(n, 2)`` positions of the vortices in no dipole.
        signs (np.ndarray): ``(n,)`` signs of their charges.

    Returns:
        np.ndarray: ``(m, 2)`` int64 index pairs ``i < j``.
    """
    links = [np.empty((0, PAIR), dtype=np.int64)]
    for sign in SIGNS:
        own, other = np.flatnonzero(signs == sign), np.flatnonzero(signs == -sign)
        if len(own) == 0:
            continue
        if len(other) == 0:
            # None of the other sign is left: one cluster holds them all.
            links.append(np.stack((own[:-1], own[1:]), axis=1))
            continue
        opposite = _nearest(p, own, other)[0]
        i, j = _within(p, KDTree(p[own]), own, own, np.sqrt(opposite[own]))
        linked = (i < j) & (_distances(p, i, j) < np.minimum(opposite[i], opposite[j]))
        links.append(np.stack((i[linked], j[linked]), axis=1))
    return np.concatenate(links)


def _clusters(links: np.ndarray, alive: np.ndarray) -> tuple:
    """Return the connected sets of links, as sorted arrays of ``alive``'s indices.

    Args:
        links (np.ndarray): ``(m, 2)`` pairs, as positions in ``alive``.
        alive (np.ndarray): The vortices in no dipole, sorted.

    Returns:
        tuple: One int64 array per cluster, ordered by their first index.
    """
    if len(alive) == 0:
        return ()
    graph = coo_array(
        (np.ones(len(links)), (links[:, 0], links[:, 1])),
        shape=(len(alive), len(alive)),
    )
    count, label = connected_components(graph, directed=False)
    return tuple(sorted((alive[label == c] for c in range(count)), key=lambda m: m[0]))


def classify_vortices(positions, charges) -> VortexClusters:
    """Sort one plane's vortices into dipoles and clusters (arXiv:1209.5824).

    Rule 1, repeated until it finds none: two opposite-sign vortices each the
    other's nearest form a dipole and leave. Rule 2, on those left: two
    same-sign vortices closer to each other than either is to an
    opposite-sign one are linked, and a cluster is a connected set of links.
    Distances are Euclidean (no periodic images), all from one formula; a
    vortex's nearest neighbours are all those at its least distance; where it
    has several opposite-sign ones, the lowest indices pair first; a
    same-sign pair as far apart as one of them is from an opposite-sign vortex
    is not linked.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions, as ``Vortices.positions``
            of one plane.
        charges (np.ndarray): ``(n,)`` charges; only their signs count.

    Returns:
        VortexClusters: The dipoles, and the clusters' members and offsets, as
            indices into the inputs.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, PLANE_AXES)
    signs = np.sign(np.asarray(charges))
    dipoles, alive = _dipoles(positions, signs)
    links = _same_sign_links(positions[alive], signs[alive])
    return VortexClusters(dipoles, *flat(_clusters(links, alive)))


def flat(clusters) -> tuple[np.ndarray, np.ndarray]:
    """Return index arrays, one per cluster, as VortexClusters' members and offsets."""
    sizes = [len(c) for c in clusters]
    members = np.concatenate(clusters) if sizes else np.empty(0, dtype=np.int64)
    return members.astype(np.int64), np.concatenate(([0], np.cumsum(sizes))).astype(
        np.int64
    )


def groups(members, offsets) -> list:
    """Return VortexClusters' members and offsets as one index array per cluster."""
    members = np.asarray(members)
    return [members[a:b] for a, b in itertools.pairwise(np.asarray(offsets).tolist())]
