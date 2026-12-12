"""Vortices of a field's planes: found where the field winds, then classified.

``detect_vortices`` runs the ``plaquette_vortices`` kernel (kernels/vortices.py)
of libphaseutils_cpu: the phase's winding round each plaquette of each plane,
kept where the field is bright about it, and brings back only the list, with
each plaquette's four corners, from which each vortex is placed at the zero of
the bilinear interpolant. ``classify_vortices`` sorts one plane's vortices into
dipoles and same-sign clusters (Reeves et al., arXiv:1209.5824); the cluster
functions measure them. From NLSE 2c34fb64 NLSE/vortices.py, its grid taken as
a spacing and an origin rather than from a solver.
"""

from types import ModuleType
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import kernels
from .kernels import Backend, classify, vortices

# The grid axes of a plane: the field's last two, (rows, columns) = (y, x).
PLANE_AXES = 2
# Where a plaquette whose interpolant has no usable zero puts its vortex: its
# centre, in cells from its first corner.
CENTRE = 0.5
# The mask box's least half-side, in cells: a box of 2 x 2 points.
LEAST_HALF_BOX = 1
# The size bins of cluster_histogram are centred on the integers: half a
# vortex on each side.
HALF_BIN = 0.5


class Vortices(NamedTuple):
    """Vortices of a stack of planes, sorted by plane, then row, then column.

    Attributes:
        positions (np.ndarray): ``(n, 2)`` float64, (x, y) in the units of
            ``spacing``: the zero of the field's bilinear interpolant on its
            plaquette; x runs along the columns, y along the rows.
        charges (np.ndarray): ``(n,)`` int32 windings: +1 for ``(x - x0) + i (y -
            y0)``, whose phase turns counter-clockwise in (x, y).
        planes (np.ndarray): ``(n,)`` int64, each one's plane as a flat index of
            the field's ``shape[:-2]`` (``np.unravel_index(planes,
            field.shape[:-2])``); 0 for a single plane.
    """

    positions: np.ndarray
    charges: np.ndarray
    planes: np.ndarray


class VortexClusters(NamedTuple):
    """One plane's vortices sorted by the two rules of Reeves et al.

    The clusters are flat, as a sparse matrix's rows: cluster c is
    ``members[offsets[c]:offsets[c + 1]]``, and ``np.diff(offsets)`` their
    sizes. All three are arrays of the positions' backend.

    Attributes:
        dipoles (np.ndarray): ``(m, 2)`` int64 index pairs ``i < j``, in the
            order rule 1 found them.
        members (np.ndarray): ``(k,)`` int64, the vortices in no dipole, by
            cluster, a free vortex a cluster of one; each cluster sorted, and
            the clusters ordered by their first index.
        offsets (np.ndarray): ``(clusters + 1,)`` int64, where each cluster
            starts in members, then ``k``.
    """

    dipoles: np.ndarray
    members: np.ndarray
    offsets: np.ndarray


def _box_half_widths(
    shape: tuple, smoothing: float, spacing: tuple[float, float]
) -> tuple[int, int]:
    """Return the mask box's half-rows and half-columns for a length.

    Args:
        shape (tuple): The plane's (rows, columns).
        smoothing (float): Half the box's side, in the units of ``spacing``.
        spacing (tuple): (dx, dy), the columns' and the rows' step.

    Returns:
        tuple: ``smoothing`` in cells of y and of x, rounded, from 1 to half
            the plane's points along that axis.
    """
    rows, cols = (
        min(max(round(smoothing / float(step)), LEAST_HALF_BOX), points // 2)
        for step, points in ((spacing[1], shape[0]), (spacing[0], shape[1]))
    )
    return rows, cols


def _box_thresholds(stack: np.ndarray, floor: float, half_rows: int, half_cols: int):
    """Return each plane's least box sum: floor x its mean |A|^2 x the box's points.

    Args:
        stack (np.ndarray): The field, ``(planes, rows, cols)``.
        floor (float): The box's least mean intensity, over the plane's mean.
        half_rows (int): Half the box's rows.
        half_cols (int): Half the box's columns.

    Returns:
        np.ndarray: ``(planes,)`` float64; NaN for a plane holding a NaN, which
            masks all its windings.
    """
    # BLAS's dot, a sixth of np.mean(np.abs(stack) ** 2)'s time at 3840 x 2160
    # complex64 (2.1 against 12.0 ms, M3 Max, 2026-12-12). It sums at the
    # field's width: 1.3e-3 relative off the float64 mean there, which moves
    # the mask's edge by as little.
    power = np.array([np.vdot(plane, plane).real for plane in stack])
    mean = power / (stack.shape[-2] * stack.shape[-1])
    return floor * mean * (2 * half_rows) * (2 * half_cols)


def _bilinear_zeros(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return where each plaquette's bilinear interpolant is 0, in cells.

    With the corners z0 at (0, 0), z1 at (1, 0), z2 at (1, 1) and z3 at (0, 1)
    in (u, v) = (column, row), the interpolant is ``z0 + B u + C v + D u v``.
    It is 0 where ``P = z0 + B u`` and ``Q = C + D u`` are parallel, a
    quadratic in u, and then at ``v = -Re(P Q*) / |Q|^2``. Of the two roots, the
    one nearest the plaquette, clipped to it; with neither, its centre.

    Args:
        corners (np.ndarray): ``(n, 4)`` complex, each plaquette's z0 ... z3.

    Returns:
        tuple: u and v, ``(n,)`` float64 each, in [0, 1].
    """
    z0, z1, z2, z3 = np.asarray(corners, dtype=np.complex128).T
    B, C, D = z1 - z0, z3 - z0, z2 - z1 - z3 + z0
    a = (B * D.conj()).imag
    b = (z0 * D.conj()).imag + (B * C.conj()).imag
    c = (z0 * C.conj()).imag
    best_u, best_v = np.full(len(a), CENTRE), np.full(len(a), CENTRE)
    best = np.full(len(a), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        # The stable pair of roots: q / a and c / q; a = 0 leaves -c / b.
        q = -(b + np.copysign(np.sqrt(b * b - 4 * a * c), b)) / 2
        for u in (q / a, c / q):
            P, Q = z0 + B * u, C + D * u
            v = -(P * Q.conj()).real / (Q * Q.conj()).real
            outside = np.hypot(u - np.clip(u, 0, 1), v - np.clip(v, 0, 1))
            better = np.isfinite(u) & np.isfinite(v) & (outside < best)
            best = np.where(better, outside, best)
            best_u = np.where(better, np.clip(u, 0, 1), best_u)
            best_v = np.where(better, np.clip(v, 0, 1), best_v)
    return best_u, best_v


def _vortex_list(A, threshold, half_rows: int, half_cols: int, capacity: int):
    """Return the kernel's list and corners, launched again if it overflowed.

    Args:
        A (np.ndarray): The field, ``(planes, rows, cols)``.
        threshold (np.ndarray): Each plane's least box sum.
        half_rows (int): Half the mask box's rows.
        half_cols (int): Half the mask box's columns.
        capacity (int): Rows of the first launch's list.

    Returns:
        tuple: The ``(n, COLUMNS)`` int32 list and the ``(n, CORNERS)`` corners.
    """
    count, found, corners = vortices.plaquette_vortices(
        A, threshold, half_rows, half_cols, capacity
    )
    if count <= capacity:
        return found, corners
    return vortices.plaquette_vortices(A, threshold, half_rows, half_cols, count)[1:]


def detect_vortices(
    field: ArrayLike,
    smoothing: float = 1.0,
    floor: float = 0.1,
    *,
    spacing: tuple[float, float] = (1.0, 1.0),
    origin: tuple[float, float] = (0.0, 0.0),
    periodic: bool = False,
    capacity: int = vortices.CAPACITY,
) -> Vortices:
    """Return the vortices of each plane of a field.

    A plaquette of four neighbouring points holds a vortex where the field's
    phase winds round it. One is kept where
    ``|field|^2``, averaged over a square box about it of side ``2
    smoothing``, is at least ``floor`` times its plane's mean: in the noise
    outside a beam, phase singularities are everywhere and none is a vortex
    of the beam. A phase map alone is ``np.exp(1j * phase)``, whose box means
    are all its plane's. On a periodic plane the charges sum to 0: a single
    vortex in an image comes with windings across its edges, which only
    ``periodic=True`` keeps. The mask box wraps at the edges in either case.

    Args:
        field (ArrayLike): ``(*planes, rows, cols)`` complex64 or complex128.
        smoothing (float): Half the mask box's side, in the units of
            ``spacing``, rounded to cells and clipped to 1 to half the plane;
            a few healing lengths.
        floor (float): The box's least mean intensity, over the plane's mean;
            0 keeps every winding.
        spacing (tuple): (dx, dy), the step between columns and between rows.
        origin (tuple): (x, y) of the point (row 0, column 0).
        periodic (bool): Whether the plaquettes across the last row and column,
            whose corners wrap to the first, are kept.
        capacity (int): Rows of the list of a first launch; more vortices run
            it once again with room for all.

    Returns:
        Vortices: Positions, charges and planes, sorted by plane, then
            plaquette.

    Raises:
        TypeError: If the field is not complex64 or complex128.
        ValueError: If the field has no plane of 2 x 2 points at least.
    """
    A = np.asarray(field)
    if A.ndim < PLANE_AXES:
        raise ValueError(
            f"detect_vortices takes planes, not a field of shape {A.shape}"
        )
    rows, cols = A.shape[-PLANE_AXES:]
    stack = A.reshape(-1, rows, cols)
    half_rows, half_cols = _box_half_widths((rows, cols), smoothing, spacing)
    threshold = _box_thresholds(stack, floor, half_rows, half_cols)
    found, corners = _vortex_list(stack, threshold, half_rows, half_cols, capacity)
    order = np.lexsort((found[:, vortices.PLAQUETTE], found[:, vortices.PLANE]))
    found, corners = found[order], corners[order]
    r, c = np.divmod(found[:, vortices.PLAQUETTE].astype(np.int64), cols)
    inside = periodic | ((r + 1 < rows) & (c + 1 < cols))
    found, corners, r, c = found[inside], corners[inside], r[inside], c[inside]
    u, v = _bilinear_zeros(corners)
    # The last plaquettes' far halves wrap to the first.
    x = origin[0] + np.mod(c + u, cols) * spacing[0]
    y = origin[1] + np.mod(r + v, rows) * spacing[1]
    return Vortices(
        np.stack((x, y), axis=-1),
        found[:, vortices.CHARGE].copy(),
        found[:, vortices.PLANE].astype(np.int64),
    )


def _vortex_clusters(
    partner: np.ndarray, rounds: np.ndarray, root: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the dipoles, and the clusters' members and offsets (VortexClusters).

    Args:
        partner (np.ndarray): Each vortex's dipole partner, or -1.
        rounds (np.ndarray): The round of rule 1 that paired it, or -1.
        root (np.ndarray): Its cluster's least index, or -1 in a dipole.

    Returns:
        tuple: ``(m, 2)`` int64 dipoles by round, then first index; the
            vortices in no dipole, int64, by cluster then index; and the int64
            offsets of the clusters in them, then their count.
    """
    first = np.flatnonzero(partner > np.arange(len(partner)))
    first = first[np.argsort(rounds[first], kind="stable")]
    dipoles = np.stack((first, partner[first].astype(np.int64)), axis=1)
    alone = np.flatnonzero(partner < 0)
    order = np.argsort(root[alone], kind="stable")
    members, roots = alone[order], root[alone][order]
    # Roots are indices, never -1: the first member always starts a cluster.
    starts = np.flatnonzero(np.diff(roots, prepend=-1))
    return dipoles, members, np.append(starts, len(members))


def classify_vortices(positions: ArrayLike, charges: ArrayLike) -> VortexClusters:
    """Sort one plane's vortices into dipoles and clusters (arXiv:1209.5824).

    Rule 1, repeated until it finds none: two opposite-sign vortices each the
    other's nearest form a dipole and leave. Rule 2, on those left: two
    same-sign vortices closer to each other than either is to an
    opposite-sign one are linked, and a cluster is a connected set of links.
    Distances are Euclidean (no periodic images), compared as ``dx * dx + dy
    * dy`` in float64 on every backend, bit for bit; a vortex's nearest
    neighbours are all those at its least distance; where it has several
    opposite-sign ones, the lowest indices pair first; a same-sign pair as
    far apart as one of them is from an opposite-sign vortex is not linked.
    It runs where the positions are: libphaseutils_cpu for numpy (or a
    list), the GPU for cupy and MLX, which return their own arrays.

    Args:
        positions (ArrayLike): ``(n, 2)`` positions, as ``Vortices.positions``
            of one plane: numpy (or anything numpy takes, flattened to pairs),
            cupy, or MLX (float32, or float64, which MLX holds on the CPU).
        charges (ArrayLike): ``(n,)`` charges, on the positions' device or
            the host; only their signs count.

    Returns:
        VortexClusters: The dipoles, and the clusters' members and offsets, as
            indices into the inputs, arrays of the positions' backend.

    Raises:
        ValueError: If a position is not finite (or the positions span more
            than float64 holds), or the shapes do not fit.
        TypeError: If the charges are on another device than the positions,
            or the positions are not an array numpy, cupy or MLX knows.
    """
    backend = kernels.find_backend(positions)
    if backend in (None, Backend.CPU):
        positions = np.asarray(positions, dtype=np.float64).reshape(-1, PLANE_AXES)
        backend = Backend.CPU
    dev = kernels.kernels_of(backend)
    held = kernels.find_backend(charges)
    if held is backend:
        on_device = charges
    elif held in (Backend.CUDA, Backend.METAL):
        raise TypeError(
            f"charges on {held.value}, positions on {backend.value}: put them on "
            "one device"
        )
    else:
        on_device = dev.from_host(np.asarray(charges).reshape(-1))
    found = classify.classify_vortices(positions, on_device)
    return VortexClusters(*(dev.from_host(a) for a in _vortex_clusters(*found)))


def _backend(*arrays) -> tuple:
    """Return the kernels module of the first array's backend, and the arrays.

    numpy's for a list, whose arrays are then numpy's.
    """
    dev = kernels.kernels_of(kernels.find_backend(arrays[0]) or Backend.CPU)
    if dev.xp is np:
        return dev, *(np.asarray(A) for A in arrays)
    else:
        return dev, *arrays


def cluster_histogram(offsets, plot: bool = False) -> tuple:
    """Return a histogram of the clusters' sizes, as arrays of offsets' backend.

    Args:
        offsets (Any): The clusters' offsets, as VortexClusters.offsets:
            numpy, cupy or MLX.
        plot (bool): Whether to plot the histogram (needs matplotlib).

    Returns:
        hist, bin_edges: hist[n - 1] is the number of clusters of n
            vortices, for n = 1 to the largest size; bin_edges are the
            half-integers around each size. Both are empty but for the edge
            0.5 when there is no cluster.
    """
    dev, offsets = _backend(offsets)
    xp = dev.xp
    sizes = offsets[1:] - offsets[:-1]
    largest = int(sizes.max()) if sizes.size else 0
    hist = dev.add_at(xp.zeros(largest + 1, dtype=sizes.dtype), sizes, 1)[1:]
    bin_edges = xp.arange(largest + 1) + HALF_BIN
    if plot:
        _plot_cluster_histogram(dev.to_host(hist), dev.to_host(bin_edges))
    return hist, bin_edges


def _plot_cluster_histogram(hist: np.ndarray, bin_edges: np.ndarray) -> None:
    """Show the histogram of the cluster sizes.

    Args:
        hist (np.ndarray): Number of clusters per size.
        bin_edges (np.ndarray): Edges of the size bins.
    """
    import matplotlib.pyplot as plt

    plt.stairs(hist, bin_edges, fill=True)
    plt.yscale("log")
    plt.xlabel("Size of the cluster")
    plt.ylabel("Number of clusters")
    plt.title("Histogram of cluster size")
    plt.show()


def _cluster_of(dev: ModuleType, offsets):
    """Return, for each entry of members, the index of its cluster."""
    xp = dev.xp
    # The clusters started up to each entry, the first aside.
    starts = dev.add_at(
        xp.zeros(int(offsets[-1]) + 1, dtype=offsets.dtype), offsets[1:], 1
    )
    return xp.cumsum(starts[:-1])


def _cluster_sums(dev: ModuleType, values, cluster, count: int):
    """Return the sums of values, a row per member, over each of count clusters."""
    zeros = dev.xp.zeros((count, *values.shape[1:]), dtype=values.dtype)
    return dev.add_at(zeros, cluster, values)


def cluster_barycenters(vortices, members, offsets):
    """Return the clusters' barycentres, as an array of the positions' backend.

    Args:
        vortices (Any): (n, 2) positions (x, y), as Vortices.positions;
            further columns are ignored. numpy, cupy or MLX.
        members (Any): The clusters' members, as VortexClusters.members.
        offsets (Any): Their offsets, as VortexClusters.offsets.

    Returns:
        ``(clusters, 2)`` float32 barycentres (x, y), summed in the
            positions' float type.
    """
    dev, vortices, members, offsets = _backend(vortices, members, offsets)
    sizes = offsets[1:] - offsets[:-1]
    if len(sizes) == 0:
        return dev.xp.zeros((0, PLANE_AXES), dtype=dev.xp.float32)
    cluster = _cluster_of(dev, offsets)
    sums = _cluster_sums(dev, vortices[members, :PLANE_AXES], cluster, len(sizes))
    return (sums / sizes[:, None]).astype(dev.xp.float32)


def cluster_radii(vortices, members, offsets, barys):
    """Return the clusters' mean distances of their members to their barycentre.

    Args:
        vortices (Any): (n, 2) positions (x, y), as Vortices.positions;
            further columns are ignored. numpy, cupy or MLX.
        members (Any): The clusters' members, as VortexClusters.members.
        offsets (Any): Their offsets, as VortexClusters.offsets.
        barys (Any): ``(clusters, 2)`` barycentres, as from
            cluster_barycenters.

    Returns:
        ``(clusters,)`` float32 radii, an array of the positions' backend.
    """
    dev, vortices, members, offsets, barys = _backend(vortices, members, offsets, barys)
    xp = dev.xp
    sizes = offsets[1:] - offsets[:-1]
    if len(sizes) == 0:
        return xp.zeros((0,), dtype=xp.float32)
    cluster = _cluster_of(dev, offsets)
    away = vortices[members, :PLANE_AXES] - barys[cluster]
    distance = xp.sqrt(away[:, 0] * away[:, 0] + away[:, 1] * away[:, 1])
    total = _cluster_sums(dev, distance, cluster, len(sizes))
    return (total / sizes).astype(xp.float32)
