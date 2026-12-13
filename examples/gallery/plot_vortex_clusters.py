"""
Dipoles and clusters
====================

:func:`PhaseUtils.vortices.classify_vortices` sorts one plane's vortices by
the two rules of Reeves et al.: opposite-sign mutual nearest neighbours are
dipoles, then same-sign vortices closer to each other than either is to an
opposite-sign one share a cluster. The configuration here is built so that
the rules give one dipole, a cluster of three, a cluster of two and a free
vortex; the vortices are first found in the field they make with
:func:`PhaseUtils.vortices.detect_vortices`. See :doc:`/math/clustering`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.velocity import helmholtz_decomp
from PhaseUtils.vortices import (
    classify_vortices,
    cluster_barycenters,
    cluster_histogram,
    cluster_radii,
    detect_vortices,
)

# Grid points (rows, columns); positions are in px from the centre.
SHAPE = (256, 256)
# The vortex cores' healing length, px.
HEALING = 2.0
# detect_vortices' mask box half-side, px: a few healing lengths.
SMOOTHING = 3 * HEALING
# The vortices (x, y, charge), px. A dipole 8 px wide; three +1 within 8 px of
# each other, 90 px from the nearest -1; two -1 7 px apart; a +1 alone, farther
# from the three than they are from a -1. All are moved off the grid points by
# OFF_GRID.
OFF_GRID = np.array([0.37, 0.21, 0.0])
VORTICES = OFF_GRID + np.array(
    [
        [-60.0, 40.0, +1],
        [-52.0, 40.0, -1],
        [40.0, -40.0, +1],
        [48.0, -40.0, +1],
        [44.0, -33.0, +1],
        [-50.0, -50.0, -1],
        [-43.0, -50.0, -1],
        [0.0, 60.0, +1],
    ]
)
# The cluster sizes the rules give, from 1 up: one of each.
SIZES = [1, 1, 1]
# Streamline density of the figure (matplotlib's streamplot, dimensionless).
STREAM_DENSITY = 2
# Colours of the figure: + vortices and their cluster links, - ones, dipoles.
PLUS, MINUS, DIPOLE = "r", "b", "g"
# Tolerance on a found position, px: the cores' product is not bilinear, and
# the CPU backend put the vortices up to 0.056 px off.
POSITION_TOLERANCE = 0.1
# A grid's centre is at half its size.
HALF = 2


def grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y), x along the columns, from the centre."""
    y, x = np.indices(shape, dtype=np.float64)
    return x - shape[1] // HALF, y - shape[0] // HALF


def field_of(vortices: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the product of tanh-cored vortices (x0, y0, charge) on the grid."""
    field = np.ones(x.shape, dtype=np.complex128)
    for x0, y0, charge in vortices:
        dx, dy = x - x0, y - y0
        core = np.tanh(np.hypot(dx, dy) / HEALING)
        field *= core * np.exp(1j * charge * np.arctan2(dy, dx))
    return field.astype(np.complex64)


def planted_index(positions: np.ndarray, planted: np.ndarray) -> np.ndarray:
    """Return, for each found position, the index of the nearest planted vortex."""
    distance = np.hypot(*(positions[:, None, :] - planted[None, :, :2]).T)
    return np.argmin(distance.T, axis=1)


# %%
# Finding the vortices
# --------------------
# Positions come back in pixels with the origin at (row 0, column 0); the
# grid's ``origin`` puts them in the frame the vortices were placed in.
x, y = grid(SHAPE)
field = field_of(VORTICES, x, y)
found = detect_vortices(
    field,
    smoothing=SMOOTHING,
    origin=(-(SHAPE[1] // 2), -(SHAPE[0] // 2)),
)
which = planted_index(found.positions, VORTICES)
offset = np.abs(found.positions - VORTICES[which, :2]).max()
print(f"found {len(found.charges)} vortices, at most {offset:.3f} px off")
assert sorted(which.tolist()) == list(range(len(VORTICES)))
assert np.array_equal(found.charges, VORTICES[which, 2])
assert offset < POSITION_TOLERANCE

# %%
# Classifying them
# ----------------
# ``dipoles`` holds index pairs into the found vortices; the clusters are flat:
# cluster c is ``members[offsets[c]:offsets[c + 1]]``.
clusters = classify_vortices(found.positions, found.charges)
dipole = sorted(which[clusters.dipoles[0]].tolist())
print(f"dipoles: {which[clusters.dipoles].tolist()} (planted indices)")
assert len(clusters.dipoles) == 1 and dipole == [0, 1]
hist, edges = cluster_histogram(clusters.offsets)
print(f"clusters of 1, 2, 3 vortices: {hist.tolist()}")
assert hist.tolist() == SIZES

# %%
# The cluster of three: its barycentre and mean radius against those of the
# planted vortices.
barys = cluster_barycenters(found.positions, clusters.members, clusters.offsets)
radii = cluster_radii(found.positions, clusters.members, clusters.offsets, barys)
largest = int(np.argmax(np.diff(clusters.offsets)))
planted = VORTICES[2:5, :2]
centre = planted.mean(axis=0)
radius = np.hypot(*(planted - centre).T).mean()
print(f"barycentre {barys[largest]}, radius {radii[largest]:.3f} px")
print(f"planted:   {centre}, radius {radius:.3f} px")
assert np.abs(barys[largest] - centre).max() < POSITION_TOLERANCE
assert abs(radii[largest] - radius) < 2 * POSITION_TOLERANCE

# %%
# The figure
# ----------
# The incompressible speed under its streamlines (see
# :func:`~PhaseUtils.velocity.helmholtz_decomp`), + vortices in red, - ones in
# blue, each cluster's members joined in their colour to its barycentre, and
# dipoles joined in green; beside it the cluster-size histogram.
_, v_inc, _ = helmholtz_decomp(field)
fig, (ax, ax_hist) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
extent = (x.min(), x.max(), y.max(), y.min())
im = ax.imshow(np.hypot(*v_inc), cmap="viridis", extent=extent)
ax.streamplot(
    x, y, v_inc[0], v_inc[1], density=STREAM_DENSITY, color="w", linewidth=0.5
)
for c in range(len(clusters.offsets) - 1):
    members = clusters.members[clusters.offsets[c] : clusters.offsets[c + 1]]
    colour = PLUS if found.charges[members[0]] > 0 else MINUS
    for m in members:
        ax.plot(*np.stack([found.positions[m], barys[c]]).T, color=colour)
    ax.scatter(*found.positions[members].T, s=40, color=colour, zorder=3)
for i, j in clusters.dipoles:
    ax.plot(*found.positions[[i, j]].T, "-o", color=DIPOLE, zorder=3)
handles = [
    ax.plot([], [], "-o", color=colour, label=label)[0]
    for colour, label in ((DIPOLE, "Dipoles"), (PLUS, "Plus"), (MINUS, "Minus"))
]
ax.legend(handles=handles, loc="lower right")
ax.set_xlim(extent[:2])
ax.set_ylim(extent[2:])
ax.set_title(r"Incompressible velocity $v^{inc}$")
ax.set_xlabel("x (px)")
ax.set_ylabel("y (px)")
fig.colorbar(im, ax=ax, label=r"$|v^{inc}|$")
ax_hist.stairs(hist, edges, fill=True)
ax_hist.set_xticks(np.arange(1, len(hist) + 1))
ax_hist.set_xlabel("Size of cluster")
ax_hist.set_ylabel("Number of clusters")
ax_hist.set_title("Histogram of cluster size")
plt.show()
