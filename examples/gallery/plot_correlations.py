"""
Correlations, radial profiles and drag
======================================

:func:`PhaseUtils.velocity.auto_correlate` and
:func:`PhaseUtils.velocity.cross_correlate` return the linear correlation
``C(r) = integral of conj(psi(x)) phi(x + r) d^2x``, of shape
``(2 ny - 1, 2 nx - 1)`` with the zero lag at ``(ny - 1, nx - 1)``.
:func:`PhaseUtils.velocity.az_avg` and :func:`PhaseUtils.velocity.az_sum`
reduce an image to a radial profile, :func:`PhaseUtils.velocity.ck` measures
the sign correlation of the nearest vortices, and
:func:`PhaseUtils.velocity.drag_force` the force of a flow on an obstacle.
Each result is checked against a closed form.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.velocity import (
    auto_correlate,
    az_avg,
    az_sum,
    ck,
    cross_correlate,
    drag_force,
)

# Grid points per side and pixel size, pixel units.
N = 128
D = 1.0
# 1/e radius of the correlated Gaussian, px.
WIDTH = 8.0
# Tolerance on C(r) / C(0) along the zero-lag row: 4 times the 9.9e-8 measured
# (float32 FFT; these functions have no Metal path, so CPU only).
CORRELATION_TOLERANCE = 4e-7
# Tolerance on C(0) over the closed form pi WIDTH^2 / 2, relative: 4 times the
# 6.0e-8 measured (float32 FFT, CPU).
PEAK_TOLERANCE = 3e-7
# Integer shift (x, y) of the second field, px.
SHIFT = (5, -3)
# Tolerance on the mean of az_avg(r) - ring index, px: the bin is the rounded
# distance, so the largest error is bounded by 0.5 (measured 0.49, a bound and
# not a tolerance), and the mean error, measured 0.042, by 4 times that.
RING_TOLERANCE = 0.5
RING_MEAN_TOLERANCE = 0.2
# Lattice of vortices: points per side and spacing, px.
LATTICE = 8
SPACING = 10.0
# Tolerance on the az_sum total, relative: float64 sums, measured 0.0 (4 times
# 0 is no tolerance, so 1e-12, about 4500 float64 epsilons, is kept).
SUM_TOLERANCE = 1e-12
# Tolerance on C_k of the checkerboard, fraction: the count is exact.
CK_TOLERANCE = 1e-12
# Slope of the intensity ramp I = ALPHA x, 1/px.
ALPHA = 0.01
# Height, a.u., and 1/e radius, px, of the Gaussian obstacle.
U0 = 1.0
OBSTACLE_RADIUS = 6.0
# Relative tolerance on the drag force: the by-parts sum is exact for the ramp;
# measured on the CPU backend: 0.0 (float64 rounding).
DRAG_TOLERANCE = 1e-10
# Modulus of the checkerboard's two sublattices.
SUBLATTICES = 2
# Columns of the vortex array: x, y and charge.
VORTEX_COLUMNS = 3
# Nearest neighbours of a site along one axis, away from the edges.
AXIS_DEGREE = 2


def gaussian(shape: tuple[int, int], center: tuple[float, float], w: float):
    """Return exp(-r^2 / w^2) around center (x, y), float64."""
    y, x = np.indices(shape, dtype=np.float64)
    return np.exp(-((x - center[0]) ** 2 + (y - center[1]) ** 2) / w**2)


def checkerboard(n: int, spacing: float) -> np.ndarray:
    """Return the (n * n, 3) vortices (x, y, charge) of a square lattice."""
    j, i = np.meshgrid(np.arange(n), np.arange(n))
    charge = np.where((i + j) % SUBLATTICES == 0, 1.0, -1.0)
    return np.stack([j * spacing, i * spacing, charge], axis=-1).reshape(
        -1, VORTEX_COLUMNS
    )


def lattice_degree(n: int) -> np.ndarray:
    """Return the number of nearest neighbours (at one spacing) of each site."""
    per_axis = np.minimum(np.minimum(np.arange(n), np.arange(n)[::-1]) + 1, AXIS_DEGREE)
    return np.add.outer(per_axis, per_axis)


# %%
# Auto-correlation of a Gaussian
# ------------------------------
# For ``g = exp(-r^2 / w^2)`` the integral of two shifted Gaussians gives
# ``C(r) = (pi w^2 / 2) exp(-r^2 / (2 w^2))``; it is compared along the zero-lag
# row, relative to ``C(0)``.
center = (N / 2, N / 2)
g = gaussian((N, N), center, WIDTH)
corr = auto_correlate(g.astype(np.float32), D)
assert corr.shape == (2 * N - 1, 2 * N - 1)
row = corr[N - 1] / corr[N - 1, N - 1]
lag = np.arange(-(N - 1), N) * D
closed = np.exp(-(lag**2) / (2 * WIDTH**2))
error = np.abs(row - closed).max()
peak_closed = np.pi * WIDTH**2 / 2
print(f"C(0) = {corr[N - 1, N - 1]:.4f}, closed form {peak_closed:.4f}")
assert abs(corr[N - 1, N - 1] / peak_closed - 1) < PEAK_TOLERANCE
print(f"auto-correlation: largest error of C / C(0) {error:.1e}")
assert error < CORRELATION_TOLERANCE

# %%
# Cross-correlation peaks at the shift
# ------------------------------------
# ``C(r)`` of ``g`` with itself moved by ``(sx, sy)`` peaks at the lag
# ``(sx, sy)``; the lag of index ``(i, j)`` is ``(j - nx + 1, i - ny + 1)``.
moved = np.roll(g, (SHIFT[1], SHIFT[0]), axis=(0, 1))
cross = cross_correlate(g.astype(np.float32), moved.astype(np.float32), D)
i, j = np.unravel_index(np.argmax(cross), cross.shape)
peak = (int(j) - N + 1, int(i) - N + 1)
print(f"cross-correlation peak at lag {peak} px, shift {SHIFT} px")
assert peak == SHIFT

# %%
# Radial profiles
# ---------------
# Bin ``n`` holds the pixels whose distance to the centre rounds to ``n``: the
# mean of the distance over it is ``n`` within 0.5, and the sum over all
# bins is the image's sum.
y, x = np.indices((N, N), dtype=np.float64)
radius = np.hypot(x - N // 2, y - N // 2)
profile = az_avg(radius, (N // 2, N // 2))
rings = np.arange(len(profile))
ring_error = np.abs(profile - rings).max()
print(f"az_avg of r: largest |mean - ring| {ring_error:.2f} px")
assert ring_error <= RING_TOLERANCE
assert np.abs(profile - rings).mean() < RING_MEAN_TOLERANCE
total = az_sum(g, (N // 2, N // 2)).sum()
print(f"az_sum total {total:.6f}, image sum {g.sum():.6f}")
assert abs(total - g.sum()) < SUM_TOLERANCE * g.sum()

# %%
# Sign correlation of a vortex lattice
# ------------------------------------
# On a checkerboard of charges every neighbour at one spacing has the other
# sign, so ``C_1 = 0``. The ``4`` nearest neighbours of a site are its
# ``min(degree, 4)`` opposite neighbours (``4`` inside, ``3`` on an edge, ``2``
# in a corner) and, for the rest, diagonal or farther sites, which have the
# same sign: no tie between signs, so the count is exact and
# ``C_4 = (64 * 4 - sum min(degree, 4)) / (64 * 4) = 1 / 8``.
vortices = checkerboard(LATTICE, SPACING)
degree = lattice_degree(LATTICE)
expected_4 = 1 - np.minimum(degree, 4).sum() / (4 * LATTICE**2)
for k, expected in ((1, 0.0), (4, expected_4)):
    value = ck(vortices, k)
    print(f"C_{k} = {value:.4f}, closed form {expected:.4f}")
    assert abs(value - expected) < CK_TOLERANCE

# %%
# Drag on an obstacle
# -------------------
# For an intensity ramp ``I = alpha x`` and a Gaussian obstacle ``U`` of height
# ``U0`` and radius ``b``, integrating by parts gives
# ``F_x = -sum I dU/dx = alpha sum U = alpha pi b^2 U0`` and ``F_y = 0``.
intensity = ALPHA * (x - N // 2)
obstacle = U0 * gaussian((N, N), (N // 2, N // 2), OBSTACLE_RADIUS)
force = drag_force(intensity, obstacle)
closed_fx = ALPHA * np.pi * OBSTACLE_RADIUS**2 * U0
drag_error = abs(force[0] - closed_fx) / closed_fx
print(f"drag F = ({force[0]:.5f}, {force[1]:.1e}), closed form ({closed_fx:.5f}, 0)")
print(f"drag: relative error on F_x {drag_error:.1e}")
assert drag_error < DRAG_TOLERANCE
assert abs(force[1]) < DRAG_TOLERANCE * closed_fx

# %%
# Figure
# ------
# Left, ``C(r) / C(0)`` against its closed form; right, the ramp ``I`` with the
# obstacle's contour.
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
ax0.plot(lag, row, label="auto_correlate")
ax0.plot(lag, closed, "--", label=r"$\exp(-r^2 / 2w^2)$")
ax0.set(xlim=(-40, 40), xlabel="lag (px)", ylabel="C(r) / C(0)")
ax0.legend()
image = ax1.imshow(intensity, cmap="viridis")
ax1.contour(obstacle, levels=[U0 / np.e], colors="white")
ax1.set(title=f"drag Fx = {force[0]:.4f}")
fig.colorbar(image, ax=ax1, label="I")
plt.show()
