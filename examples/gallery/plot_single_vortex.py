"""
A single vortex
===============

:func:`PhaseUtils.vortices.detect_vortices` finds a vortex where the phase
winds round a plaquette of four neighbouring points, and places it at the zero
of the field's bilinear interpolant there. A field linear in ``x`` and ``y``
is its own bilinear interpolant, so its vortex is found exactly where it is,
between the grid points; a vortex with a core in a beam is found within a
fraction of a pixel. See :doc:`/math/vortex_detection`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.vortices import detect_vortices

# Grid points (rows, columns) and their spacing, um.
SHAPE = (128, 128)
DX = 2.0
# The vortex, um from the grid's centre: off the grid points on purpose.
VORTEX = (13.3, -7.9)
# The beam's 1/e^2 intensity radius and the vortex core's healing length, um.
WAIST = 80.0
HEALING = 4.0
# detect_vortices' mask box half-side, um: a few healing lengths.
SMOOTHING = 3 * HEALING
# Tolerances on the position, um. The field is complex64: its corners carry
# float32 round-off, 6e-8 of their size (about DX), and the CPU backend put the
# linear field's vortex 8.9e-9 um off. The cored vortex's interpolant is not
# exact: the CPU backend put it 0.007 um off.
EXACT = 1e-6
CORED = 0.02
# A grid's centre is at half its size.
HALF = 2


def grid(shape: tuple[int, int], dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates (x, y) in um, x along the columns, 0 at the centre."""
    y, x = np.indices(shape, dtype=np.float64)
    return (x - shape[1] // HALF) * dx, (y - shape[0] // HALF) * dx


def origin(shape: tuple[int, int], dx: float) -> tuple[float, float]:
    """Return (x, y) of the point (row 0, column 0), as grid places it."""
    return (-(shape[1] // HALF) * dx, -(shape[0] // HALF) * dx)


def linear_vortex(x: np.ndarray, y: np.ndarray, charge: int) -> np.ndarray:
    """Return (x - x0) + i charge (y - y0): a zero of winding `charge` (+-1)."""
    return ((x - VORTEX[0]) + 1j * charge * (y - VORTEX[1])).astype(np.complex64)


def cored_vortex(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return a Gaussian beam carrying a +1 vortex of tanh core at VORTEX."""
    dx, dy = x - VORTEX[0], y - VORTEX[1]
    core = np.tanh(np.hypot(dx, dy) / HEALING) * np.exp(1j * np.arctan2(dy, dx))
    return (np.exp(-(x**2 + y**2) / WAIST**2) * core).astype(np.complex64)


x, y = grid(SHAPE, DX)
corner = origin(SHAPE, DX)

# %%
# The linear field
# ----------------
# ``floor=0`` keeps every winding: the linear field is dark at its zero and
# bright far from it, so a mask relative to the mean would drop it.
for charge in (+1, -1):
    found = detect_vortices(
        linear_vortex(x, y, charge), floor=0, spacing=(DX, DX), origin=corner
    )
    print(f"charge {charge:+d}: found {found.charges}, at {found.positions} um")
    assert found.charges.tolist() == [charge]
    assert np.abs(found.positions[0] - VORTEX).max() < EXACT

# %%
# A vortex in a beam
# ------------------
# The default ``floor=0.1`` keeps the windings where the beam is bright: the
# dark edges of the image hold none here, but a noisy one would.
field = cored_vortex(x, y)
found = detect_vortices(field, smoothing=SMOOTHING, spacing=(DX, DX), origin=corner)
offset = np.abs(found.positions[0] - VORTEX).max()
print(f"cored vortex: charges {found.charges}, {offset:.3f} um off")
assert found.charges.tolist() == [1]
assert offset < CORED

# %%
# The figure: the phase, and the vortex found on it.
extent = (x.min(), x.max(), y.max(), y.min())
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
shown = ax.imshow(np.angle(field), cmap="twilight", extent=extent)
ax.plot(*found.positions.T, "w+", markersize=12, label="detect_vortices")
ax.set_xlabel("x (um)")
ax.set_ylabel("y (um)")
ax.legend()
fig.colorbar(shown, ax=ax, label="phase (rad)")
plt.show()
