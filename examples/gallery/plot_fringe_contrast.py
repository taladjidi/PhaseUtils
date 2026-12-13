"""
Fringe contrast
===============

:func:`PhaseUtils.contrast.contr_fast` divides twice the demodulated field's
modulus by the interferogram's low-pass part. For a reference of amplitude
``a`` and a probe of amplitude ``b`` this is the fringe visibility
``2 a b / (a^2 + b^2)``, checked here on uniform beams and on a Gaussian probe.
See :doc:`/math/demodulation`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils import contrast

# Interferogram size, px (rows, columns).
SHAPE = (256, 256)
# The carrier's bin (row, column) in the rfft2 spectrum: im_osc_fast's default
# for this shape, (Ny // 4, Nx // 4) (PhaseUtils/contrast.py).
CARRIER = (SHAPE[0] // 4, SHAPE[1] // 4)
# The reference's amplitude and the uniform probe's, arbitrary units.
REFERENCE = 1.0
PROBE = 0.5
# The Gaussian probe's peak amplitude and 1/e^2 intensity radius, px.
PEAK = 1.0
WAIST = 40.0
# Where the Gaussian probe is compared: its amplitude over its peak.
BRIGHT = 0.1
# Tolerances on the visibility: the CPU backend measured 0 on uniform beams
# and 4.9e-7 on the Gaussian probe (float32, whose epsilon is 1.2e-7).
UNIFORM_TOLERANCE = 1e-6
GAUSSIAN_TOLERANCE = 5e-6
# Rad per turn.
TAU = 2 * np.pi
# A grid's centre is at half its size.
HALF = 2
# The cross term of |a + b|^2 is twice the product of the amplitudes.
CROSS_TERM = 2


def grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y), x along the columns, from the centre."""
    y, x = np.indices(shape, dtype=np.float64)
    return x - shape[1] // HALF, y - shape[0] // HALF


def interferogram(probe: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return |a exp(-i k_c.r) + E|^2, the carrier k_c on the bin CARRIER."""
    kx = TAU * CARRIER[1] / SHAPE[1]
    ky = TAU * CARRIER[0] / SHAPE[0]
    reference = REFERENCE * np.exp(-1j * (kx * x + ky * y))
    return (np.abs(reference + probe) ** 2).astype(np.float32)


def visibility(a, b):
    """Return the visibility 2 a b / (a^2 + b^2) of two beams' fringes."""
    return CROSS_TERM * a * b / (a**2 + b**2)


# %%
# Uniform beams
# -------------
# The visibility is the same at every pixel.
x, y = grid(SHAPE)
uniform = contrast.contr_fast(interferogram(np.full(SHAPE, PROBE), x, y))
expected = visibility(REFERENCE, PROBE)
print(f"contr_fast: {uniform.min():.6f} to {uniform.max():.6f}, expected {expected}")
assert np.abs(uniform - expected).max() < UNIFORM_TOLERANCE

# %%
# A Gaussian probe
# ----------------
# The visibility follows the probe's amplitude: it peaks where the two beams
# are equally bright.
b = PEAK * np.exp(-(x**2 + y**2) / WAIST**2)
gaussian = contrast.contr_fast(interferogram(b, x, y))
bright = b > BRIGHT * PEAK
error = np.abs(gaussian - visibility(REFERENCE, b))[bright].max()
print(f"largest visibility error where the probe is bright: {error:.2e}")
assert error < GAUSSIAN_TOLERANCE

# %%
# The figure: the measured visibility and its closed form across the beam.
row = SHAPE[0] // 2
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
shown = ax[0].imshow(gaussian, cmap="viridis", vmin=0, vmax=1)
fig.colorbar(shown, ax=ax[0], label="visibility")
ax[0].set_title("contr_fast")
ax[1].plot(x[row], gaussian[row], label="contr_fast")
ax[1].plot(x[row], visibility(REFERENCE, b[row]), "--", label=r"$2ab/(a^2+b^2)$")
ax[1].set_xlabel("x (px)")
ax[1].set_ylabel("visibility")
ax[1].legend()
plt.show()
