"""
The kinetic energy spectrum of a vortex
=======================================

:func:`PhaseUtils.velocity.kinetic_spectrum` computes the angle-integrated
spectrum of the density-weighted velocity ``u = |psi| grad(phase)`` (Bradley
and Anderson, arXiv:1204.1103) as a Bessel transform of its auto-correlation.
Integrated over ``k`` it gives back the kinetic energy ``(1/2) integral |u|^2
d^2r`` (here per unit mass), which is checked; and
:func:`PhaseUtils.velocity.comp_incomp_spectrum` splits it into the
incompressible and compressible spectra, which add up to it. The figure shows
the single vortex's ``k^-3`` tail beyond the core. See :doc:`/math/spectra`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.velocity import comp_incomp_spectrum, kinetic_spectrum, velocity

# Grid points (square) and their spacing, px; lengths are in px.
N = 128
D = 1.0
# The beam's 1/e^2 intensity radius and the core's healing length, px; the
# vortex is off the grid points.
WAIST = 30.0
HEALING = 4.0
VORTEX = (0.3, 0.2)
# Wavenumbers, rad/px: from 0 to the Nyquist wavenumber pi / D.
K = np.linspace(0, np.pi / D, 400)
# Tolerances, measured on the CPU backend: the integral stops at pi / D, the
# disk inside the lattice's square of wavevectors, and missed 1.1e-3 of the
# energy; the incompressible and compressible spectra added up to the kinetic
# one within 1.7e-5 of its peak (float32 velocities).
ENERGY_TOLERANCE = 2e-3
SPLIT_TOLERANCE = 5e-5
# A grid's centre is at half its size.
HALF = 2
# Kinetic energy is one half of |u|^2 summed over the grid, dimensionless.
KINETIC_FACTOR = 0.5


def grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y) of an n x n grid, x along the columns."""
    y, x = np.indices((n, n), dtype=np.float64)
    return x, y


def vortex(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return a Gaussian beam with a +1 tanh-cored vortex near its centre."""
    dx, dy = x - N / HALF - VORTEX[0], y - N / HALF - VORTEX[1]
    r = np.hypot(dx, dy)
    beam = np.exp(-(r**2) / WAIST**2) * np.tanh(r / HEALING)
    return (beam * np.exp(1j * np.arctan2(dy, dx))).astype(np.complex64)


def kinetic_energy(field: np.ndarray, d: float) -> float:
    """Return (1/2) sum |u|^2 d^2, u = |field| grad(phase), in float64."""
    u = np.abs(field) * velocity(field, dx=d).astype(np.float64)
    return KINETIC_FACTOR * float((u**2).sum()) * d**2


# %%
# The spectrum and its integral
# -----------------------------
x, y = grid(N)
field = vortex(x, y)
spectrum = kinetic_spectrum(K, field, D)
ratio = np.trapezoid(spectrum, K) / kinetic_energy(field, D)
print(f"integral of E(k) dk over the kinetic energy: {ratio:.5f}")
assert abs(ratio - 1) < ENERGY_TOLERANCE

# %%
# Incompressible and compressible parts
# -------------------------------------
incompressible, compressible = comp_incomp_spectrum(K, field, D)
gap = np.abs(incompressible + compressible - spectrum).max() / spectrum.max()
print(f"largest |E_i + E_c - E| over the peak of E: {gap:.1e}")
assert gap < SPLIT_TOLERANCE

# %%
# The figure, with the ``k^-1`` and ``k^-3`` laws of Bradley and Anderson's
# Eqs. (40) and (41) for scale: the first holds between the beam's size and
# the core, which are too close here to show it, the second beyond the core.
inside = K > 0
tail = K[inside] * HEALING
fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
ax.loglog(tail, spectrum[inside], label="kinetic")
ax.loglog(tail, incompressible[inside], "--", label="incompressible")
ax.loglog(tail, compressible[inside], ":", label="compressible")
anchor = np.argmin(np.abs(tail - 2))
scale = spectrum[inside][anchor]
ax.loglog(tail, scale * (tail / tail[anchor]) ** -3.0, "k-", lw=0.5, label="$k^{-3}$")
ax.loglog(tail, scale * (tail / tail[anchor]) ** -1.0, "k--", lw=0.5, label="$k^{-1}$")
ax.set_ylim(spectrum[inside].max() * 1e-5, spectrum[inside].max() * 3)
ax.set_xlabel(r"$k \xi$")
ax.set_ylabel(r"$E(k)$")
ax.legend()
plt.show()
