"""
Compressible and incompressible flows
=====================================

:func:`PhaseUtils.velocity.helmholtz_decomp` splits the density-weighted
velocity ``|psi| grad(phase)`` into a curl-free (compressible) part and a
divergence-free (incompressible) part, mode by mode in Fourier space. Three
fields with a known answer: a uniform flow, all of it incompressible (the
``k = 0`` mode is put there); a phase modulation ``eps sin(q x)``, all of it
compressible; and a vortex, almost all of it incompressible.
:func:`PhaseUtils.velocity.energy_spectrum` then sums each part's power over
rings of ``|k|``, which add up to :func:`PhaseUtils.velocity.energy`.
See :doc:`/math/velocity`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.velocity import energy, energy_spectrum, helmholtz_decomp

# Grid points (square), px; lengths are in px.
N = 128
# The uniform flow's and the modulation's wavevectors, in waves across the
# grid: integers, so that both are periodic on it.
FLOW_WAVES = 5
MODULATION_WAVES = 4
# The modulation's amplitude, rad.
EPS = 0.5
# The vortex's beam 1/e^2 intensity radius and core healing length, px; its
# position is off the grid points.
WAIST = 30.0
HEALING = 3.0
VORTEX = (0.3, 0.2)
# Tolerances, measured on the CPU backend (float32): the uniform flow's error
# 2.1e-7 rad/px; the modulation's incompressible part 1.5e-4 of its largest
# flow (np.gradient's one-sided edges are not periodic); the rings' sum 6.7e-8
# of the energy.
UNIFORM_TOLERANCE = 1e-6
MODULATION_TOLERANCE = 5e-4
PARSEVAL_TOLERANCE = 1e-6
# The vortex's compressible / incompressible energy: a point vortex's azimuthal
# flow 1/r has zero divergence, so its compressible energy vanishes; the
# density-weighted core leaves a small residue, measured 3.08e-3.
COMP_FRACTION_TOLERANCE = 1e-2
# Rad per turn.
TAU = 2 * np.pi
# A grid's centre is at half its size.
HALF = 2


def grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y) of an n x n grid, x along the columns."""
    y, x = np.indices((n, n), dtype=np.float64)
    return x, y


def wavenumber(waves: int) -> float:
    """Return the wavenumber, rad/px, of `waves` periods across the grid."""
    return TAU * waves / N


def vortex(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return a Gaussian beam with a +1 tanh-cored vortex near its centre."""
    dx, dy = x - N / HALF - VORTEX[0], y - N / HALF - VORTEX[1]
    r = np.hypot(dx, dy)
    beam = np.exp(-(r**2) / WAIST**2) * np.tanh(r / HEALING)
    return (beam * np.exp(1j * np.arctan2(dy, dx))).astype(np.complex64)


x, y = grid(N)

# %%
# A uniform flow
# --------------
k0 = wavenumber(FLOW_WAVES)
_, v_inc, v_comp = helmholtz_decomp(np.exp(1j * k0 * x).astype(np.complex64))
error = max(np.abs(v_inc[0] - k0).max(), np.abs(v_inc[1]).max(), np.abs(v_comp).max())
print(
    f"uniform flow: v_inc = ({v_inc[0].mean():.6f}, {v_inc[1].mean():.1e}), "
    f"k0 = {k0:.6f}; largest error {error:.1e}"
)
assert error < UNIFORM_TOLERANCE

# %%
# A phase modulation
# ------------------
# The velocity ``eps q cos(q x)`` is a gradient: its curl is 0.
q = wavenumber(MODULATION_WAVES)
velo, v_inc, v_comp = helmholtz_decomp(
    np.exp(1j * EPS * np.sin(q * x)).astype(np.complex64)
)
left = np.abs(v_inc).max() / np.abs(velo).max()
print(f"modulation: largest |v_inc| over largest |v| = {left:.1e}")
assert left < MODULATION_TOLERANCE

# %%
# A vortex
# --------
# Its flow circulates round the core; the beam's envelope leaves a small
# compressible part.
field = vortex(x, y)
velo, v_inc, v_comp = helmholtz_decomp(field)
e_comp, e_inc = energy(v_comp, v_inc)
s_comp, s_inc = energy_spectrum(v_comp, v_inc)
print(f"vortex: compressible / incompressible energy = {e_comp / e_inc:.2e}")
assert e_comp / e_inc < COMP_FRACTION_TOLERANCE
for name, rings, total in (("comp", s_comp, e_comp), ("inc", s_inc, e_inc)):
    print(f"sum of the {name} rings / energy - 1 = {rings.sum() / total - 1:.1e}")
    assert abs(rings.sum() / total - 1) < PARSEVAL_TOLERANCE

# %%
# The figure: the incompressible flow's streamlines over its modulus, and the
# two energy spectra.
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
speed = np.hypot(v_inc[0], v_inc[1])
shown = ax[0].imshow(speed, cmap="viridis")
ax[0].streamplot(x, y, v_inc[0], v_inc[1], density=1.5, color="w", linewidth=0.5)
ax[0].set_title("incompressible flow")
fig.colorbar(shown, ax=ax[0], label=r"$|u^{inc}|$ (rad/px)")
rings = np.arange(len(s_inc))
ax[1].loglog(rings[1:], s_inc[1:], label="incompressible")
ax[1].loglog(rings[1:], s_comp[1:], label="compressible")
ax[1].set_xlabel(r"$|k|$ (rings of $2\pi/N$)")
ax[1].set_ylabel("energy per ring")
ax[1].legend()
plt.show()
