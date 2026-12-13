"""
Turbulence of two colliding fluids of light
===========================================

The field is one realization of the exit plane at ``tau = 200``, simulated by
the NLSE example
https://github.com/taladjidi/NLSE/blob/125d40470e2e5edbefea21dd6bca45a9025095a8/examples/colliding_fluids_turbulence.py
which redoes Baker-Rasooli et al., Phys. Rev. A 108, 063512 (2023),
https://arxiv.org/abs/2211.08441: two halves of a beam streaming against each
other in a hot rubidium vapour break up into a turbulent fluid of vortices.
The camera view is 1.2 mm wide, 308 x 308 points, 3.9 um apart. Lengths are
in metres, the figures in mm.

:func:`PhaseUtils.vortices.detect_vortices` finds the vortices, checked
against NLSE's own; :func:`PhaseUtils.vortices.classify_vortices` sorts them
into dipoles, clusters and free vortices; and
:func:`PhaseUtils.velocity.comp_incomp_spectrum` gives the incompressible and
compressible kinetic spectra. The incompressible one steepens towards the
``k^-3`` law of the vortex cores above ``1 / xi_out``; its fitted slope is
printed.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.velocity import comp_incomp_spectrum, kinetic_spectrum
from PhaseUtils.vortices import classify_vortices, detect_vortices

# Field of the exit plane at tau = 200, from NLSE's colliding_fluids_turbulence
# example: density rho (in the input's peak intensity), phase, pixel
# dx (m), healing length xi_out (m), position of pixel 0 on both axes
# (m), and NLSE's own vortices.
DATA = "data/colliding_fluids_tau200.npz"
# Detection, from the NLSE page's SMOOTHING (in healing lengths) and FLOOR (of
# the mean intensity).
SMOOTHING_HEALINGS = 2.0
FLOOR = 0.1
# Matching tolerance, m: 10x the largest distance from a vortex found to its
# NLSE twin of the same charge (measured: 8.05e-13 m, float32 round-off).
MATCH_TOLERANCE = 8.1e-12
# Counts of vortices found and in NLSE differ by at most this (measured: 316
# found vs 317; the NLSE mask averages over its 4 mm grid, this one over the
# view).
COUNT_TOLERANCE = 1
# Exponent of the NLSE page's view window np.hanning(n)**EXPONENT, which closes
# the crop's edges.
WINDOW_EXPONENT = 0.25
# Wavenumbers: number of points, log-spaced from one wave per view to Nyquist.
N_WAVENUMBERS = 100
# Incompressible + compressible against the kinetic spectrum, over its peak
# (measured on the CPU backend: 1.35e-2 with no window, 1.33e-2 with
# hanning**0.25, 4.5e-3 with hanning**1; the gap sits at the lowest K,
# ~8.7e3 rad/m, the view's scale). The tolerance is 1.5x the measured 1.3e-2.
SPLIT_TOLERANCE = 2e-2
# Band of the k^-3 fit and guide, in 1/xi_out: 10/xi_out = 7.6e5 rad/m, under
# the Nyquist pi/dx = 8.0e5 rad/m. Measured slopes: -0.82 over [1, 3], -2.05
# over [1, 10], -2.61 over [2, 10].
SLOPE_BAND = (2, 10)
# Unit conversion, m per mm; marker size, pt^2; marker colour by charge.
MM = 1e-3
MARKER = 12
CHARGE_COLORS = {1: "tab:red", -1: "tab:blue"}
# A pixel's edge is half a step from its centre.
HALF = 2


def load() -> dict:
    """Return the data file's arrays by key."""
    with np.load(DATA) as f:
        return {key: f[key] for key in f.files}


def match_distance(found: np.ndarray, charges: np.ndarray, ref: dict) -> float:
    """Return the largest distance, m, from a vortex to the nearest NLSE one of its charge."""
    worst = 0.0
    for sign in CHARGE_COLORS:
        mine = found[charges == sign]
        theirs = ref["positions"][ref["charges"] == sign]
        gap = np.linalg.norm(mine[:, None] - theirs[None], axis=-1).min(axis=1)
        worst = max(worst, float(gap.max()))
    return worst


def class_counts(dipoles, offsets) -> dict:
    """Return the number of dipoles, clusters of 2 or more, and free vortices."""
    sizes = np.diff(offsets)
    return {
        "dipoles": len(dipoles),
        "clusters": int((sizes > 1).sum()),
        "free": int((sizes == 1).sum()),
    }


def extent_mm(n: int, d: float, origin: float) -> list:
    """Return imshow's extent, mm, of an n x n grid."""
    lo, hi = (origin - d / HALF) / MM, (origin + (n - 1) * d + d / HALF) / MM
    return [lo, hi, hi, lo]


def mark(ax, positions: np.ndarray, charges: np.ndarray, clusters) -> None:
    """Mark the vortices by charge (colour) and class (shape) on ax, in mm."""
    sizes = np.diff(clusters.offsets)
    free = clusters.members[clusters.offsets[:-1][sizes == 1]]
    dipole = clusters.dipoles.ravel()
    classes = {
        "dipole": (dipole, "o"),
        "cluster": (np.setdiff1d(clusters.members, free), "s"),
        "free": (free, "^"),
    }
    for name, (idx, shape) in classes.items():
        for sign, color in CHARGE_COLORS.items():
            sel = idx[charges[idx] == sign]
            ax.scatter(
                *(positions[sel].T / MM),
                s=MARKER,
                marker=shape,
                facecolors="none",
                edgecolors=color,
                label=f"{name} {'+' if sign > 0 else '-'}",
            )


# %%
# The field and its vortices
# --------------------------
ref = load()
dx, xi, origin = float(ref["dx"]), float(ref["xi_out"]), float(ref["origin"])
n = ref["rho"].shape[0]
field = (np.sqrt(ref["rho"]) * np.exp(1j * ref["phase"])).astype(np.complex64)
found = detect_vortices(
    field,
    smoothing=SMOOTHING_HEALINGS * xi,
    floor=FLOOR,
    spacing=(dx, dx),
    origin=(origin, origin),
)
positions, charges = found.positions, found.charges
distance = match_distance(positions, charges, ref)
print(f"{len(charges)} vortices found, {len(ref['charges'])} in NLSE")
print(f"largest distance to an NLSE vortex of the same charge: {distance:.2e} m")
assert abs(len(charges) - len(ref["charges"])) <= COUNT_TOLERANCE
assert distance <= MATCH_TOLERANCE

# %%
# Dipoles, clusters and free vortices
# -----------------------------------
clusters = classify_vortices(positions, charges)
counts = class_counts(clusters.dipoles, clusters.offsets)
print(f"vortices per class: {counts}")
box = extent_mm(n, dx, origin)
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharey=True)
shown = axes[0].imshow(ref["rho"], extent=box, cmap="gray")
fig.colorbar(shown, ax=axes[0], label=r"$\rho / I_0$")
mark(axes[0], positions, charges, clusters)
axes[0].legend(fontsize="x-small", ncols=3, loc="upper center")
shown = axes[1].imshow(
    ref["phase"], extent=box, cmap="twilight", vmin=-np.pi, vmax=np.pi
)
fig.colorbar(shown, ax=axes[1], label="phase (rad)")
for ax in axes:
    ax.set_xlabel("x (mm)")
axes[0].set_ylabel("y (mm)")
plt.show()

# %%
# Kinetic spectra
# ---------------
window = np.hanning(n) ** WINDOW_EXPONENT
viewed = field * np.outer(window, window).astype(np.float32)
K = np.geomspace(2 * np.pi / (n * dx), np.pi / dx, N_WAVENUMBERS)
total = kinetic_spectrum(K, viewed, dx)
incompressible, compressible = comp_incomp_spectrum(K, viewed, dx)
gap = np.abs(incompressible + compressible - total).max() / total.max()
print(f"largest |E_i + E_c - E| over the peak of E: {gap:.1e}")
assert gap < SPLIT_TOLERANCE

# %%
# Both spectra. The incompressible one steepens towards the cores' ``k^-3``
# above ``1 / xi_out``: the slope fitted over ``SLOPE_BAND`` is printed, and
# the ``k^-3`` guide is drawn over that band only.
healing_k = 1 / xi
band = (K >= SLOPE_BAND[0] * healing_k) & (K <= SLOPE_BAND[1] * healing_k)
slope = np.polyfit(np.log(K[band]), np.log(incompressible[band]), 1)[0]
print(
    f"incompressible slope over [{SLOPE_BAND[0]}, {SLOPE_BAND[1]}]/xi_out: {slope:.2f}"
)
anchor = np.argmax(band)
guide = incompressible[anchor] * (K[band] / K[anchor]) ** -3.0
fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
ax.loglog(K, incompressible, label="incompressible")
ax.loglog(K, compressible, label="compressible")
ax.loglog(K[band], guide, "k--", lw=0.8, label="$k^{-3}$")
ax.axvline(healing_k, color="gray", lw=0.8, label=r"$1/\xi_{out}$")
ax.set_xlabel("k (rad/m)")
ax.set_ylabel("E(k)")
ax.legend()
plt.show()
