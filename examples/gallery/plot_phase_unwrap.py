"""
Phase recovery from an interferogram
====================================

:func:`PhaseUtils.contrast.phase` demodulates an interferogram on the host,
finds the fringe peak by itself (:func:`PhaseUtils.contrast.im_osc`) and
unwraps the phase; :func:`PhaseUtils.contrast.contr` gives the fringe
visibility. A Gaussian beam with a quadratic phase checks the recovered phase,
then :func:`PhaseUtils.contrast.centre` and :func:`PhaseUtils.contrast.waist`
fit the beam, whose intensity is ``exp(-2 (x - mean)^2 / waist^2)``
(:func:`PhaseUtils.contrast.gauss_fit`). The small helpers
:func:`PhaseUtils.contrast.reference_amplitude`,
:func:`PhaseUtils.contrast.angle_fast` and
:func:`PhaseUtils.contrast.exp_angle_fast_scalar` are checked against numpy,
and :func:`PhaseUtils.contrast.phase_fast` is compared with ``phase``.
``im_osc`` and ``phase`` need scikit-image. See :doc:`/math/demodulation`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils import contrast

# Interferogram size, px (rows, columns).
SHAPE = (256, 256)
# The carrier's bin (row, column) in the rfft2 spectrum, outside the disk of
# radius Ny // 4 around DC that im_osc excludes.
CARRIER = (SHAPE[0] // 4, SHAPE[1] // 4)
# The beam's centre (x, y) and 1/e^2 intensity radius, px.
BEAM_CENTRE = (130.0, 120.0)
BEAM_WAIST = 50.0
# The beam's peak amplitude, the reference's and the uniform probe's,
# arbitrary units. A beam weaker than the reference makes im_osc pick the wrong
# spectral peak, so the beam is as bright as the reference.
PROBE = 1.0
REFERENCE = 1.0
FLAT_PROBE = 0.5
# The beam's phase at one waist from its centre, rad.
PHASE_AT_WAIST = 3.0
# Where phases are compared: the beam's intensity over its peak.
BRIGHT = 0.1
# Tolerances; the value measured on the CPU backend is given with each.
# Recovered phase minus the true one, rad: 5.6e-3.
PHASE_TOLERANCE = 2e-2
# Fitted centre, px: 4.3e-14 measured on the CPU (the fit is exact on a
# noise-free Gaussian); the tolerance is 4 times that, rounded up.
CENTRE_TOLERANCE = 2e-13
# Fitted waist, px: 3.5e-6.
WAIST_TOLERANCE = 2e-5
# Visibility 2ab / (a^2 + b^2) of a uniform beam: 0 (exact in float32 here).
CONTRAST_TOLERANCE = 1e-6
# angle_fast against np.angle, rad: 0.
ANGLE_TOLERANCE = 1e-6
# exp_angle_fast_scalar against the closed form: 3.6e-7 (float32 rounding).
TURN_TOLERANCE = 2e-6
# phase_fast against phase, rad, where bright: 5.6e-3.
FAST_TOLERANCE = 2e-2
# Reference intensity below and above the default floor times its maximum.
DARK = 1e-4
LIT = 4.0
# Rad per turn.
TAU = 2 * np.pi


def grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y), x along the columns, from the origin."""
    y, x = np.indices(shape, dtype=np.float64)
    return x, y


def beam(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the probe's amplitude and phase: Gaussian, quadratic phase."""
    r2 = ((x - BEAM_CENTRE[0]) ** 2 + (y - BEAM_CENTRE[1]) ** 2) / BEAM_WAIST**2
    return PROBE * np.exp(-r2), PHASE_AT_WAIST * r2


def interferogram(
    amplitude: np.ndarray, phi: np.ndarray, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Return |a exp(-i k_c.r) + E|^2 as float32, the carrier on the bin CARRIER."""
    kx = TAU * CARRIER[1] / SHAPE[1]
    ky = TAU * CARRIER[0] / SHAPE[0]
    reference = REFERENCE * np.exp(-1j * (kx * x + ky * y))
    return (np.abs(reference + amplitude * np.exp(1j * phi)) ** 2).astype(np.float32)


def centred(phi: np.ndarray) -> np.ndarray:
    """Return phi minus its value at the image centre."""
    return phi - phi[SHAPE[0] // 2, SHAPE[1] // 2]


# %%
# Phase of a Gaussian beam
# ------------------------
# The unwrapped phase equals ``3 (r / w)^2`` up to a constant, set to zero at
# the image centre on both sides, where the beam is bright.
x, y = grid(SHAPE)
amplitude, truth = beam(x, y)
im = interferogram(amplitude, truth, x, y)
recovered = contrast.phase(im)
bright = amplitude > np.sqrt(BRIGHT) * PROBE
error = np.abs(centred(recovered) - centred(truth))[bright].max()
print(f"phase: largest error where bright {error:.2e} rad")
assert error < PHASE_TOLERANCE

# %%
# Centre and waist
# ----------------
# ``centre`` and ``waist`` fit the beam intensity's profiles, whose Gaussian is
# ``exp(-2 (x - mean)^2 / waist^2)``: the mean is the centre, the waist the
# 1/e^2 radius.
intensity = (amplitude**2).astype(np.float32)
found = contrast.centre(intensity, truncate=False)
widths = contrast.waist(intensity)
centre_error = np.abs(np.subtract(found, BEAM_CENTRE)).max()
waist_error = np.abs(np.subtract(widths, BEAM_WAIST)).max()
print(f"centre {found}, waist {widths}")
print(f"errors: centre {centre_error:.2e} px, waist {waist_error:.2e} px")
assert centre_error < CENTRE_TOLERANCE
assert waist_error < WAIST_TOLERANCE

# %%
# Contrast
# --------
# Two uniform beams of amplitudes a = 1 and b = 0.5 have the visibility
# ``2 a b / (a^2 + b^2) = 0.8``, away from the borders.
flat = interferogram(np.full(SHAPE, FLAT_PROBE), np.zeros(SHAPE), x, y)
visibility = contrast.contr(flat)
core = (slice(SHAPE[0] // 4, 3 * SHAPE[0] // 4),) * 2
expected = 2 * REFERENCE * FLAT_PROBE / (REFERENCE**2 + FLAT_PROBE**2)
contrast_error = np.abs(visibility[core] - expected).max()
print(f"contr: error {contrast_error:.2e} on {expected}")
assert contrast_error < CONTRAST_TOLERANCE

# %%
# The reference amplitude and the phase helpers
# ---------------------------------------------
# ``reference_amplitude`` is ``sqrt(I_ref)`` where ``I_ref`` exceeds the floor
# times its maximum amplitude and 1 elsewhere: exact. ``angle_fast`` is
# ``np.angle`` in float32 and ``exp_angle_fast_scalar(x, y)`` is
# ``x exp(-i angle(y))``.
rng = np.random.default_rng(0)
i_ref = np.where(rng.random(SHAPE) < 0.5, LIT, DARK).astype(np.float32)
a_ref = np.asarray(contrast.reference_amplitude(i_ref))
assert np.array_equal(a_ref, np.where(i_ref == LIT, np.sqrt(i_ref), 1))

z = (rng.normal(size=SHAPE) + 1j * rng.normal(size=SHAPE)).astype(np.complex64)
angle_error = np.abs(np.asarray(contrast.angle_fast(z)) - np.angle(z)).max()
value = 0.3 - 0.4j
turned = contrast.exp_angle_fast_scalar(z.copy(), value)
turn_error = np.abs(turned - z * np.exp(-1j * np.angle(value))).max()
print(f"angle_fast {angle_error:.2e} rad, exp_angle_fast_scalar {turn_error:.2e}")
assert angle_error < ANGLE_TOLERANCE
assert turn_error < TURN_TOLERANCE

# %%
# ``phase_fast`` returns the wrapped phase at full resolution; unwrapping it
# agrees with ``phase`` where the beam is bright, up to a constant.
from skimage.restoration import unwrap_phase

fast = unwrap_phase(np.asarray(contrast.phase_fast(im)))
fast_error = np.abs(centred(fast) - centred(recovered))[bright].max()
print(f"phase_fast against phase: {fast_error:.2e} rad")
assert fast_error < FAST_TOLERANCE

# %%
# The figure: the recovered phase and its profile through the beam's centre.
row = int(BEAM_CENTRE[1])
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
shown = ax[0].imshow(centred(recovered), cmap="twilight_shifted")
fig.colorbar(shown, ax=ax[0], label="phase (rad)")
ax[0].set_title("contrast.phase")
ax[1].plot(x[row], centred(recovered)[row], label="phase")
ax[1].plot(x[row], centred(truth)[row], "--", label=r"$3 (r/w)^2$")
ax[1].set_xlabel("x (px)")
ax[1].set_ylabel("phase (rad)")
ax[1].legend()
plt.show()
