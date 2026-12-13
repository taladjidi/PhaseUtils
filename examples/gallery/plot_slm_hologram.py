"""
Phase and amplitude on a phase-only SLM
=======================================

A spatial light modulator that only shifts the phase can still carry an
amplitude: :func:`PhaseUtils.SLM.phase_amplitude` implements Bolduc et al.,
`Opt. Lett. 38, 3546 (2013) <https://doi.org/10.1364/OL.38.003546>`_, which
writes ``amp`` and ``phase`` into the first diffraction order of a blazed
grating. This example checks its building blocks against closed forms, with
:func:`PhaseUtils.SLM.inv_sinc`, :func:`PhaseUtils.SLM.grating` and
:func:`PhaseUtils.SLM.phase_only`, then recovers the first order of a Gaussian
carrying a charge-1 vortex by Fourier filtering.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.SLM import grating, inv_sinc, phase_amplitude, phase_only

# Pattern size, px (rows = columns).
SIZE = 256
# Grating angle, deg: 90 puts the fringes along the columns.
THETA = 90
# Grating period, px.
PITCH = 8
# Pixel value of a 2 pi dephasing.
CAL_VALUE = 255
# Waist of the Gaussian amplitude, px.
WAIST = 40.0
# Samples of y for the inverse sinc.
N_SINC = 101
# Tolerance on sinc(inv_sinc(y)) - y (table lookup): measured on the CPU backend:
# 7.0e-8.
SINC_TOLERANCE = 2e-7
# Tolerance on the float32 grating, from cos(90 deg) ~ 6e-17: measured on the
# CPU backend: 2e-15.
GRATING_TOLERANCE = 1e-6
# Grating period of the first-order check, px. The pixelation error falls with
# the pitch: measured rel L2 6.5e-2 at pitch 8 and 1.7e-2 at 16.
PITCH_ORDER = 16
# The first order's radius, in FFT bins: SIZE / (2 PITCH_ORDER), half the spacing.
ORDER_RADIUS = SIZE // (2 * PITCH_ORDER)
# The first order's column bin, SIZE / PITCH_ORDER.
ORDER_BIN = SIZE // PITCH_ORDER
# Amplitudes above this fraction of the maximum are compared.
AMP_CUT = 0.1
# Tolerance on the relative L2 error of the fitted first order: measured on the
# CPU backend: 1.7e-2.
FIELD_TOLERANCE = 5e-2
# Rad per turn.
TAU = 2 * np.pi
# A grid's centre is at half its size.
HALF = 2


def centred_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates (x, y) in px about the centre, x along columns."""
    y, x = np.indices((size, size), dtype=np.float64)
    return x - size / HALF, y - size / HALF


def disk(centre_bin: int) -> np.ndarray:
    """Return the FFT-grid disk of radius ORDER_RADIUS about the column bin."""
    k = np.fft.fftfreq(SIZE) * SIZE
    return (k[:, None] ** 2 + (k[None, :] - centre_bin) ** 2) <= ORDER_RADIUS**2


def first_order(mask: np.ndarray) -> np.ndarray:
    """Return the field of the +1 order of the phase mask exp(2i pi mask / 255)."""
    spectrum = np.fft.fft2(np.exp(1j * TAU * mask / CAL_VALUE))
    # exp(+2i pi j / PITCH_ORDER) in the mask sits at the column bin +ORDER_BIN.
    return np.fft.ifft2(np.roll(spectrum * disk(ORDER_BIN), -ORDER_BIN, axis=1))


def band_limited(field: np.ndarray) -> np.ndarray:
    """Return field low-passed by the disk of the first order, centred at 0."""
    return np.fft.ifft2(np.fft.fft2(field) * disk(0))


def fit_scale(field: np.ndarray, target: np.ndarray) -> complex:
    """Return the complex scale s minimising ||s field - target|| (least squares)."""
    return np.vdot(field, target) / np.vdot(field, field)


def relative_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return the L2 norm of a - b over that of b."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# %%
# The inverse sinc
# ----------------
# ``inv_sinc(y)`` is the x in [-pi, 0] with sin(x) / x = y. numpy's ``sinc`` is
# sin(pi t) / (pi t), hence ``np.sinc(x / pi)``. At the ends, inv_sinc(1) = 0
# and inv_sinc(0) = -pi.
y = np.linspace(0, 1, N_SINC)
x_inv = inv_sinc(y)
sinc_error = np.abs(np.sinc(x_inv / np.pi) - y).max()
print(f"largest |sinc(inv_sinc(y)) - y| = {sinc_error:.1e}")
assert sinc_error < SINC_TOLERANCE
assert x_inv[-1] == 0.0
assert x_inv[0] == -np.pi

# %%
# The grating
# -----------
# At 90 degrees the grating is (j mod pitch) / pitch along the columns j.
grat = grating(SIZE, SIZE, THETA, PITCH)
expected = np.tile((np.arange(SIZE) % PITCH) / PITCH, (SIZE, 1))
grating_error = np.abs(grat - expected).max()
print(f"largest grating error {grating_error:.1e}")
np.testing.assert_allclose(grat, expected, atol=GRATING_TOLERANCE)

# %%
# A phase-only pattern
# --------------------
# ``phase_only`` is floor(mod(phase + 2 pi grat, 2 pi) / 2 pi * cal_value),
# as uint8. The intensity is only checked against the shape of the phase.
x, y = centred_grid(SIZE)
phase = np.arctan2(y, x)
amp = np.exp(-(x**2 + y**2) / WAIST**2)
pattern = phase_only(amp, phase, THETA, PITCH, CAL_VALUE)
phase_map = np.mod(phase + 2 * np.pi * grat, 2 * np.pi)
reference = np.floor(phase_map / (2 * np.pi) * CAL_VALUE).astype(np.uint8)
print(f"phase_only differs from the closed form on {(pattern != reference).sum()} px")
np.testing.assert_array_equal(pattern, reference)

# %%
# Amplitude and phase in the first order
# --------------------------------------
# The mask of ``phase_amplitude`` is displayed as exp(2i pi mask / 255). Its
# Fourier transform has the target field ``amp exp(i phase)`` in the first
# order, a disk of half the order spacing about column bin +SIZE / PITCH_ORDER.
# The target is low-passed by the same disk, so the check measures the
# encoding, not the cut (the vortex's broad spectrum is truncated by the disk).
# The order's constant phase and overall amplitude are free (Bolduc eq. 9), so
# a complex scale is fitted by least squares where amp exceeds a tenth of its
# maximum. What remains is the pixelation: Bolduc's encoding is exact for a
# continuous grating, and the sampled one leaves an error falling with the pitch.
mask = phase_amplitude(amp, phase, theta=THETA, pitch=PITCH_ORDER, cal_value=CAL_VALUE)
kept = amp > AMP_CUT * amp.max()
target = band_limited(amp * np.exp(1j * phase))
first = first_order(mask)
recovered = fit_scale(first[kept], target[kept]) * first
error = relative_l2(recovered[kept], target[kept])
print(f"relative L2 error of the first order {error:.1e}")
assert error < FIELD_TOLERANCE

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
panels = (
    (mask, "mask, px value", "gray", None),
    (np.abs(recovered), "first order amplitude", "viridis", None),
    (
        np.where(kept, np.angle(recovered), np.nan),
        "phase, rad",
        "twilight",
        (-np.pi, np.pi),
    ),
)
for ax, (data, title, cmap, lim) in zip(axes, panels):
    lo, hi = lim or (None, None)
    image = ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi)
    ax.set_title(title)
    fig.colorbar(image, ax=ax)
plt.show()
