"""
Off-axis demodulation
=====================

An off-axis interferogram holds the field in a band of its spectrum about the
carrier. :func:`PhaseUtils.contrast.im_osc_fast_t` cuts that band out and
moves it to frequency 0, and :func:`PhaseUtils.contrast.carrier_offset` reads
how far the field's own tilt moved it. Both are checked here against the
field the interferogram was made of. See :doc:`/math/demodulation` for the
derivation.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils import contrast

# Interferogram size, px (rows, columns).
SHAPE = (256, 256)
# The carrier's bin (row, column) in the rfft2 spectrum and the band's radius,
# bins: im_osc_fast_t's defaults for this shape (PhaseUtils/contrast.py).
CARRIER, RADIUS = contrast.default_band(SHAPE)
# The probe's 1/e^2 intensity radius, px.
WAIST = 40.0
# The probe's tilt off the carrier, in spectrum bins (rows, columns): an
# integer number of bins, so that its peak sits on a bin.
TILT_BINS = (3, -5)
# Curvature of the probe's wavefront, rad / px^2: a lens-like phase to recover.
CURVATURE = 2e-4
# The probe's constant phase, rad: the recovery sets the phase at the centre to 0.
PROBE_PHASE = 0.7
# Where the probe is bright enough for its phase to be compared: |E| over its
# maximum.
BRIGHT = 0.1
# Tolerances, 10x and 2x what the CPU backend measured (1.0e-6 rad, 5.5e-6):
# phase in rad, wavevector relative.
PHASE_TOLERANCE = 1e-5
WAVEVECTOR_TOLERANCE = 1e-5
# Amplitude ratio |field| / |truth| - 1: the band's decimation scale makes the
# field E_ref * E with E_ref = 1; measured 1.3e-6.
AMPLITUDE_TOLERANCE = 1e-5
# Rad per turn.
TAU = 2 * np.pi
# A grid's centre is at half its size.
HALF = 2


def grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y), x along the columns, from the centre."""
    y, x = np.indices(shape, dtype=np.float64)
    return x - shape[1] // HALF, y - shape[0] // HALF


def wavevector(bins: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    """Return (kx, ky) in rad / px of a tilt of (row, column) spectrum bins."""
    return TAU * np.array([bins[1] / shape[1], bins[0] / shape[0]])


def probe(x: np.ndarray, y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Return a tilted, curved Gaussian probe field."""
    envelope = np.exp(-(x**2 + y**2) / WAIST**2)
    return envelope * np.exp(
        1j * (k[0] * x + k[1] * y + CURVATURE * (x**2 + y**2) + PROBE_PHASE)
    )


def interferogram(field: np.ndarray, k_c: np.ndarray, x, y) -> np.ndarray:
    """Return |E_ref exp(-i k_c.r) + E|^2 for a unit plane reference."""
    reference = np.exp(-1j * (k_c[0] * x + k_c[1] * y))
    return np.abs(reference + field) ** 2


# %%
# The interferogram
# -----------------
# A unit reference on the carrier and a Gaussian probe, tilted by a few bins
# and curved.
x, y = grid(SHAPE)
k_tilt = wavevector(TILT_BINS, SHAPE)
E = probe(x, y, k_tilt)
image = interferogram(E, wavevector(CARRIER, SHAPE), x, y).astype(np.float32)

# %%
# Recovering the field
# --------------------
# ``im_osc_fast_t`` returns the field on the even pixels, (Ny // 2, Nx // 2),
# with its phase set to 0 at the centre. The reference is 1, so the field is
# the probe itself up to that constant phase.
field = contrast.im_osc_fast_t(image)
truth = E[::2, ::2]
truth = truth * np.exp(-1j * np.angle(truth[SHAPE[0] // 4, SHAPE[1] // 4]))
bright = np.abs(truth) > BRIGHT * np.abs(truth).max()
phase_error = np.abs(np.angle(field * np.conj(truth)))[bright].max()
print(f"largest phase error where the probe is bright: {phase_error:.2e} rad")
assert phase_error < PHASE_TOLERANCE
amplitude_error = np.abs(np.abs(field) / np.abs(truth) - 1)[bright].max()
print(f"largest amplitude error where the probe is bright: {amplitude_error:.2e}")
assert amplitude_error < AMPLITUDE_TOLERANCE

# %%
# The carrier offset
# ------------------
# The centroid of the band's magnitude, minus the carrier, is the probe's tilt.
measured = np.asarray(contrast.carrier_offset(image))
print(f"carrier_offset: {measured}, tilt: {k_tilt} rad/px")
assert np.allclose(measured, k_tilt, rtol=WAVEVECTOR_TOLERANCE, atol=0)

# %%
# Against the same probe untilted, taken at rest, ``rest`` gives the rigid
# shift of the band's power instead: the tilt from rest. The tilt is a whole
# number of bins, so the parabola's vertex is exact.
at_rest = interferogram(probe(x, y, np.zeros(2)), wavevector(CARRIER, SHAPE), x, y)
rigid = np.asarray(contrast.carrier_offset(image, rest=at_rest.astype(np.float32)))
print(f"rigid shift from rest: {rigid}, tilt: {k_tilt} rad/px")
assert np.allclose(rigid, k_tilt, rtol=WAVEVECTOR_TOLERANCE, atol=0)

# %%
# The figure: the spectrum with its band, and the recovered phase.
spectrum = np.log10(np.abs(np.fft.rfft2(image)) + 1)
fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
ax[0].imshow(image, cmap="gray")
ax[0].set_title("Interferogram")
ax[1].imshow(np.fft.fftshift(spectrum, axes=0), cmap="magma")
ax[1].add_patch(
    plt.Circle((CARRIER[1], CARRIER[0] + SHAPE[0] // 2), RADIUS, fill=False, color="c")
)
ax[1].set_title("log |rfft2|, band about the carrier")
shown = ax[2].imshow(np.where(bright, np.angle(field), np.nan), cmap="twilight")
ax[2].set_title("Recovered phase")
fig.colorbar(shown, ax=ax[2], label="rad")
plt.show()
