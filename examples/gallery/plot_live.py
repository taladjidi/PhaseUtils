"""
Live processing of a camera ring buffer
=======================================

:class:`PhaseUtils.live.Live` reads the uint16 frames a camera writes into a
ring of slots and returns, per slot, the field on the decimated grid of
:func:`PhaseUtils.contrast.im_osc_fast_t`, its phase, the carrier offset, the
velocity, the vortices and their clusters. Here the ring is a numpy array of
synthetic interferograms of a beam carrying a vortex at its centre, moved and
tilted a little more in each slot than in the last; the tilt and the vortex
are read back from every slot.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils import contrast
from PhaseUtils.kernels import Backend
from PhaseUtils.live import Live, Ring, Stage

# Frame size, px (rows, columns), and the number of slots in the ring.
SHAPE = (256, 256)
SLOTS = 4
# The camera's pixel pitch, um: positions and wavevectors come out in um and
# rad/um.
PITCH = 3.45
# The carrier's bin (row, column) in the rfft2 spectrum and the band's radius,
# bins: im_osc_fast_t's defaults for this shape (PhaseUtils/contrast.py).
CARRIER, RADIUS = contrast.default_band(SHAPE)
# The probe's peak amplitude relative to the reference's: weak, so that the
# spectrum of the probe's own intensity, centred on bin 0 and as wide as the
# vortex core's inverse, leaks little into the band.
PROBE = 0.01
# The probe's 1/e^2 intensity radius and the vortex core's healing length, px.
WAIST = 40.0
HEALING = 4.0
# The probe's tilt in slot s is s TILT_STEP bins along the columns.
TILT_STEP = 2
# The beam and its vortex in slot s are centred VORTEX_START + s VORTEX_STEP px
# from the frame's centre (x, y): off the grid points.
VORTEX_START = np.array([-20.3, 10.6])
VORTEX_STEP = np.array([12.0, -5.0])
# A 16-bit camera's full scale, counts.
FULL_SCALE = 65535
# Tolerances, measured on the CPU backend. The carrier offset read 0.6 % low
# on the tilted slots: the vortex's 1/k^2 spectral tail, clipped by the band's
# edge, pulls the centroid of |D| towards the carrier; it was 1.7e-5 rad/um
# off otherwise. The vortex was at most 0.34 um (a tenth of a pixel) from
# where it was placed.
WAVEVECTOR_RTOL = 1e-2
WAVEVECTOR_ATOL = 5e-5
POSITION_TOLERANCE = 0.2 * PITCH
# Rad per turn.
TAU = 2 * np.pi
# A grid's centre is at half its size.
HALF = 2


def grid(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel coordinates (x, y), x along the columns, from the centre."""
    y, x = np.indices(shape, dtype=np.float64)
    return x - shape[1] // HALF, y - shape[0] // HALF


def tilt(slot: int) -> np.ndarray:
    """Return the probe's tilt (kx, ky) in slot `slot`, rad/px."""
    return np.array([TAU * slot * TILT_STEP / SHAPE[1], 0.0])


def vortex_at(slot: int) -> np.ndarray:
    """Return the vortex's position (x, y) in slot `slot`, px from the centre."""
    return VORTEX_START + slot * VORTEX_STEP


def probe(x: np.ndarray, y: np.ndarray, slot: int) -> np.ndarray:
    """Return slot's probe: a tilted Gaussian beam with a +1 vortex at its centre."""
    k, (x0, y0) = tilt(slot), vortex_at(slot)
    r = np.hypot(x - x0, y - y0)
    core = np.tanh(r / HEALING) * np.exp(1j * np.arctan2(y - y0, x - x0))
    beam = np.exp(-(r**2) / WAIST**2) * np.exp(1j * (k[0] * x + k[1] * y))
    return PROBE * beam * core


def frame(x: np.ndarray, y: np.ndarray, slot: int) -> np.ndarray:
    """Return slot's interferogram with a unit reference on the carrier, uint16."""
    kx = TAU * CARRIER[1] / SHAPE[1]
    ky = TAU * CARRIER[0] / SHAPE[0]
    intensity = np.abs(np.exp(-1j * (kx * x + ky * y)) + probe(x, y, slot)) ** 2
    return np.round(intensity / intensity.max() * FULL_SCALE).astype(np.uint16)


# %%
# The ring and its reader
# -----------------------
# A camera driver would hand over its buffer's address and strides; a numpy
# array of (slots, rows, cols) uint16 is one too.
x, y = grid(SHAPE)
buffer = np.stack([frame(x, y, slot) for slot in range(SLOTS)])
live = Live(Ring.of(buffer), Backend.CPU, center=CARRIER, radius=RADIUS, pitch=PITCH)

# %%
# Every slot, every stage
# -----------------------
# The vortices' positions are in um from pixel (0, 0); the carrier offset is
# in rad/um.
centre = np.array([SHAPE[1] // 2, SHAPE[0] // 2])
results = [live(slot, Stage.CLUSTERS, wavevector=True) for slot in range(SLOTS)]
live.close()
for slot, found in enumerate(results):
    expected_k = tilt(slot) / PITCH
    placed = (vortex_at(slot) + centre) * PITCH
    distance = np.hypot(*(found.vortices.positions[0] - placed))
    print(
        f"slot {slot}: k = {found.wavevector} rad/um, expected {expected_k}; "
        f"vortex {found.vortices.charges.tolist()} {distance:.2f} um off"
    )
    assert np.allclose(
        found.wavevector, expected_k, rtol=WAVEVECTOR_RTOL, atol=WAVEVECTOR_ATOL
    )
    assert found.vortices.charges.tolist() == [1]
    assert distance < POSITION_TOLERANCE

# %%
# The figure: each slot's phase and the vortex found in it.
fig, ax = plt.subplots(1, SLOTS, figsize=(3 * SLOTS, 3.2), layout="constrained")
for slot, found in enumerate(results):
    rows, cols = found.phase.shape
    extent = (0, 2 * cols * PITCH, 2 * rows * PITCH, 0)
    ax[slot].imshow(found.phase, cmap="twilight", extent=extent)
    ax[slot].plot(*found.vortices.positions.T, "w+", markersize=10)
    ax[slot].set_title(f"slot {slot}")
    ax[slot].set_xlabel("x (um)")
ax[0].set_ylabel("y (um)")
plt.show()
