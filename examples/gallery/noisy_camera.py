"""
Shared chain of the noisy-camera examples: the NLSE exit field, its
zero-padded upsampling, an off-axis interferogram, a camera model (Poisson,
read noise, ADC), the reconstruction with ``im_osc_fast_t`` and the
vortex scoring (one-to-one matching of detections to the clean field's
vortices). Not an example itself: sphinx-gallery only runs ``plot_*`` files.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from PhaseUtils.contrast import default_band, im_osc_fast_t
from PhaseUtils.vortices import detect_vortices

# Exit field of the NLSE example (Baker-Rasooli et al., Phys. Rev. A 108,
# 063512): density and phase on a 308 x 308 grid, in units of the input peak
# intensity, with the grid step and the healing length, m.
DATA = "data/colliding_fluids_tau200.npz"
# The mask of detect_vortices: half box of two healing lengths (the NLSE
# page's choice), in healing lengths, and the least mean intensity over the
# plane's mean.
SMOOTHING_XI = 2.0
FLOOR = 0.1
# Cost of a pair beyond the match radius, px: larger than any grid distance.
FAR = 1e6
# The camera pixel is half the grid step, and a pixel is a grid step of 1.
UPSAMPLE = 2
# Zero-padding goes on both sides of the spectrum.
SIDES = 2
# Rad per turn, for the reference's phase.
TAU = 2 * np.pi
# Base of the ADC's levels: a b-bit ADC has 2**b of them.
ADC_BASE = 2
# Each detection has two coordinates (x, y).
DIMENSIONS = 2
# Variance of the quantisation of a unit step, DN^2 (EMVA 1288): 1/12.
STEP_VARIANCE = 1 / 12
# Sony IMX264 (FLIR BFS-PGE-50S5, mono), EMVA 1288 report:
# https://softwareservices.flir.com/BFS-PGE-50S5/latest/EMVA/EMVA.html
FULL_WELL = 11261  # e-, saturation capacity
# Temporal dark noise, e- (FLIR source). The lab's dark tiles, measured on the
# lab's raw 12-bit interferograms of the same IMX264, give 1.75 DN^2, i.e.
# 2.8 e- at GAIN_12, biased by the clip at 0.
READ_NOISE = 2.34
# Measured on the lab's raw 12-bit interferograms of the same IMX264, photon
# transfer from single frames: Mono12 system gain, DN/e-, from 30 to 800 DN
# (var/mean 0.44-0.46 DN, estimator bias 0.95 corrected). The black level is
# 0 DN (dark tiles: mean 1.8 DN, variance 1.75 DN^2), so the clip stays at 0.
GAIN_12 = 0.47
# The ADC saturates before the pixel: its range in e-, about 8700 e-, below
# FULL_WELL.
ADC_RANGE = (2**12 - 1) / GAIN_12
# Brightest pixel of the lab's frames (3470 DN max over frames) over the
# 12-bit range.
LAB_FILL = 3470 / 4095


def load_field() -> tuple[np.ndarray, float]:
    """Return the complex64 field and the healing length in px."""
    data = np.load(DATA)
    field = (np.sqrt(data["rho"]) * np.exp(1j * data["phase"])).astype(np.complex64)
    return field, float(data["xi_out"] / data["dx"])


def upsample(field: np.ndarray) -> np.ndarray:
    """Return the field on a grid UPSAMPLE times finer, by zero-padding its spectrum."""
    n = field.shape[0]
    pad = (UPSAMPLE - 1) * n // SIDES
    spectrum = np.pad(np.fft.fftshift(np.fft.fft2(field)), pad)
    return np.fft.ifft2(np.fft.ifftshift(spectrum)) * UPSAMPLE**2


def interferogram(fine: np.ndarray) -> tuple[np.ndarray, float]:
    """Return |reference + field|^2 and the reference's intensity.

    The reference is a plane wave at the default carrier of im_osc_fast_t, of
    the field's peak amplitude. Its sign is exp(-1j ...): with +1j,
    im_osc_fast_t returns the conjugate field.
    """
    ny, nx = fine.shape
    y, x = np.indices(fine.shape)
    row, col = default_band(fine.shape)[0]
    carrier = row * y / ny + col * x / nx
    amplitude = np.abs(fine).max()
    reference = amplitude * np.exp(-1j * TAU * carrier)
    return np.abs(reference + fine) ** 2, amplitude**2


def default_radius(shape: tuple[int, int]) -> int:
    """Return im_osc_fast_t's default filter radius, bins."""
    return default_band(shape)[1]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Return |<a, b>| over the norms."""
    return abs(np.vdot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)


def vortex_arrays(
    field: np.ndarray, smoothing: float, floor: float = FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions (x, y), px, and the charges of the field's vortices."""
    found = detect_vortices(field, smoothing, floor)
    return np.asarray(found.positions), np.asarray(found.charges)


def count_matches(a: np.ndarray, b: np.ndarray, radius: float) -> int:
    """Return the size of the one-to-one pairing of a with b within radius."""
    if len(a) == 0 or len(b) == 0:
        return 0
    distance = cdist(a, b)
    rows, cols = linear_sum_assignment(np.where(distance > radius, FAR, distance))
    return int((distance[rows, cols] <= radius).sum())


def total_matches(
    found: tuple[np.ndarray, np.ndarray],
    truth: tuple[np.ndarray, np.ndarray],
    radius: float,
) -> int:
    """Return the one-to-one matches of found with truth, charge by charge."""
    return sum(
        count_matches(found[0][found[1] == q], truth[0][truth[1] == q], radius)
        for q in np.unique(truth[1])
    )


def match(
    found: tuple[np.ndarray, np.ndarray],
    truth: tuple[np.ndarray, np.ndarray],
    radius: float,
) -> tuple[float, float]:
    """Return the precision and the recall of found against truth.

    A detection is matched to at most one true vortex of the same charge
    within radius, and the other way round.
    """
    matches = total_matches(found, truth, radius)
    return matches / max(len(found[1]), 1), matches / len(truth[1])


def chance_recall(
    count: int,
    truth: tuple[np.ndarray, np.ndarray],
    radius: float,
    size: int,
    rng: np.random.Generator,
) -> float:
    """Return the recall of count detections at random places and charges."""
    positions = rng.uniform(0, size, (count, DIMENSIONS))
    charges = rng.choice(np.unique(truth[1]), count)
    return total_matches((positions, charges), truth, radius) / len(truth[1])


def score(
    frame: np.ndarray,
    radius: int,
    mask: tuple[float, float],
    truth: tuple[np.ndarray, np.ndarray],
    xi: float,
) -> tuple[int, float, float]:
    """Return the count, precision and recall of the vortices of a frame.

    mask is the detection mask (smoothing, floor) of vortex_arrays.
    """
    found = vortex_arrays(im_osc_fast_t(frame.astype(np.float32), radius), *mask)
    return (len(found[1]), *match(found, truth, xi))


def gain(bits: int) -> float:
    """Return the system gain K in DN/e-, the ADC range spanning ADC_RANGE (measured gain)."""
    return (ADC_BASE**bits - 1) / ADC_RANGE


def camera(
    electrons: np.ndarray, bits: int | None, rng: np.random.Generator
) -> np.ndarray:
    """Return the frame, in DN, of a mean electron image.

    bits is the ADC depth; None gives the Poisson draw alone, in e-.
    """
    if bits is None:
        return rng.poisson(electrons).astype(np.float32)
    e = rng.poisson(electrons) + rng.normal(0, READ_NOISE, electrons.shape)
    return np.clip(np.round(e * gain(bits)), 0, ADC_BASE**bits - 1).astype(np.float32)


def expected_variance(mean: float, bits: int) -> float:
    """Return the EMVA 1288 variance in DN^2 at a mean of electrons.

    K**2 * (mean + READ_NOISE**2) + 1/12: shot noise, read noise and the
    quantisation of a unit step.
    """
    return gain(bits) ** 2 * (mean + READ_NOISE**2) + STEP_VARIANCE
