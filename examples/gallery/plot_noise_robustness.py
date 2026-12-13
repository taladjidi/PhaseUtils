"""
Vortex detection under camera noise
===================================

How well does :func:`PhaseUtils.vortices.detect_vortices` hold up when the
field comes out of a noisy camera frame? The field is the exit field of a
turbulent fluid of light, from the NLSE example `colliding_fluids_turbulence
<https://github.com/taladjidi/NLSE/blob/125d40470e2e5edbefea21dd6bca45a9025095a8/examples/colliding_fluids_turbulence.py>`_
at ``tau = 200`` (after Baker-Rasooli et al., Phys. Rev. A 108, 063512
(2023)). It goes through the whole chain: an off-axis interferogram with a
plane-wave reference, Poisson noise,
:func:`PhaseUtils.contrast.im_osc_fast_t` to get the field back, then
``detect_vortices``. The vortices of the clean field are the truth.

The sweeps use Poisson shot noise only; the last section adds the read noise,
quantisation and saturation of a real sensor.
``photons`` is the mean number of photo-electrons per pixel of the reference
arm, whose amplitude equals the field's peak: the fringes have full contrast
at the peak.

Noise adds false vortices long before it loses true ones. Halving the
Fourier filter's radius keeps most of them out at little cost: at 30 photons
per pixel the precision goes from 0.56 to 0.89 and the recall from 0.98 to
0.94 (the sweep's table below).

At 30 photons per pixel and the default radius, the mask table below gives
the same 551 detections, with the same precision and recall, for (smoothing, floor) = (2 healing lengths,
0.1) and (1 px, 0). A floor of 0.1 at 1 px removes most of the false
detections but also most of the true vortices (recall 0.26). Recall alone is
no measure at low photon counts: detections at random places reach a recall of
0.78 at 1 photon, the dotted line of the figure.

With the camera of the last section and the half radius, the precision falls
below 0.9 when the brightest pixel is at 0.03 of the 12-bit range for the
8-bit camera (0.79), and at 0.01 for the 12-bit one (0.84) and for shot noise
only (0.84). At 0.1 of the range the three are within 0.94 to 0.96. At 0.003
the 8-bit camera loses the vortices as well (recall 0.79, precision 0.06),
and at 0.001 almost none of its detections is a true vortex (precision 0.01,
recall 0.08): the brightest pixel then holds 8.7 electrons, a quarter of one
8-bit step. The lab's frames sit at 0.85 of the range; the rows at 1.0 and 0.3
bracket it: at the half radius all three cameras give a precision of 0.97 to
0.98 and a recall of 0.99 at 1.0, and a precision of 0.96 to 0.99 and a recall
of 0.98 to 0.99 at 0.3.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from PhaseUtils.contrast import im_osc_fast_t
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
# Mean photo-electrons per pixel of the reference arm, one Poisson draw each.
PHOTONS = (1e4, 3e3, 1e3, 300, 100, 30, 10, 3, 1)
SEED = 0
# Fourier filter radii of im_osc_fast_t as fractions of its default (0 asks
# for the default, min(Ny, Nx // 2 + 1) // 2 bins).
RADIUS_FRACTIONS = (1.0, 0.5)
# The default carrier of im_osc_fast_t, in rfft2 bins: (Ny // 4, (Nx // 2 + 1)
# // 2).
CARRIER_ROWS = 4
CARRIER_COLS = 2
HALF = 2
# Tolerances, measured on the CPU backend: the noise-free overlap of the
# field with its reconstruction was 0.99997; 318 vortices were found, with a
# precision of 0.9937 and a recall of 1.0000 (one-to-one matching).
OVERLAP_TOLERANCE = 0.9999
RECALL_TOLERANCE = 1.0  # the measured recall, 1.0000
PRECISION_TOLERANCE = 0.99
# Figure: the photons of the map, and the side of its window, px.
MAP_PHOTONS = 30
WINDOW = 100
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
# (label, ADC bits): Mono12 and Mono8; None is Poisson only, with no read
# noise, no clipping and no rounding. Mono8 has the same range as Mono12, so
# its gain is GAIN_12 / 16.
CAMERAS = (("shot noise only", None), ("12 bit", 12), ("8 bit", 8))
# Mean electrons at the brightest pixel of the clean interferogram, as a
# fraction of ADC_RANGE (the exposure).
FILLS = (1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3)
# Flat-frame check tolerance, in standard errors of the variance estimate.
FLAT_SIGMAS = 5


def load_field() -> tuple[np.ndarray, float]:
    """Return the complex64 field and the healing length in px."""
    data = np.load(DATA)
    field = (np.sqrt(data["rho"]) * np.exp(1j * data["phase"])).astype(np.complex64)
    return field, float(data["xi_out"] / data["dx"])


def upsample(field: np.ndarray) -> np.ndarray:
    """Return the field on a grid UPSAMPLE times finer, by zero-padding its spectrum."""
    n = field.shape[0]
    pad = (UPSAMPLE - 1) * n // HALF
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
    carrier = (ny // CARRIER_ROWS) * y / ny + (
        (nx // HALF + 1) // CARRIER_COLS
    ) * x / nx
    amplitude = np.abs(fine).max()
    reference = amplitude * np.exp(-2j * np.pi * carrier)
    return np.abs(reference + fine) ** 2, amplitude**2


def default_radius(shape: tuple[int, int]) -> int:
    """Return im_osc_fast_t's default filter radius, bins."""
    ny, nx = shape
    return min(ny, nx // HALF + 1) // HALF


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
    positions = rng.uniform(0, size, (count, 2))
    charges = rng.choice(np.unique(truth[1]), count)
    return total_matches((positions, charges), truth, radius) / len(truth[1])


def score(
    frame: np.ndarray,
    radius: int,
    smoothing: float,
    truth: tuple[np.ndarray, np.ndarray],
    xi: float,
    floor: float = FLOOR,
) -> tuple[int, float, float]:
    """Return the count, precision and recall of the vortices of a frame."""
    found = vortex_arrays(
        im_osc_fast_t(frame.astype(np.float32), radius), smoothing, floor
    )
    return (len(found[1]), *match(found, truth, xi))


def gain(bits: int) -> float:
    """Return the system gain K in DN/e-, the ADC range spanning ADC_RANGE (measured gain)."""
    return (2**bits - 1) / ADC_RANGE


def camera(
    electrons: np.ndarray, bits: int | None, rng: np.random.Generator
) -> np.ndarray:
    """Return the frame, in DN, of a mean electron image.

    bits is the ADC depth; None gives the Poisson draw alone, in e-.
    """
    if bits is None:
        return rng.poisson(electrons).astype(np.float32)
    e = rng.poisson(electrons) + rng.normal(0, READ_NOISE, electrons.shape)
    return np.clip(np.round(e * gain(bits)), 0, 2**bits - 1).astype(np.float32)


def expected_variance(mean: float, bits: int) -> float:
    """Return the EMVA 1288 variance in DN^2 at a mean of electrons.

    K**2 * (mean + READ_NOISE**2) + 1/12: shot noise, read noise and the
    quantisation of a unit step.
    """
    return gain(bits) ** 2 * (mean + READ_NOISE**2) + 1 / 12


# %%
# The clean chain
# ---------------
# Without noise the reconstruction has to be the field, and the detection
# has to find the vortices of the field.
field, xi = load_field()
smoothing = SMOOTHING_XI * xi
truth = vortex_arrays(field, smoothing)
fine = upsample(field)
clean, peak = interferogram(fine)
recon = im_osc_fast_t(clean.astype(np.float32))
agreement = overlap(field, recon)
count, precision, recall = score(clean, 0, smoothing, truth, xi)
print(f"truth: {len(truth[1])} vortices; healing length {xi:.2f} px")
print(f"noise-free overlap |<field, recon>| / norms: {agreement:.5f}")
print(f"noise-free: found {count}, precision {precision:.4f}, recall {recall:.4f}")
assert agreement >= OVERLAP_TOLERANCE
assert recall >= RECALL_TOLERANCE
assert precision >= PRECISION_TOLERANCE

# %%
# Sweeping the photon count
# -------------------------
# One Poisson draw per level, for the default filter radius and for half of
# it, which filters harder and may blur the cores.
rng = np.random.default_rng(SEED)
base = default_radius(fine.shape)
radii = [int(f * base) for f in RADIUS_FRACTIONS]
results = {r: [] for r in radii}
frames = {}
print(f"{'photons':>8} {'radius':>6} {'found':>6} {'precision':>9} {'recall':>7}")
for photons in PHOTONS:
    frame = rng.poisson(clean * (photons / peak))
    frames[photons] = frame
    for r in radii:
        row = score(frame, r, smoothing, truth, xi)
        results[r].append(row)
        print(f"{photons:8.0f} {r:6d} {row[0]:6d} {row[1]:9.2f} {row[2]:7.2f}")

# %%
# Chance
# ------
# The recall of as many detections as the default radius found, at random
# places and charges over the grid: what a match is worth by luck.
chance_rng = np.random.default_rng(SEED)
chance = [
    chance_recall(row[0], truth, xi, field.shape[0], chance_rng)
    for row in results[base]
]
print(f"{'photons':>8} {'chance recall':>13}")
for photons, value in zip(PHOTONS, chance):
    print(f"{photons:8.0f} {value:13.2f}")

# %%
# The mask
# --------
# The same frame at ``MAP_PHOTONS`` and the default radius, for three masks of
# ``detect_vortices``: (smoothing, floor).
masks = ((smoothing, FLOOR), (1.0, 0.0), (1.0, FLOOR))
print(f"{'smoothing':>9} {'floor':>5} {'found':>6} {'precision':>9} {'recall':>7}")
for smooth, floor in masks:
    row = score(frames[MAP_PHOTONS], base, smooth, truth, xi, floor)
    print(f"{smooth:9.2f} {floor:5.1f} {row[0]:6d} {row[1]:9.2f} {row[2]:7.2f}")

# %%
# Where the detections go wrong
# -----------------------------
# Precision and recall against the photons, then the phase of the field at
# ``MAP_PHOTONS`` with the true vortices (open circles) and the detections
# (crosses) on a window at the centre.
noisy_field = im_osc_fast_t(frames[MAP_PHOTONS].astype(np.float32), base)
found = vortex_arrays(noisy_field, smoothing)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for r, style in zip(radii, ("-", "--")):
    table = np.array(results[r])
    ax.semilogx(PHOTONS, table[:, 1], style + "o", label=f"precision, radius {r}")
    ax.semilogx(PHOTONS, table[:, 2], style + "s", label=f"recall, radius {r}")
ax.semilogx(PHOTONS, chance, ":k", label="chance")
ax.set_xlabel("photons per pixel of the reference")
ax.set_ylabel("score")
ax.legend()

n = field.shape[0]
lo, hi = (n - WINDOW) // HALF, (n + WINDOW) // HALF
bx.imshow(np.angle(noisy_field), cmap="twilight", origin="lower")
for (positions, _), marker, style in (
    (truth, "o", {"facecolors": "none", "edgecolors": "k"}),
    (found, "x", {"color": "r"}),
):
    inside = (positions >= lo).all(axis=1) & (positions < hi).all(axis=1)
    bx.scatter(*positions[inside].T, marker=marker, **style)
bx.set_xlim(lo, hi)
bx.set_ylim(lo, hi)
bx.set_title(f"phase at {MAP_PHOTONS} photons, filter radius {base} bins")
plt.show()

# %%
# A real camera
# -------------
# The read noise and the quantisation of an IMX264 sensor, with the exposure
# set by how full the brightest pixel gets, as a fraction of the 12-bit range.
# The gain is measured, not assumed, on the lab's raw frames of the same
# camera, and the lab frames sit at ``LAB_FILL`` of the range. First a flat
# frame at half the range against the EMVA 1288 linear model, then the sweep.
flat_rng = np.random.default_rng(SEED)
flat_mean = 0.5 * ADC_RANGE
tolerance = FLAT_SIGMAS * np.sqrt(2 / fine.size)
for label, bits in CAMERAS:
    if bits is None:
        continue
    flat = camera(np.full(fine.shape, flat_mean), bits, flat_rng)
    measured = float(flat.var())
    expected = expected_variance(flat_mean, bits)
    relative = abs(measured / expected - 1)
    print(
        f"{label}: flat variance {measured:.4g} DN^2, expected {expected:.4g}, "
        f"relative difference {relative:.2e} (tolerance {tolerance:.2e})"
    )
    assert relative <= tolerance

rng = np.random.default_rng(SEED)
camera_results = {(label, r): [] for label, _ in CAMERAS for r in radii}
print(
    f"{'fill':>6} {'ref e-':>8} {'camera':>16} {'radius':>6} {'found':>6} "
    f"{'precision':>9} {'recall':>7}"
)
for fill in FILLS:
    scale = fill * ADC_RANGE / clean.max()
    for label, bits in CAMERAS:
        frame = camera(clean * scale, bits, rng)
        for r in radii:
            row = score(frame, r, smoothing, truth, xi)
            camera_results[label, r].append(row)
            print(
                f"{fill:6.3g} {scale * peak:8.1f} {label:>16} {r:6d} {row[0]:6d} "
                f"{row[1]:9.2f} {row[2]:7.2f}"
            )

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for (label, _), colour in zip(
    CAMERAS, plt.rcParams["axes.prop_cycle"].by_key()["color"]
):
    for r, style in zip(radii[::-1], ("-", "--")):
        table = np.array(camera_results[label, r])
        for ax, column in zip(axes, (1, 2)):
            ax.semilogx(
                FILLS,
                table[:, column],
                style + "o",
                color=colour,
                label=f"{label}, radius {r}",
            )
for ax, name in zip(axes, ("precision", "recall")):
    ax.axvline(LAB_FILL, color="gray", linestyle=":", label="lab frames")
    ax.set_xlabel("brightest pixel / 12-bit range")
    ax.set_ylabel(name)
axes[0].legend()
plt.show()
