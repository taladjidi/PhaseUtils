"""
Tuning vortex detection on noisy frames
=======================================

On real images there is no ground truth: the vortices of the clean field are
unknown, so precision and recall cannot be measured. This example uses the
simulated chain of :mod:`noisy_camera` (the NLSE field, an off-axis
interferogram, a 12-bit camera) to learn how the detection reacts to the
exposure, to the Fourier filter's radius and to the mask, then asks what can
be told from the count of vortices alone. Medians over 3 noise draws.

In short: expose until the brightest pixel is at 0.1 of the range or more;
express the filter radius as a wavenumber cut, ``k_c * xi``, with ``xi`` the
healing length: recall falls below about ``k_c * xi = 3``, whatever the noise,
and the best F1 moves from 9 at full exposure to 3.7 at 0.003 of the range;
the mask (smoothing, floor) does not remove noise vortices; a flat stretch of
the count against the radius is a hint, not a proof.
"""

import matplotlib.pyplot as plt
import numpy as np
from noisy_camera import (
    ADC_RANGE,
    DATA,
    FLOOR,
    SMOOTHING_XI,
    UPSAMPLE,
    camera,
    default_radius,
    interferogram,
    load_field,
    score,
    upsample,
    vortex_arrays,
)

# Brightest pixel over the 12-bit range, dimensionless (noisy_camera.LAB_FILL
# is the lab's frames).
FILLS = (1.0, 0.1, 0.03, 0.01, 0.003)
# Fourier filter radii as fractions of the default radius of im_osc_fast_t.
RADIUS_FRACTIONS = (1, 0.85, 0.7, 0.6, 0.5, 0.42, 0.35, 0.3, 0.25, 0.2, 0.15)
# Detection masks: smoothing in healing lengths x floor (least mean intensity
# over the plane's mean), at MASK_FILL of the range, default radius.
MASK_SMOOTHINGS = (1.0, 2.0)
MASK_FLOORS = (0.0, 0.1, 0.2)
MASK_FILL = 0.01
# Poisson/read-noise draws per point (seeds 0 to SEEDS - 1), medians reported.
SEEDS = 3
# ADC depth of the camera model, bits (Mono12).
BITS = 12
# Columns of the (found, precision, recall) triplets, and their number.
FOUND, PRECISION, RECALL = 0, 1, 2
METRICS = 3
# Rad per turn.
TAU = 2 * np.pi
# F1 is the harmonic mean of two values: 2 a b / (a + b).
HARMONIC = 2
# Added to the denominator of F1 against 0 / 0, dimensionless.
F1_GUARD = 1e-12


def wavenumber_xi(radius: int, shape: tuple[int, int]) -> float:
    """Return k_c * xi_out of a filter radius in rfft bins of the fine grid.

    The grid has n points of step dx / UPSAMPLE, so one bin is
    2 pi / (n dx / UPSAMPLE) and the cut is k_c = 2 pi r / (n dx / UPSAMPLE).
    """
    data = np.load(DATA)
    step = float(data["dx"]) / UPSAMPLE
    return TAU * radius / (shape[0] * step) * float(data["xi_out"])


def expose(clean: np.ndarray, fill: float) -> np.ndarray:
    """Return the field's intensity scaled so that its brightest pixel is at fill of the range."""
    return clean * (fill * ADC_RANGE / clean.max())


def draw_scores(
    electrons: np.ndarray,
    radii: list[int],
    *,
    mask: tuple[float, float],
    truth: tuple[np.ndarray, np.ndarray],
    xi: float,
) -> np.ndarray:
    """Return the median (found, precision, recall) per radius over SEEDS draws of a mean electron image."""
    draws = np.empty((SEEDS, len(radii), METRICS))
    for seed in range(SEEDS):
        frame = camera(electrons, BITS, np.random.default_rng(seed))
        for i, r in enumerate(radii):
            draws[seed, i] = score(frame, r, mask, truth, xi)
    return np.median(draws, axis=0)


def f1(precision: float, recall: float) -> float:
    """Return the harmonic mean of precision and recall."""
    return HARMONIC * precision * recall / max(precision + recall, F1_GUARD)


def plateau_pick(radii: list[int], found: np.ndarray) -> int:
    """Return the index of the larger radius of the flattest count pair.

    radii are ascending; the pair minimises |dlog N / dlog r|.
    """
    slopes = np.abs(np.diff(np.log(found)) / np.diff(np.log(radii)))
    return int(np.argmin(slopes)) + 1


def print_pick(fill: float, kxi: np.ndarray, med: np.ndarray, pick: int) -> None:
    """Print the plateau pick and the best-F1 radius of one fill."""
    scores = [f1(p, r) for p, r in med[:, PRECISION : RECALL + 1]]
    best = int(np.argmax(scores))
    for name, i in (("plateau", pick), ("best F1", best)):
        print(
            f"{fill:6g} {name:>8} {kxi[i]:8.2f} {med[i, PRECISION]:9.2f} "
            f"{med[i, RECALL]:7.2f}"
        )


# %%
# Setup
# -----
# The clean chain of the previous example: the field, the vortices of the
# clean field as the truth, its interferogram on the camera grid.
field, xi = load_field()
smoothing = SMOOTHING_XI * xi
truth = vortex_arrays(field, smoothing)
fine = upsample(field)
clean, peak = interferogram(fine)
base = default_radius(fine.shape)
radii = sorted(int(f * base) for f in RADIUS_FRACTIONS)
kxi = np.array([wavenumber_xi(r, fine.shape) for r in radii])
print(f"truth: {len(truth[1])} vortices; default radius {base} bins")
print(f"default k_c * xi = {wavenumber_xi(base, fine.shape):.2f}")

# %%
# Radius sweep
# ------------
# The filter radius ``r`` is in rfft bins of the fine grid, which has ``n``
# points of step ``dx / UPSAMPLE``: the cut is the wavenumber
# ``k_c = 2 pi r / (n dx / UPSAMPLE)``, and everything is plotted against
# ``k_c * xi`` (the default radius is 10.6). Noise is white in the Fourier
# plane, so the noise power the filter passes grows with its area, as
# ``r**2``, while the vortex cores live at ``k ~ 1 / xi``: too small a cut
# blurs them.
#
# The recall is the same for all exposures at small ``k_c * xi`` (0.26 to 0.28
# at 1.6, 0.70 to 0.72 at 2.6, 0.83 to 0.87 at 3.2) and falls fast below 3:
# the filter blurs the cores, no exposure helps. Above it the precision falls
# with the radius as soon as the noise matters: at the default radius it is
# 0.98 at full exposure and 0.13 at 0.003 of the range, where the found count
# is nearly eight times the truth.
sweep = {
    f: draw_scores(expose(clean, f), radii, mask=(smoothing, FLOOR), truth=truth, xi=xi)
    for f in FILLS
}
print(
    f"{'fill':>6} {'e-/px':>8} {'radius':>6} {'k_c xi':>7} {'found':>6} "
    f"{'precision':>9} {'recall':>7}"
)
for fill, med in sweep.items():
    electrons = fill * ADC_RANGE / clean.max() * peak
    for r, k, row in zip(radii, kxi, med):
        print(
            f"{fill:6g} {electrons:8.3g} {r:6d} {k:7.2f} {row[FOUND]:6.0f} "
            f"{row[PRECISION]:9.2f} {row[RECALL]:7.2f}"
        )

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
for fill, med in sweep.items():
    electrons = fill * ADC_RANGE / clean.max() * peak
    label = f"{fill:g} ({electrons:.3g} e-/px)"
    axes[0].plot(kxi, med[:, PRECISION], "o-", label=label)
    axes[1].plot(kxi, med[:, RECALL], "o-", label=label)
    axes[2].plot(kxi, med[:, FOUND] / len(truth[1]), "o-", label=label)
axes[2].axhline(1, color="gray", linestyle=":")
for ax, name in zip(axes, ("precision", "recall", "found / true")):
    ax.set_xlabel(r"$k_c\,\xi$")
    ax.set_ylabel(name)
axes[0].legend(title="fill (reference e-/px)", fontsize="small")
plt.show()

# %%
# Without ground truth
# --------------------
# On real data the count is the only number known. Rule: among consecutive
# radii, take the pair where ``|d log N / d log r|`` is the smallest (a
# plateau of the count) and pick its larger radius. Against the best F1,
# which needs the truth: it gives a near-best radius at the exposures 1, 0.1
# and 0.01 (precision and recall within 0.02 of the best F1's) but not at the
# others. At 0.03 it picks ``k_c * xi = 7.4`` where the best is 4.4 (precision
# 0.86 against 0.94), and at 0.003 it picks the low-radius plateau at 2.1,
# where the cores are blurred (recall 0.49 against 0.85). It is a hint to
# compare with the curve, not a recipe.
print(f"{'fill':>6} {'rule':>8} {'k_c xi':>8} {'precision':>9} {'recall':>7}")
for fill, med in sweep.items():
    print_pick(fill, kxi, med, plateau_pick(radii, med[:, FOUND]))

# %%
# The mask does not remove noise vortices
# ---------------------------------------
# At 0.01 of the range and the default radius, the mask's settings do not
# bring the precision back: 738 detections for a truth of 316 with a
# smoothing of 2 healing lengths and a floor of 0 or 0.1. A floor of 0.2 at 1
# healing length cuts the count to 395 but raises the precision only to 0.53,
# and the recall falls to 0.69 with it: the floor removes true and noise
# vortices together. The radius did better (0.89 and 0.93 at
# ``k_c * xi = 3.65``).
masks = [(s, fl) for s in MASK_SMOOTHINGS for fl in MASK_FLOORS]
print(f"{'smoothing':>9} {'floor':>6} {'found':>6} {'precision':>9} {'recall':>7}")
for s, fl in masks:
    row = draw_scores(
        expose(clean, MASK_FILL), [base], mask=(s * xi, fl), truth=truth, xi=xi
    )[0]
    print(
        f"{s:7g} xi {fl:6g} {row[FOUND]:6.0f} {row[PRECISION]:9.2f} {row[RECALL]:7.2f}"
    )

# %%
# Guidance
# --------
# From the numbers above (12-bit, 3 draws, smoothing 2 healing lengths, floor
# 0.1):
#
# * Exposure: at the default radius the precision is 0.98 at 1.0 of the
#   range, 0.88 at 0.1, 0.42 at 0.01 and 0.13 at 0.003. Expose to 0.1 of the
#   range or more when possible.
# * Radius: do not leave the default on dim frames. The best F1 sits at
#   ``k_c * xi`` of 9.0 at 1.0 of the range, 4.4 at 0.1 and 0.03, and 3.65 at
#   0.01 and 0.003. A ``k_c * xi`` of 4 to 5 loses at most 0.03 of the recall
#   from 1.0 down to 0.1.
# * Never go below ``k_c * xi`` of about 3: the recall is 0.83 to 0.87 at 3.2
#   and 0.70 to 0.72 at 2.6 at every exposure, 0.49 to 0.52 at 2.1.
# * Mask: do not count on the floor or the smoothing to remove noise
#   vortices (table above); lower the radius instead.
# * Count curve: compute the count against ``k_c * xi`` on your frame. A fall
#   to a flat stretch means the noise vortices are gone; a flat stretch at a
#   low ``k_c * xi`` (here, 2.1 at 0.003) can also be the blur, so check that
#   ``k_c * xi`` stays above 3.
