"""
SLM patterns and dithering
==========================

The pattern functions of :mod:`PhaseUtils.SLM` draw on an ``(m, n)`` pixel grid
indexed ``(i, j)``: :func:`PhaseUtils.SLM.mgrid` the indices,
:func:`PhaseUtils.SLM.disk`, :func:`PhaseUtils.SLM.circle` and
:func:`PhaseUtils.SLM.checkerboard` amplitude masks,
:func:`PhaseUtils.SLM.hyper_gaussian` a beam profile,
:func:`PhaseUtils.SLM.vortex` and :func:`PhaseUtils.SLM.lens` phase masks
wrapped to (-pi, pi], and :func:`PhaseUtils.SLM.error_diffusion_dithering`
quantizes a grey image to integers. The disk, vortex, lens and dithering are
checked here against their closed forms; the other patterns are drawn.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.SLM import (
    checkerboard,
    circle,
    disk,
    error_diffusion_dithering,
    hyper_gaussian,
    lens,
    mgrid,
    vortex,
)

# Pattern size (rows, columns), px.
SHAPE = (128, 192)
# Disk radius and circle radius, px.
RADIUS = 40
# Hyper-Gaussian order (dimensionless).
ORDER = 4
# Vortex centre (i, j), px, and topological charge.
VORTEX_CENTRE = (50.5, 90.5)
CHARGE = 3
# Lens focal length, m; pixel pitch, m; wavelength, m.
FOCAL = 0.5
PITCH = 8e-6
WAVELENGTH = 780e-9
# Two pixels (i, j) on one row of the lens, px.
LENS_PIXELS = ((20, 30), (20, 150))
# Checkerboard square size, px.
SQUARE = 16
# Tolerance on the vortex phase, rad: float64 arctan2, measured on the CPU
# backend: 2.4e-16.
VORTEX_TOLERANCE = 1e-15
# Tolerance on the lens phase difference, rad: float64, measured on the CPU
# backend: 2.4e-16.
LENS_TOLERANCE = 1e-15
# Tolerance on the dithered mean, grey levels: measured on the CPU backend:
# 3.2e-4.
DITHER_TOLERANCE = 1e-3
# A grey level halfway between two integers: plain rounding moves its mean by
# 0.5, error diffusion keeps it (measured on the CPU backend: 0.0 on SHAPE).
HALF_GREY = 127.5
# Rad per turn.
TAU = 2 * np.pi
# The image's mean level and the amplitudes of its ramp and of its wave, as
# fractions of the full scale.
MEAN_LEVEL = 0.5
RAMP_AMPLITUDE = 0.25
WAVE_AMPLITUDE = 0.25
# The 8-bit full scale, DN.
FULL_LEVEL = 255


def wrap(phase: np.ndarray | float) -> np.ndarray:
    """Return phase wrapped to (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(phase, dtype=np.float64)))


def smooth_image(shape: tuple[int, int]) -> np.ndarray:
    """Return a smooth float32 ramp-and-wave image in [0, 255]."""
    y, x = np.indices(shape, dtype=np.float64)
    image = (
        MEAN_LEVEL
        + RAMP_AMPLITUDE * x / shape[1]
        + WAVE_AMPLITUDE * np.sin(TAU * y / shape[0])
    )
    return (FULL_LEVEL * image).astype(np.float32)


# %%
# Disk and indices
# ----------------
# :func:`~PhaseUtils.SLM.disk` is ``value`` where the distance to
# ``(m / 2, n / 2)`` is strictly below the radius, so its sum over ``value``
# is the number of such pixels, counted here with :func:`~PhaseUtils.SLM.mgrid`.
ii, jj = mgrid(*SHAPE)
count = int(
    np.count_nonzero((ii - SHAPE[0] / 2) ** 2 + (jj - SHAPE[1] / 2) ** 2 < RADIUS**2)
)
disk_mask = disk(*SHAPE, RADIUS)
print(f"disk: {int(disk_mask.sum()) // 255} px, expected {count} px")
assert int(disk_mask.sum()) == 255 * count

# %%
# Vortex
# ------
# :func:`~PhaseUtils.SLM.vortex` is ``ll * arctan2(j' - j, i' - i)`` wrapped
# to (-pi, pi]: the difference to that, wrapped, is rounding.
vortex_mask = vortex(*SHAPE, *VORTEX_CENTRE, CHARGE)
expected = CHARGE * np.arctan2(jj - VORTEX_CENTRE[1], ii - VORTEX_CENTRE[0])
error = np.abs(wrap(vortex_mask - expected)).max()
print(f"vortex: largest error {error:.1e} rad")
assert error < VORTEX_TOLERANCE

# %%
# Lens
# ----
# :func:`~PhaseUtils.SLM.lens` is ``pi r^2 / (wvl f)`` wrapped, with ``r`` the
# distance to ``(m / 2, n / 2)`` times the pitch. On one row the phase
# difference of two pixels is ``pi (x1^2 - x2^2) / (wvl f)`` modulo 2 pi.
lens_mask = lens(*SHAPE, FOCAL, PITCH, WAVELENGTH)
(i1, j1), (i2, j2) = LENS_PIXELS
x1, x2 = (j1 - SHAPE[1] / 2) * PITCH, (j2 - SHAPE[1] / 2) * PITCH
expected = np.pi * (x1**2 - x2**2) / (WAVELENGTH * FOCAL)
error = abs(wrap(float(lens_mask[i1, j1]) - float(lens_mask[i2, j2]) - expected))
print(f"lens: phase difference error {error:.1e} rad")
assert error < LENS_TOLERANCE

# %%
# Dithering
# ---------
# :func:`~PhaseUtils.SLM.error_diffusion_dithering` rounds each pixel to an
# integer and pushes the error to its neighbours, so the output is integer
# valued and its mean is the input's, up to the error lost at the borders.
image = smooth_image(SHAPE)
dithered = error_diffusion_dithering(image)
error = abs(float(dithered.mean()) - float(image.mean()))
print(f"dithering: mean error {error:.1e} grey levels")
assert np.array_equal(dithered, np.round(dithered))
assert error < DITHER_TOLERANCE
# On a uniform half grey, plain rounding would be off by 0.5 grey level.
half = np.full(SHAPE, HALF_GREY)
half_error = abs(float(error_diffusion_dithering(half).mean()) - HALF_GREY)
print(f"dithering a uniform {HALF_GREY}: mean error {half_error:.1e}")
assert half_error < DITHER_TOLERANCE

# %%
# The patterns
# ------------
panels = (
    ("disk", disk_mask),
    ("circle", circle(*SHAPE, RADIUS, 12)),
    ("hyper_gaussian", hyper_gaussian(*SHAPE, RADIUS, ORDER)),
    ("checkerboard", checkerboard(*SHAPE, SQUARE)),
    ("vortex", vortex_mask),
    ("lens", lens_mask),
    ("image", image),
    ("dithered", dithered),
)
fig, axes = plt.subplots(2, 4, figsize=(12, 6.5), constrained_layout=True)
for ax, (name, data) in zip(axes.ravel(), panels):
    ax.imshow(data, cmap="twilight" if name in ("vortex", "lens") else "gray")
    ax.set_title(name)
    ax.axis("off")
plt.show()
