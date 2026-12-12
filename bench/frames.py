"""Synthetic camera frames: off-axis interferograms of a speckle field.

The field E is a circular complex Gaussian random field whose spectrum is
flat in the disk |k| < K (rad per decimated cell) and zero outside: an
isotropic random wave, whose vortex density is <k^2> / (4 pi) = K^2 / (8 pi)
per cell (Berry & Dennis, Proc. R. Soc. A 456, 2059 (2000)). The frame is
I = OFFSET + DEPTH Re(E exp(i k_c.r)) in 12-bit counts, with the carrier k_c
at im_osc_fast_t's default fringe peak (Ny / 4, Nx / 4) of the rfft2
spectrum, so that im_osc_fast_t(frame) is E on the (Ny / 2, Nx / 2) grid.
"""

import numpy as np

# The live camera's frame (Ny, Nx), a 4K sensor.
SHAPE = (2160, 3840)
# Vortices wanted in the decimated (Ny / 2, Nx / 2) field: the live budget's
# design/native-build.md
VORTICES = 22_000
# Mean count and fringe depth of a 12-bit camera (counts)
OFFSET = 2048.0
DEPTH = 1500.0
# Largest 12-bit count
FULL_SCALE = 4095
SEED = 0


def speckle_radius(shape: tuple[int, int] = SHAPE, vortices: int = VORTICES) -> float:
    """Return K (rad per decimated cell) giving `vortices` on average.

    density K^2 / (8 pi) times the (Ny / 2) (Nx / 2) cells = vortices.
    """
    cells = (shape[0] // 2) * (shape[1] // 2)
    return float(np.sqrt(8 * np.pi * vortices / cells))


def interferogram(
    shape: tuple[int, int] = SHAPE, vortices: int = VORTICES, seed: int = SEED
) -> np.ndarray:
    """Return a (Ny, Nx) uint16 off-axis interferogram of a speckle field.

    Args:
        shape (tuple): (Ny, Nx), multiples of 4.
        vortices (int): Mean vortex count of the decimated field.
        seed (int): The random generator's seed.

    Returns:
        np.ndarray: (Ny, Nx) uint16 counts in [0, FULL_SCALE].
    """
    ny, nx = shape
    rng = np.random.default_rng(seed)
    # bins of the frame's rfft2: K per decimated cell is K / 2 per pixel
    rows = np.fft.fftfreq(ny)[:, None]
    cols = np.fft.rfftfreq(nx)[None, :]
    radius = speckle_radius(shape, vortices) / 2 / (2 * np.pi)
    carrier = (ny // 4 / ny, nx // 4 / nx)
    band = (rows - carrier[0]) ** 2 + (cols - carrier[1]) ** 2 < radius**2
    spectrum = np.zeros(band.shape, dtype=np.complex128)
    count = int(band.sum())
    spectrum[band] = rng.normal(size=count) + 1j * rng.normal(size=count)
    fringes = np.fft.irfft2(spectrum, s=shape)
    fringes *= DEPTH / (4 * fringes.std())
    return np.clip(np.round(OFFSET + fringes), 0, FULL_SCALE).astype(np.uint16)
