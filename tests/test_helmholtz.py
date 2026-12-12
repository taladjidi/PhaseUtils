"""Tests of the velocity of helmholtz_decomp: pixel size and non-finite values."""

import numpy as np

from PhaseUtils import velocity

GRID = 64  # pixels
PERIODS = 4  # periods of the plane wave across the grid
PIXEL_SIZES = (1.0, 0.5)  # unit of length per pixel
# relative, and relative to k0 for the absolute one; velocity() stores float32:
# 2.0e-6 measured on 2026-12-12 at GRID=64, PERIODS=4, both PIXEL_SIZES
TOLERANCE = 1e-5
BEAM_GRID = 256  # pixels
BEAM_WAIST = 8.0  # pixels
BEAM_TILT = 0.3  # rad per pixel


def test_plane_wave_velocity():
    for dx in PIXEL_SIZES:
        k0 = 2 * np.pi * PERIODS / (GRID * dx)
        x = dx * np.arange(GRID)
        field = np.exp(1j * k0 * x)[None, :] * np.ones((GRID, 1), dtype=np.complex128)
        u = velocity.helmholtz_decomp(field, dx=dx)[0]
        assert np.allclose(u[0], k0, rtol=TOLERANCE, atol=TOLERANCE * k0)
        assert np.allclose(u[1], 0, rtol=TOLERANCE, atol=TOLERANCE * k0)


def test_underflowing_tail_is_finite():
    x, y = np.meshgrid(
        np.arange(BEAM_GRID) - BEAM_GRID / 2, np.arange(BEAM_GRID) - BEAM_GRID / 2
    )
    field = (
        np.exp(-(x**2 + y**2) / BEAM_WAIST**2) * np.exp(1j * BEAM_TILT * x)
    ).astype(np.complex64)
    for array in velocity.helmholtz_decomp(field, dx=1.0):
        assert np.isfinite(array).all()
