"""Tests of helmholtz_decomp against closed forms: plane wave, gradient flow, vortex."""

import numpy as np
import pytest
from velocity_backends import host, on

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
ODD_EVEN_SHAPES = ((64, 64), (64, 65), (65, 64), (65, 65))  # pixels (rows, columns)
# relative to k0; velo - v_inc - v_comp is float32 rounding: 7.6e-8 measured
# on 2026-12-12 on numpy, cupy and MLX at ODD_EVEN_SHAPES and PIXEL_SIZES
SPLIT_TOLERANCE = 1e-6
BUMP_SHAPES = ((128, 128), (127, 129))  # pixels (rows, columns)
BUMP_AMPLITUDE = 2.0  # rad, phase exp(-r^2 / w^2) * amplitude
BUMP_WAIST = 12.0  # pixels
BUMP_PIXEL_SIZES = (1.0, 0.25)  # unit of length per pixel
# relative to max |grad phase|, measured on 2026-12-12 at BUMP_*: max |v_inc|
# 8.2e-4 and max |v_comp - grad phase| 5.4e-3 (central differences of
# velocity(), O((dx / w)^2))
BUMP_INC_TOLERANCE = 2e-3
BUMP_COMP_TOLERANCE = 1e-2
VORTEX_WAIST = 20.0  # pixels, field (x + i y) exp(-r^2 / w^2)
VORTEX_OFFSET = 0.25  # pixels, core off the pixel grid
# compressible / total energy: 5.7e-4 measured on 2026-12-12 on BUMP_SHAPES
VORTEX_COMP_FRACTION = 5e-3
VORTEX_CORE = 5.0  # pixels, radius of the core's O(1) lattice error
# max |v_inc - exp(-r^2 / w^2) (-y, x) / r| out of the core and the edge
# pixels, relative to its max: 2.8e-2 measured on 2026-12-12 on BUMP_SHAPES
# (the core's error spread by the projection)
VORTEX_INC_TOLERANCE = 5e-2


def test_plane_wave_velocity(backend):
    for dx in PIXEL_SIZES:
        k0 = 2 * np.pi * PERIODS / (GRID * dx)
        x = dx * np.arange(GRID)
        field = np.exp(1j * k0 * x)[None, :] * np.ones((GRID, 1), dtype=np.complex128)
        u = host(velocity.helmholtz_decomp(on(field, backend), dx=dx)[0])
        assert np.allclose(u[0], k0, rtol=TOLERANCE, atol=TOLERANCE * k0)
        assert np.allclose(u[1], 0, rtol=TOLERANCE, atol=TOLERANCE * k0)


def test_underflowing_tail_is_finite(backend):
    x, y = np.meshgrid(
        np.arange(BEAM_GRID) - BEAM_GRID / 2, np.arange(BEAM_GRID) - BEAM_GRID / 2
    )
    field = (
        np.exp(-(x**2 + y**2) / BEAM_WAIST**2) * np.exp(1j * BEAM_TILT * x)
    ).astype(np.complex64)
    for array in velocity.helmholtz_decomp(on(field, backend), dx=1.0):
        assert np.isfinite(host(array)).all()


def test_plane_wave_is_incompressible_on_odd_and_even_shapes(backend):
    # the uniform flow is the k = 0 mode, divergence and curl free: in v_inc
    for sy, sx in ODD_EVEN_SHAPES:
        for dx in PIXEL_SIZES:
            k0 = 2 * np.pi * PERIODS / (sx * dx)
            x = dx * np.arange(sx)
            field = np.exp(1j * k0 * x)[None, :] * np.ones((sy, 1), dtype=np.complex128)
            velo, v_inc, v_comp = (
                host(a) for a in velocity.helmholtz_decomp(on(field, backend), dx=dx)
            )
            assert v_inc.shape == v_comp.shape == (2, sy, sx)
            assert np.allclose(v_inc[0], k0, rtol=TOLERANCE, atol=0)
            assert np.allclose(v_inc[1], 0, atol=TOLERANCE * k0)
            assert np.allclose(v_comp, 0, atol=TOLERANCE * k0)
            assert np.allclose(velo, v_inc + v_comp, rtol=0, atol=SPLIT_TOLERANCE * k0)


def test_gaussian_phase_gradient_is_compressible(backend):
    for shape in BUMP_SHAPES:
        for dx in BUMP_PIXEL_SIZES:
            centre = np.array([shape[0] // 2, shape[1] // 2])[:, None, None]
            y, x = (np.indices(shape) - centre) * dx
            waist = BUMP_WAIST * dx
            phase = BUMP_AMPLITUDE * np.exp(-(x**2 + y**2) / waist**2)
            grad = np.array([x, y]) * (-2 * phase / waist**2)
            scale = np.hypot(grad[0], grad[1]).max()
            _, v_inc, v_comp = (
                host(a)
                for a in velocity.helmholtz_decomp(
                    on(np.exp(1j * phase), backend), dx=dx
                )
            )
            assert np.abs(v_inc).max() < BUMP_INC_TOLERANCE * scale
            assert np.abs(v_comp - grad).max() < BUMP_COMP_TOLERANCE * scale


def test_vortex_is_incompressible(backend):
    # sqrt(rho) v = exp(-r^2 / w^2) (-y, x) / r has zero divergence
    for sy, sx in BUMP_SHAPES:
        centre = np.array([sy / 2 - 0.5, sx / 2 - 0.5]) + VORTEX_OFFSET
        y, x = np.indices((sy, sx)) - centre[:, None, None]
        field = (x + 1j * y) * np.exp(-(x**2 + y**2) / VORTEX_WAIST**2)
        _, v_inc, v_comp = velocity.helmholtz_decomp(on(field, backend))
        comp, inc = velocity.energy(v_comp, v_inc)
        assert comp < VORTEX_COMP_FRACTION * (comp + inc)
        r2 = x**2 + y**2
        exact = np.exp(-r2 / VORTEX_WAIST**2) * np.array([-y, x]) / np.sqrt(r2)
        kept = r2 > VORTEX_CORE**2
        kept[[0, -1], :] = kept[:, [0, -1]] = False
        error = np.abs(host(v_inc) - exact)[:, kept].max()
        assert error < VORTEX_INC_TOLERANCE * np.abs(exact).max()


def test_helmholtz_plot_smoke():
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend("Agg")
    x = np.arange(GRID)[None, :] * np.ones((GRID, 1))
    field = np.exp(1j * 0.3 * x)
    velocity.helmholtz_decomp(field, plot=True)
    plt.close("all")
