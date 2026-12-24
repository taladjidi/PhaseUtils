"""Closed-form tests of PhaseUtils.velocity on numpy, cupy and MLX: radial
profiles, velocity, energies, drag force and the correlation / Bessel chain."""

import numpy as np
import pytest
from conftest import BACKEND_OF
from scipy import fft
from velocity_backends import SUM_TOLERANCE, host, library, on

from PhaseUtils import velocity
from PhaseUtils.kernels import Backend, kernels_of
from PhaseUtils.kernels import velocity as flow

PROFILE_SIZES = (4, 5, 64, 65)  # pixels, even and odd

UNIT_SPACING = 1.0  # unit of length per pixel
VELOCITY_GRID = 64  # pixels
PIXEL_SIZES = (0.5, 1.0, 2.0)  # unit of length per pixel
# relative; velocity() stores float32: 2.7e-6 measured on 2026-12-12 for
# steps of 0.5, 0.99 and 1.2 pi per pixel and every PIXEL_SIZES
VELOCITY_TOLERANCE = 1e-5
PLANE_WAVE = (0.3, -0.2)  # rad per pixel, (kx, ky) of the sign test

VORTEX_SHAPES = ((128, 128), (127, 129))  # pixels (rows, columns)
VORTEX_OFFSET = 0.25  # pixels, core off the pixel grid
VORTEX_MIN_RADIUS = 2.0  # pixels, the core's lattice error is O(1)
# |v - (-y, x) / r^2| / |v| * r^2, the central difference's error
# dx^2 / 6 * d3(theta) of exact phase steps, interior pixels: 0.375 measured
# on 2026-12-12 at VORTEX_SHAPES (cupy, numpy and MLX alike)
VORTEX_LATTICE = 0.5

SPECKLE_SHAPES = ((128, 160), (97, 131))  # pixels
SPECKLE_K = (0.5, 0.8)  # rad per pixel, radius of the speckle's spectrum
# device - numpy relative to the peak, velocity and helmholtz_decomp:
# DEVICE_TOLERANCE measured on 2026-12-12 at SPECKLE_SHAPES (cupy on an
# RTX 3050, MLX on an M3 Max)
DEVICE_TOLERANCE = 2e-6

SPECTRUM_GRID = (64, 65)  # pixels, (rows, columns)
SPECTRUM_MODE = 5  # periods of the cosine across the columns
PARSEVAL_GRIDS = (SPECTRUM_GRID, (64, 64))  # pixels, without and with a Nyquist column
RING_GRIDS = ((64, 128), (128, 64))  # pixels, (rows, columns), wide and tall
RING = 5  # |k| = RING * 2 pi / (min(grid) pixels) of the plane waves
NODE = (3, 4)  # pixel (row, column) of the signed-zero node
NODE_GRID = (8, 9)  # pixels
SIGNED_ZEROS = (complex(-0.0, 0.0), complex(0.0, -0.0), complex(-0.0, -0.0))

DRAG_STACK = 3  # planes of the stacked drag force test

GAUSSIAN_WAIST = 1.0  # m, psi = exp(-r^2 / (2 w^2))
CORRELATION_PIXEL = 0.1  # m
CORRELATION_SHAPES = ((128, 128), (96, 160), (101, 99))  # pixels
CROSS_SHIFT = (0.7, -0.4)  # m, (x, y) shift of the second Gaussian
WAVENUMBERS = np.array([0.5, 1.0, 2.0, 3.0]) / GAUSSIAN_WAIST  # rad/m
# relative to the peak; measured on 2026-12-12 at the shapes and pixel size
# above (truncation of the Gaussian at the grid edge): auto 2.2e-6, cross 1.5e-5
CORRELATION_TOLERANCE = 1e-4
# relative to E(k) at each WAVENUMBERS: 2.5e-5 measured, same configuration
SPECTRUM_TOLERANCE = 3e-4
# relative to max E(k), the float32 sum of Metal's bessel_reduce (MLX): 6.1e-7
# measured on 2026-12-12 on an M3 Max, same configuration; float64 elsewhere
BESSEL_SUM_TOLERANCE = {"numpy": 0.0, "cupy": 0.0, "mlx": 1e-5}
# pixels: the least lag whose square is past int32 (46340^2 < 2^31 - 1 < 46341^2)
INT32_LAG = 46341
# (rows, columns) of lazy MLX arrays past a device kernel's int32 indices
# (kernels/velocity.py LIMIT = 2^31 - 1): a spectrum of 65536 x 32769 points a
# plane; a correlation of 65536 x 32769 points; one of 32768 x 32768, folded to
# 16385^2 lags in 262177 chunks of 1024, times 8192 wavenumbers
SPECTRUM_PAST_INT32 = (65536, 65536)
CORRELATION_PAST_INT32 = (65536, 32769)
CHUNKED_CORRELATION = (32768, 32768)
CHUNKED_WAVENUMBERS = 8192
# midpoints of a uniform k grid up to 6 / w, the Gaussian spectrum's tail
HANKEL_STEP = 0.05 / GAUSSIAN_WAIST  # rad/m
HANKEL_K = (np.arange(120) + 0.5) * HANKEL_STEP
HANKEL_R = np.linspace(0, 3, 13) * GAUSSIAN_WAIST  # m
# absolute on g(r) / g(0) <= 1: CORR_REDUCE_TOLERANCE measured on 2026-12-12
CORR_REDUCE_TOLERANCE = 1e-3


@pytest.mark.parametrize("n", PROFILE_SIZES)
@pytest.mark.parametrize("offset", [(0.0, 0.0), (-0.5, -0.5), (1.3, -0.3)])
def test_az_sum_total_is_image_sum(backend, n, offset):
    center = (n // 2 + offset[0], n // 2 + offset[1])
    image = np.random.default_rng(n).random((n, n))
    profile = velocity.az_sum(on(image, backend), center)
    assert library(profile) == backend
    assert host(profile).sum() == pytest.approx(image.sum(), rel=SUM_TOLERANCE[backend])
    ones = velocity.az_sum(on(np.ones((n, n)), backend), center)
    assert host(ones).sum() == n * n
    again = host(velocity.az_sum(on(image, backend), center))
    if backend == "numpy":
        assert np.array_equal(host(profile), again)
    else:  # atomic adds: the order, so the last bit, changes between calls
        assert np.allclose(host(profile), again, rtol=SUM_TOLERANCE[backend], atol=0)


@pytest.mark.parametrize("n", PROFILE_SIZES)
def test_az_avg_of_ones(backend, n):
    ones = on(np.ones((n, n)), backend)
    profile = host(velocity.az_avg(ones, (n // 2, n // 2)))
    assert np.array_equal(profile, np.ones_like(profile))
    # no pixel lies within 0.5 of a pixel corner: bin 0 is empty and gives 0
    profile = host(velocity.az_avg(ones, (n // 2 - 0.5, n // 2 - 0.5)))
    assert profile[0] == 0
    assert np.array_equal(profile[1:], np.ones_like(profile[1:]))


@pytest.mark.parametrize("dx", PIXEL_SIZES)
@pytest.mark.parametrize(
    "step, expected_step",
    [
        (0.5 * np.pi, 0.5 * np.pi),
        (0.99 * np.pi, 0.99 * np.pi),
        # above pi per pixel the wrapped step aliases to step - 2 pi
        (1.2 * np.pi, -0.8 * np.pi),
    ],
)
@pytest.mark.parametrize("given", ["phase", "field"])
def test_velocity_plane_wave(backend, dx, step, expected_step, given):
    k = step / dx
    expected = expected_step / dx
    x = dx * np.arange(VELOCITY_GRID)
    field = np.exp(1j * k * x)[None, :] * np.ones((VELOCITY_GRID, 1))
    for axis, transposed in ((0, field), (1, field.T)):
        given_array = np.angle(transposed) if given == "phase" else transposed
        u = velocity.velocity(on(given_array, backend), dx)
        assert library(u) == backend
        u = host(u)
        assert u.shape == (2, VELOCITY_GRID, VELOCITY_GRID)
        assert np.allclose(u[axis], expected, rtol=VELOCITY_TOLERANCE, atol=0)
        assert np.allclose(u[1 - axis], 0, atol=VELOCITY_TOLERANCE * abs(expected))


def test_velocity_sign_is_the_wave_vector(backend):
    # exp(i (kx x + ky y)), x the column and y the row index: v = +(kx, ky)
    y, x = np.indices((VELOCITY_GRID, VELOCITY_GRID + 1))
    kx, ky = PLANE_WAVE
    field = np.exp(1j * (kx * x + ky * y))
    for given in (field, np.angle(field)):
        u = host(velocity.velocity(on(given, backend)))
        assert np.allclose(u[0], kx, rtol=VELOCITY_TOLERANCE, atol=0)
        assert np.allclose(u[1], ky, rtol=VELOCITY_TOLERANCE, atol=0)


@pytest.mark.parametrize("shape", VORTEX_SHAPES)
def test_vortex_flow_is_one_over_r(backend, shape):
    # psi = (x + i y) exp(-r^2 / w^2): v = (-y, x) / r^2 at every r > 0
    sy, sx = shape
    centre = np.array([sy / 2 - 0.5, sx / 2 - 0.5]) + VORTEX_OFFSET
    y, x = np.indices(shape) - centre[:, None, None]
    r2 = x**2 + y**2
    field = (x + 1j * y) * np.exp(-r2 / (sx / 6) ** 2)
    u = host(velocity.velocity(on(field, backend)))
    inner = np.zeros(shape, dtype=bool)
    inner[1:-1, 1:-1] = True  # np.gradient's one-sided edges are first order
    kept = inner & (r2 > VORTEX_MIN_RADIUS**2)
    error = np.hypot(*(u - np.array([-y, x]) / r2))[kept]
    assert (error * r2[kept] ** 1.5).max() < VORTEX_LATTICE


@pytest.mark.parametrize("shape, k_max", tuple(zip(SPECKLE_SHAPES, SPECKLE_K)))
def test_device_is_numpy(backend, shape, k_max):
    rng = np.random.default_rng(shape[0])
    spectrum = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    k2 = (2 * np.pi * fft.fftfreq(shape[0]))[:, None] ** 2 + (
        2 * np.pi * fft.fftfreq(shape[1])
    )[None, :] ** 2
    field = fft.ifft2(np.where(k2 < k_max**2, spectrum, 0)).astype(np.complex64)
    field /= np.abs(field).max()
    for given in (field, np.angle(field)):
        expected = velocity.velocity(given)
        got = host(velocity.velocity(on(given, backend)))
        assert np.abs(got - expected).max() < DEVICE_TOLERANCE * np.abs(expected).max()
    expected = velocity.helmholtz_decomp(field)
    got = velocity.helmholtz_decomp(on(field, backend))
    for e, g in zip(expected, got):
        assert library(g) == backend
        assert host(g).dtype == np.float32
        assert np.abs(host(g) - e).max() < DEVICE_TOLERANCE * np.abs(e).max()


@pytest.mark.parametrize("shape", PARSEVAL_GRIDS)
def test_energy_parseval(backend, shape):
    u_comp, u_inc = np.random.default_rng(0).random((2, 2, *shape))
    pixels = shape[0] * shape[1]
    spectral = [np.sum(np.abs(fft.fft2(u)) ** 2) / pixels for u in (u_comp, u_inc)]
    energies = velocity.energy(on(u_comp, backend), on(u_inc, backend))
    assert energies == pytest.approx(spectral, rel=SUM_TOLERANCE[backend])
    spectra = velocity.energy_spectrum(on(u_comp, backend), on(u_inc, backend))
    for spectrum, total in zip(spectra, spectral):
        assert host(spectrum).sum() == pytest.approx(total, rel=SUM_TOLERANCE[backend])


def test_energy_of_uniform_flow(backend):
    k0 = 0.7  # rad per unit of length
    u = np.zeros((2, *SPECTRUM_GRID))
    u[0] = k0
    pixels = SPECTRUM_GRID[0] * SPECTRUM_GRID[1]
    assert velocity.energy(on(u, backend), on(2 * u, backend)) == pytest.approx(
        (k0**2 * pixels, 4 * k0**2 * pixels), rel=SUM_TOLERANCE[backend]
    )


def test_energy_spectrum_of_a_cosine(backend):
    ny, nx = SPECTRUM_GRID
    u = np.zeros((2, ny, nx))
    u[0] = np.cos(2 * np.pi * SPECTRUM_MODE * np.arange(nx) / nx)[None, :]
    spectrum = host(velocity.energy_spectrum(on(u, backend), on(u, backend))[0])
    # the modes kx = +/- SPECTRUM_MODE fill ring SPECTRUM_MODE with sum u^2
    expected = np.zeros_like(spectrum)
    expected[SPECTRUM_MODE] = ny * nx / 2
    tolerance = SUM_TOLERANCE[backend] * ny * nx
    assert np.allclose(spectrum, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("grid", RING_GRIDS)
@pytest.mark.parametrize("axis", (0, 1))  # the wave along y, then along x
def test_energy_spectrum_rings_are_physical(backend, grid, axis):
    periods = RING * grid[axis] // min(grid)  # the same |k| on both axes
    phase = 2 * np.pi * periods * np.indices(grid)[axis] / grid[axis]
    u = np.zeros((2, *grid))
    u[0] = np.cos(phase)
    spectrum = host(velocity.energy_spectrum(on(u, backend), on(u, backend))[0])
    pixels = grid[0] * grid[1]
    expected = np.zeros_like(spectrum)
    expected[RING] = pixels / 2
    tolerance = SUM_TOLERANCE[backend] * pixels
    assert np.allclose(spectrum, expected, rtol=0, atol=tolerance)


@pytest.mark.parametrize("node", SIGNED_ZEROS)
def test_gradient_at_a_signed_zero_node(node):
    field = np.ones(NODE_GRID, np.complex64)
    field[NODE] = 0
    expected = velocity.velocity(field)
    field[NODE] = node
    assert np.array_equal(velocity.velocity(field), expected)


def test_energy_spectrum_refuses_a_field():
    with pytest.raises(TypeError):
        velocity.energy_spectrum(np.ones((2, 4, 4), np.complex64), np.ones((2, 4, 4)))


def test_drag_force_of_a_linear_potential(backend):
    # F = -sum I grad U = -(I sum, 0) for U = x and a uniform I
    ny, nx = SPECTRUM_GRID
    potential = np.broadcast_to(np.arange(nx, dtype=np.float64), (ny, nx))
    force = velocity.drag_force(on(np.ones((ny, nx)), backend), on(potential, backend))
    assert library(force) == backend
    assert np.allclose(host(force), [-ny * nx, 0], rtol=SUM_TOLERANCE[backend])
    stack = np.arange(1, DRAG_STACK + 1)[:, None, None] * np.ones((ny, nx))
    forces = host(velocity.drag_force(on(stack, backend), on(potential, backend)))
    assert forces.shape == (DRAG_STACK, 2)
    expected = np.stack(
        [-np.arange(1, DRAG_STACK + 1) * ny * nx, np.zeros(DRAG_STACK)], 1
    )
    assert np.allclose(forces, expected, rtol=SUM_TOLERANCE[backend])


def test_drag_force_of_a_tilted_potential(backend):
    # F = -sum I grad U = -(N, 2 N) for U = x + 2 y and I = 1, N pixels
    ny, nx = SPECTRUM_GRID
    y, x = np.indices(SPECTRUM_GRID)
    psi = on(np.ones(SPECTRUM_GRID), backend)
    rising = (x + 2 * y).astype(np.float64)
    falling = ((nx - 1 - x) + 2 * (ny - 1 - y)).astype(np.uint16)
    for potential, sign in ((rising, -1), (falling, 1)):
        force = host(velocity.drag_force(psi, on(potential, backend)))
        expected = sign * ny * nx * np.array([1, 2])
        assert np.allclose(force, expected, rtol=SUM_TOLERANCE[backend])


def test_drag_force_refuses_a_field():
    with pytest.raises(TypeError):
        velocity.drag_force(np.ones((4, 4), np.complex64), np.ones((4, 4)))


def centred_axis(n, d):
    return (np.arange(n) - n // 2) * d


def gaussian(shape, d, shift=(0.0, 0.0)):
    x = centred_axis(shape[1], d)[None, :] - shift[0]
    y = centred_axis(shape[0], d)[:, None] - shift[1]
    return np.exp(-(x**2 + y**2) / (2 * GAUSSIAN_WAIST**2))


def gaussian_correlation(shape, d, shift=(0.0, 0.0)):
    """C(r) = pi w^2 exp(-|r - shift|^2 / (4 w^2)) on the lags of the output."""
    lx = (np.arange(2 * shape[1] - 1) - (shape[1] - 1)) * d - shift[0]
    ly = (np.arange(2 * shape[0] - 1) - (shape[0] - 1)) * d - shift[1]
    r2 = lx[None, :] ** 2 + ly[:, None] ** 2
    return np.pi * GAUSSIAN_WAIST**2 * np.exp(-r2 / (4 * GAUSSIAN_WAIST**2))


@pytest.mark.parametrize("shape", CORRELATION_SHAPES)
def test_gaussian_auto_correlation_and_spectrum(backend, shape):
    d = CORRELATION_PIXEL
    corr = velocity.auto_correlate(on(gaussian(shape, d), backend), d)
    assert library(corr) == backend
    peak = np.pi * GAUSSIAN_WAIST**2
    assert corr.shape == (2 * shape[0] - 1, 2 * shape[1] - 1)
    assert np.abs(host(corr) - gaussian_correlation(shape, d)).max() < (
        CORRELATION_TOLERANCE * peak
    )
    k = WAVENUMBERS
    # E(k) = k / (2 pi) |psi_k|^2, psi_k = 2 pi w^2 exp(-k^2 w^2 / 2)
    psi_k = 2 * np.pi * GAUSSIAN_WAIST**2 * np.exp(-(k**2) * GAUSSIAN_WAIST**2 / 2)
    expected = k / (2 * np.pi) * psi_k**2
    spectrum = velocity.bessel_reduce(k, corr, d)
    assert library(spectrum) == backend
    atol = BESSEL_SUM_TOLERANCE[backend] * expected.max()
    assert np.allclose(host(spectrum), expected, rtol=SPECTRUM_TOLERANCE, atol=atol)


@pytest.mark.parametrize("shape", CORRELATION_SHAPES)
def test_shifted_gaussian_cross_correlation(backend, shape):
    d = CORRELATION_PIXEL
    corr = velocity.cross_correlate(
        on(gaussian(shape, d), backend), on(gaussian(shape, d, CROSS_SHIFT), backend), d
    )
    expected = gaussian_correlation(shape, d, CROSS_SHIFT)
    assert np.abs(host(corr) - expected).max() < CORRELATION_TOLERANCE * expected.max()


def test_cross_correlate_refuses_different_shapes():
    with pytest.raises(ValueError):
        velocity.cross_correlate(np.ones((4, 5)), np.ones((5, 4)))


@pytest.mark.parametrize("n", (32, 33))
@pytest.mark.parametrize("d", (0.5, 1.0))
def test_bessel_reduce_of_a_delta(backend, n, d):
    corr = np.zeros((n, n))
    corr[n // 2, n // 2] = 1
    k = WAVENUMBERS
    # one sample at r = 0, where J0 = 1
    expected = d**2 * k / (2 * np.pi)
    got = host(velocity.bessel_reduce(k, on(corr, backend), d))
    assert np.allclose(got, expected, rtol=SUM_TOLERANCE[backend])


def test_bessel_reduce_past_an_int32_lag(backend):
    # a delta at the zero lag of a 1 x (2 INT32_LAG + 1) correlation: the far
    # lags' J0 must be finite for 0 J0 to vanish
    corr = np.zeros((1, 2 * INT32_LAG + 1))
    corr[0, INT32_LAG] = 1
    k = WAVENUMBERS
    expected = k / (2 * np.pi)
    got = host(velocity.bessel_reduce(k, on(corr, backend), UNIT_SPACING))
    assert np.allclose(got, expected, rtol=SUM_TOLERANCE[backend])


def test_device_kernels_refuse_int32_overflows():
    # lazy MLX arrays: refused before anything is allocated
    mx = pytest.importorskip("mlx.core")
    rows, cols = SPECTRUM_PAST_INT32
    spectrum = mx.zeros((2, rows, cols // 2 + 1), mx.complex64)
    with pytest.raises(ValueError, match="a spectrum's plane"):
        flow.longitudinal(spectrum, cols)
    corr = mx.zeros(CORRELATION_PAST_INT32, mx.float32)
    with pytest.raises(ValueError, match="the correlation"):
        velocity.bessel_reduce(WAVENUMBERS, corr, UNIT_SPACING)
    corr = mx.zeros(CHUNKED_CORRELATION, mx.float32)
    k = np.ones(CHUNKED_WAVENUMBERS)
    with pytest.raises(ValueError, match="wavenumbers times chunks"):
        velocity.bessel_reduce(k, corr, UNIT_SPACING)


def _no_launch(*args, **kwargs):
    raise AssertionError("launched before the size guard")


def test_bessel_sum_guard_runs_before_any_launch(backend, monkeypatch):
    if backend == "numpy":
        pytest.skip("device kernels only")
    dev = kernels_of(Backend(BACKEND_OF[backend]))
    monkeypatch.setattr(dev, "launch", _no_launch)
    corr = on(np.zeros((1, 1)), backend)
    k = np.ones(CHUNKED_WAVENUMBERS)
    with pytest.raises(ValueError, match="wavenumbers times chunks"):
        flow.device_bessel_sum(dev, corr, CHUNKED_CORRELATION, UNIT_SPACING, k)


@pytest.mark.parametrize("shape", CORRELATION_SHAPES)
def test_corr_reduce_of_gaussians(backend, shape):
    # C = pi w^2 exp(-r^2 / (4 w^2)): g(r) / g(0) = exp(-r^2 / (4 w^2))
    d = CORRELATION_PIXEL
    g = gaussian(shape, d)
    got = velocity.corr_reduce(HANKEL_K, HANKEL_R, on(np.stack([g, g]), backend), d)
    assert library(got) == backend
    expected = np.exp(-(HANKEL_R**2) / (4 * GAUSSIAN_WAIST**2))
    assert np.abs(host(got) - expected).max() < CORR_REDUCE_TOLERANCE


def test_ck_takes_device_vortices(backend):
    # a lattice of alternating charges: each vortex's nearest is opposite
    y, x = np.indices((8, 8))
    charges = (-1.0) ** (x + y).ravel()
    vortices = np.stack([x.ravel(), y.ravel(), charges], 1)
    assert velocity.ck(on(vortices, backend), 1) == 0.0
    vortices[:, 2] = 1
    assert velocity.ck(on(vortices, backend), 1) == 1.0


SMOOTH_SHAPE = (48, 80)  # pixels, (rows, columns)
SMOOTH_SPACING = 0.5  # unit of length per pixel, the SMOOTH_SHAPE tests
RECTANGLE_SEED = 3  # seed of the rectangle test's random image
SMOOTH_AMPLITUDE = 1.7  # uniform |psi|
SMOOTH_K = np.linspace(0.2, 2.0, 12)  # rad/m
# relative to the spectrum's peak, float32 round-off: measured on 2026-12-12
# at SMOOTH_SHAPE on numpy and MLX
KINETIC_TOLERANCE = 1e-4
# incompressible / compressible total of a pure gradient flow: 6e-4 measured
# by REVIEW-2026-12-12.md for a Gaussian phase
GRADIENT_FLOW_LEAK = 1e-3
# compressible / incompressible total of one vortex, uniform density: measured
# on 2026-12-12 at the test's grid; the bound is 10x the measure
VORTEX_COMP_RATIO_MEASURED = 7.4e-5
VORTEX_COMP_RATIO_BOUND = 10 * VORTEX_COMP_RATIO_MEASURED
CORR_K = (np.arange(60) + 0.5) * 0.05  # rad/m
CORR_R = np.linspace(0, 3, 7)  # m


def smooth_phase(shape):
    """A smooth, periodic phase with a gradient along both axes."""
    y, x = np.indices(shape)
    return 2.0 * np.sin(2 * np.pi * x / shape[1]) + 1.5 * np.cos(
        2 * np.pi * 2 * y / shape[0]
    )


def test_kinetic_spectrum_of_uniform_amplitude(backend):
    d = SMOOTH_SPACING
    phi = smooth_phase(SMOOTH_SHAPE)
    psi = SMOOTH_AMPLITUDE * np.exp(1j * phi)
    got = host(velocity.kinetic_spectrum(SMOOTH_K, on(psi, backend), d))
    u = velocity.velocity(on(phi, backend), d)
    corr = 0.5 * (velocity.auto_correlate(u[0], d) + velocity.auto_correlate(u[1], d))
    expected = SMOOTH_AMPLITUDE**2 * host(velocity.bessel_reduce(SMOOTH_K, corr, d))
    assert np.abs(got - expected).max() < KINETIC_TOLERANCE * np.abs(expected).max()


def test_kinetic_spectrum_refuses_a_real_array():
    with pytest.raises(TypeError, match="complex field"):
        velocity.kinetic_spectrum(SMOOTH_K, np.ones(SMOOTH_SHAPE), UNIT_SPACING)


def test_comp_incomp_spectrum_of_a_gradient_flow(backend):
    d = SMOOTH_SPACING
    psi = np.exp(1j * smooth_phase(SMOOTH_SHAPE))
    incomp, comp = velocity.comp_incomp_spectrum(SMOOTH_K, on(psi, backend), d)
    assert host(incomp).sum() / host(comp).sum() < GRADIENT_FLOW_LEAK


def test_comp_incomp_spectrum_of_a_vortex(backend):
    d = SMOOTH_SPACING
    sy, sx = SMOOTH_SHAPE
    y, x = (
        np.indices(SMOOTH_SHAPE) - np.array([sy / 2 - 0.5, sx / 2 - 0.5])[:, None, None]
    )
    psi = (x + 1j * y) / np.hypot(x, y).clip(min=1)  # |psi| = 1 outside the core
    incomp, comp = velocity.comp_incomp_spectrum(SMOOTH_K, on(psi, backend), d)
    ratio = host(comp).sum() / host(incomp).sum()
    assert ratio < VORTEX_COMP_RATIO_BOUND


def test_corr_spectra_are_normalised_at_r0(backend):
    psi = np.exp(1j * smooth_phase(SMOOTH_SHAPE))
    g_i, g_c = velocity.corr_spectra(CORR_K, CORR_R, on(psi, backend), SMOOTH_SPACING)
    assert host(g_i)[0] == pytest.approx(1)
    assert host(g_c)[0] == pytest.approx(1)


@pytest.mark.parametrize("centre", [(30.4, 17.7), (0.0, 0.0), (79, 47)])
def test_radial_profiles_of_a_rectangle(backend, centre):
    image = np.random.default_rng(RECTANGLE_SEED).random(SMOOTH_SHAPE)
    total = host(velocity.az_sum(on(image, backend), centre)).sum()
    assert total == pytest.approx(image.sum(), rel=SUM_TOLERANCE[backend])
    avg = host(velocity.az_avg(on(np.ones(SMOOTH_SHAPE), backend), centre))
    counts = host(velocity.az_sum(on(np.ones(SMOOTH_SHAPE), backend), centre))
    assert np.allclose(avg[counts > 0], 1)
