"""Closed-form tests of PhaseUtils.velocity: radial profiles, velocity,
energies, vortex detection and the correlation / Bessel chain."""

import numpy as np
import pytest
from scipy import fft

from PhaseUtils import velocity

PROFILE_SIZES = (4, 5, 64, 65)  # pixels, even and odd
# relative; float64 sums of at most 65^2 terms
SUM_TOLERANCE = 1e-12

VELOCITY_GRID = 64  # pixels
PIXEL_SIZES = (0.5, 1.0, 2.0)  # unit of length per pixel
# relative; velocity() stores float32: 2.7e-6 measured on 2026-12-12 for
# steps of 0.5, 0.99 and 1.2 pi per pixel and every PIXEL_SIZES
VELOCITY_TOLERANCE = 1e-5

SPECTRUM_GRID = (64, 65)  # pixels, (rows, columns)
SPECTRUM_MODE = 5  # periods of the cosine across the columns

VORTEX_GRID = 64  # pixels
VORTEX_POSITION = (20.5, 30.5)  # (x, y) pixels, centre of the plaquette (20, 30)
DIPOLE_PARTNER = (26.5, 30.5)  # (x, y) pixels of the opposite-sign vortex
SMOOTH_AMPLITUDE = 2.0  # rad, Gaussian bump of the vortex-free phase
SMOOTH_WAIST = 10.0  # pixels
SMOOTH_TILT = 0.3  # rad per pixel
PLAQUETTE_RADII = (1, 2, 3)  # pixels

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


@pytest.mark.parametrize("n", PROFILE_SIZES)
@pytest.mark.parametrize("offset", [(0.0, 0.0), (-0.5, -0.5), (1.3, -0.3)])
def test_az_sum_total_is_image_sum(n, offset):
    center = (n // 2 + offset[0], n // 2 + offset[1])
    image = np.random.default_rng(n).random((n, n))
    profile = velocity.az_sum(image, center)
    assert profile.sum() == pytest.approx(image.sum(), rel=SUM_TOLERANCE)
    assert velocity.az_sum(np.ones((n, n)), center).sum() == n * n
    assert np.array_equal(profile, velocity.az_sum(image, center))


@pytest.mark.parametrize("n", PROFILE_SIZES)
def test_az_avg_of_ones(n):
    profile = velocity.az_avg(np.ones((n, n)), (n // 2, n // 2))
    assert np.array_equal(profile, np.ones_like(profile))
    # no pixel lies within 0.5 of a pixel corner: bin 0 is empty and gives 0
    profile = velocity.az_avg(np.ones((n, n)), (n // 2 - 0.5, n // 2 - 0.5))
    assert profile[0] == 0
    assert np.array_equal(profile[1:], np.ones_like(profile[1:]))


@pytest.mark.parametrize("dx", PIXEL_SIZES)
@pytest.mark.parametrize(
    "step, expected_step",
    [
        (0.5 * np.pi, 0.5 * np.pi),
        (0.99 * np.pi, 0.99 * np.pi),
        # above pi per pixel np.unwrap aliases the step to step - 2 pi
        (1.2 * np.pi, -0.8 * np.pi),
    ],
)
def test_velocity_plane_wave(dx, step, expected_step):
    k = step / dx
    expected = expected_step / dx
    x = dx * np.arange(VELOCITY_GRID)
    phase = np.angle(np.exp(1j * k * x))[None, :] * np.ones((VELOCITY_GRID, 1))
    for axis, transposed in ((0, phase), (1, phase.T)):
        u = velocity.velocity(transposed, dx)
        assert np.allclose(u[axis], expected, rtol=VELOCITY_TOLERANCE, atol=0)
        assert np.allclose(u[1 - axis], 0, atol=VELOCITY_TOLERANCE * abs(expected))


def test_energy_parseval():
    u_comp, u_inc = np.random.default_rng(0).random((2, 2, *SPECTRUM_GRID))
    pixels = SPECTRUM_GRID[0] * SPECTRUM_GRID[1]
    spectral = [np.sum(np.abs(fft.fft2(u)) ** 2) / pixels for u in (u_comp, u_inc)]
    assert velocity.energy(u_comp, u_inc) == pytest.approx(spectral, rel=SUM_TOLERANCE)


def test_energy_of_uniform_flow():
    k0 = 0.7  # rad per unit of length
    u = np.zeros((2, *SPECTRUM_GRID))
    u[0] = k0
    pixels = SPECTRUM_GRID[0] * SPECTRUM_GRID[1]
    assert velocity.energy(u, 2 * u) == pytest.approx(
        (k0**2 * pixels, 4 * k0**2 * pixels), rel=SUM_TOLERANCE
    )


def test_energy_spectrum_of_a_cosine():
    ny, nx = SPECTRUM_GRID
    u = np.zeros((2, ny, nx))
    u[0] = np.cos(2 * np.pi * SPECTRUM_MODE * np.arange(nx) / nx)[None, :]
    spectrum = velocity.energy_spectrum(u, u)[0]
    # the modes kx = +/- SPECTRUM_MODE fill ring SPECTRUM_MODE with sum u^2
    expected = np.zeros_like(spectrum)
    expected[SPECTRUM_MODE] = ny * nx / 2
    assert np.allclose(spectrum, expected, rtol=0, atol=SUM_TOLERANCE * ny * nx)
    assert spectrum.sum() == pytest.approx(velocity.energy(u, u)[0], rel=SUM_TOLERANCE)


def vortex_phase(position, charge):
    y, x = np.indices((VORTEX_GRID, VORTEX_GRID))
    return np.angle((x - position[0]) + 1j * charge * (y - position[1]))


def as_rows(vortices):
    return sorted(map(tuple, vortices.tolist()))


@pytest.mark.parametrize("r", PLAQUETTE_RADII)
@pytest.mark.parametrize("charge", [1, -1])
def test_single_vortex_is_found(r, charge):
    found = velocity.vortex_detection(vortex_phase(VORTEX_POSITION, charge), r=r)
    expected = [(VORTEX_POSITION[0] - 0.5, VORTEX_POSITION[1] - 0.5, charge)]
    assert as_rows(found) == expected


@pytest.mark.parametrize("r", PLAQUETTE_RADII)
def test_dipole_is_found(r):
    phase = vortex_phase(VORTEX_POSITION, 1) + vortex_phase(DIPOLE_PARTNER, -1)
    found = velocity.vortex_detection(np.angle(np.exp(1j * phase)), r=r)
    expected = [
        (VORTEX_POSITION[0] - 0.5, VORTEX_POSITION[1] - 0.5, 1),
        (DIPOLE_PARTNER[0] - 0.5, DIPOLE_PARTNER[1] - 0.5, -1),
    ]
    assert as_rows(found) == expected


@pytest.mark.parametrize("r", PLAQUETTE_RADII)
def test_smooth_phase_has_no_vortex(r):
    y, x = np.indices((VORTEX_GRID, VORTEX_GRID)) - VORTEX_GRID / 2
    phase = SMOOTH_AMPLITUDE * np.exp(-(x**2 + y**2) / SMOOTH_WAIST**2)
    phase += SMOOTH_TILT * x
    assert len(velocity.vortex_detection(np.angle(np.exp(1j * phase)), r=r)) == 0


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
def test_gaussian_auto_correlation_and_spectrum(shape):
    d = CORRELATION_PIXEL
    corr = velocity.auto_correlate(gaussian(shape, d), d)
    peak = np.pi * GAUSSIAN_WAIST**2
    assert corr.shape == (2 * shape[0] - 1, 2 * shape[1] - 1)
    assert np.abs(corr - gaussian_correlation(shape, d)).max() < (
        CORRELATION_TOLERANCE * peak
    )
    k = WAVENUMBERS
    # E(k) = k / (2 pi) |psi_k|^2, psi_k = 2 pi w^2 exp(-k^2 w^2 / 2)
    psi_k = 2 * np.pi * GAUSSIAN_WAIST**2 * np.exp(-(k**2) * GAUSSIAN_WAIST**2 / 2)
    expected = k / (2 * np.pi) * psi_k**2
    spectrum = velocity.bessel_reduce(k, corr, d)
    assert np.allclose(spectrum, expected, rtol=SPECTRUM_TOLERANCE, atol=0)


@pytest.mark.parametrize("shape", CORRELATION_SHAPES)
def test_shifted_gaussian_cross_correlation(shape):
    d = CORRELATION_PIXEL
    corr = velocity.cross_correlate(
        gaussian(shape, d), gaussian(shape, d, CROSS_SHIFT), d
    )
    expected = gaussian_correlation(shape, d, CROSS_SHIFT)
    assert np.abs(corr - expected).max() < CORRELATION_TOLERANCE * expected.max()


def test_cross_correlate_refuses_different_shapes():
    with pytest.raises(ValueError):
        velocity.cross_correlate(np.ones((4, 5)), np.ones((5, 4)))


@pytest.mark.parametrize("n", (32, 33))
@pytest.mark.parametrize("d", (0.5, 1.0))
def test_bessel_reduce_of_a_delta(n, d):
    corr = np.zeros((n, n))
    corr[n // 2, n // 2] = 1
    k = WAVENUMBERS
    # one sample at r = 0, where J0 = 1
    expected = d**2 * k / (2 * np.pi)
    assert np.allclose(velocity.bessel_reduce(k, corr, d), expected, rtol=SUM_TOLERANCE)
