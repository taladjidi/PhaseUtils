"""Tests of PhaseUtils.SLM against closed forms in physical variables."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from PhaseUtils import kernels
from PhaseUtils.kernels import Backend
from PhaseUtils.SLM import (
    AMP_NORM_EPS,
    DIFFUSION_MAPS,
    INV_SINC_DENSE_SAMPLES,
    INV_SINC_SAMPLES,
    UINT8_MAX,
    black_hole_phase_profile,
    bragg_density_profile,
    checkerboard,
    circle,
    codify_two_values,
    cross,
    disk,
    error_diffusion_dithering,
    grating,
    hyberbolic_tangent,
    hyberbolic_tangent_2d,
    hyper_gaussian,
    inv_sinc,
    jrs,
    lens,
    mgrid,
    phase_amplitude,
    phase_only,
    smooth_ring,
    snake_instability,
    vortex,
)

# Pattern size in px, not a multiple of the pitches below
M, N = 48, 70
SEED = 0
FLOAT32_EPS = float(np.finfo(np.float32).eps)
FLOAT64_EPS = float(np.finfo(np.float64).eps)
# Pixel value of a 2pi phase shift used in the tests: the default
CAL_VALUE = UINT8_MAX
# Grating period in px of the first-order test: one period per row, so the
# first order is DFT bin 1
BOLDUC_PITCH = 4096
# Absolute tolerance of float64 elementwise closed forms (cos, arctan2, exp)
# on O(1) values: a few ulp, 1e3 eps leaves margin for fastmath reordering
ELEMENTWISE_TOL = 1e3 * FLOAT64_EPS
# The devices compute the patterns in float32: absolute error per unit of the
# argument's magnitude, in float32 eps. An argument rounded a few times (eps/2
# each) and a transcendental of a few ulp (Metal's fast math); the worst
# measured is 3.5 (vortex, ll = 2, Metal), 16 leaves margin.
FLOAT32_ULPS = 16
# Image of the threads test: rows long enough that several run at once
DITHER_ROWS, DITHER_COLS = 300, 500
# Calls each of two Python threads makes in the concurrency test, enough for
# them to overlap
THREAD_CALLS = 20
# phase_amplitude's and phase_only's default grating: angle in degrees, period in px
THETA, PITCH = 45, 8


def library(backend: str) -> Backend:
    """The Backend of a library name of the backend fixture."""
    return kernels.PACKAGES[backend]


def on(backend: str, a, dtype=None):
    """a on the fixture's library, cast to dtype on the devices (as given on numpy)."""
    a = np.asarray(a)
    if backend == "numpy" or dtype is None:
        return kernels.kernels_of(library(backend)).from_host(a)
    else:
        return kernels.kernels_of(library(backend)).from_host(a.astype(dtype))


def host(A) -> np.ndarray:
    """A numpy copy of any backend's array (numpy itself as is)."""
    return np.asarray(kernels.kernels_of(kernels.backend_of(A)).to_host(A))


def elementwise_tol(A, scale: float = 1.0) -> float:
    """Tolerance of an elementwise closed form of magnitude scale, by A's dtype."""
    if host(A).dtype == np.float64:
        return ELEMENTWISE_TOL
    else:
        return FLOAT32_ULPS * FLOAT32_EPS * max(scale, 1.0)


def grating_closed_form(m, n, theta, pitch):
    """((cos(theta) i + sin(theta) j) mod pitch) / pitch in float64."""
    ii, jj = np.mgrid[0:m, 0:n]
    t = np.deg2rad(theta)
    return np.mod(np.cos(t) * ii + np.sin(t) * jj, pitch) / pitch


def grating_tol(m, n, pitch):
    """Bound on |exp(2i pi g) - exp(2i pi g_ref)| for the float32 grating.

    Rounding c i + s j (|.| <= m + n) to float32 costs (m + n) eps / 2, the
    division by pitch eps / 2 more (fmod is exact); factor 2 for fastmath.
    """
    return 2 * np.pi * 2 * ((m + n) / pitch + 1) * FLOAT32_EPS / 2


def circular_distance(phase_a, phase_b):
    return np.abs(np.exp(1j * phase_a) - np.exp(1j * phase_b))


@pytest.fixture
def amp_phase():
    rng = np.random.default_rng(SEED)
    return rng.random((M, N)), 2 * np.pi * rng.random((M, N))


def test_import_needs_numpy_only():
    blocked = ("cv2", "screeninfo", "scipy", "matplotlib", "numba")
    code = (
        "import sys\n"
        f"for name in {blocked!r}:\n"
        "    sys.modules[name] = None\n"
        "import PhaseUtils.SLM\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("theta", [0, 30, 45, 90, 137])
@pytest.mark.parametrize("pitch", [7, 8])
def test_grating_closed_form(theta, pitch):
    g = grating(M, N, theta, pitch)
    ref = grating_closed_form(M, N, theta, pitch)
    assert g.shape == (M, N)
    err = circular_distance(2 * np.pi * g, 2 * np.pi * ref).max()
    assert err <= grating_tol(M, N, pitch)


def test_grating_is_read_only_and_shared():
    g = grating(M, N, 45, 8)
    assert g is grating(M, N, 45, 8)
    with pytest.raises(ValueError):
        g[0, 0] = 1


def test_device_grating_is_numpy_s_shared(backend):
    g = grating(M, N, 45, 8, backend=library(backend))
    assert g is grating(M, N, 45, 8, backend=library(backend))
    assert kernels.backend_of(g) is library(backend)
    np.testing.assert_array_equal(host(g), grating(M, N, 45, 8))


def test_inv_sinc_inverts_sinc(backend):
    y = np.linspace(0, 1, 100_001)
    x = host(inv_sinc(on(backend, y, np.float32)))
    y = host(on(backend, y, np.float32)).astype(np.float64)
    # linear interpolation in t = sqrt(1 - y): |x''(t)| <= 10 pi and
    # |d/dx sin(x)/x| <= 1/2 give 5 pi h**2 / 8 for node spacing h, for the
    # table and for the dense samples placing its nodes; plus the rounding of
    # x (|x| <= pi) at x's width
    h = 1 / (INV_SINC_SAMPLES - 1)
    h_dense = np.sqrt(6) / 6 * np.pi / (INV_SINC_DENSE_SAMPLES - 1)
    tol = 5 * np.pi * (h**2 + h_dense**2) / 8 + elementwise_tol(x, np.pi)
    assert np.all((x >= -np.pi) & (x <= 0))
    assert np.abs(np.sinc(x / np.pi) - y).max() <= tol
    ends = host(inv_sinc(on(backend, [0.0, 1.0], np.float32)))
    assert ends.tolist() == [
        np.float32(-np.pi) if x.dtype == np.float32 else -np.pi,
        0.0,
    ]


def test_inv_sinc_keeps_shape_and_nan(backend):
    y = np.array([[np.nan, 0.5], [-1.0, 2.0]])
    x = inv_sinc(on(backend, y, np.float32))
    assert kernels.backend_of(x) is library(backend)
    x = host(x)
    assert x.shape == y.shape
    assert np.isnan(x[0, 0])
    assert x[1].tolist() == [x.dtype.type(-np.pi), 0.0]


def test_phase_amplitude_keeps_inputs_and_repeats(backend, amp_phase):
    amp, phase = (on(backend, a, np.float32) for a in amp_phase)
    amp0, phase0 = host(amp).copy(), host(phase).copy()
    grat = grating(M, N, 45, 8, backend=library(backend))
    grat0 = host(grat).copy()
    first = phase_amplitude(amp, phase)
    second = phase_amplitude(amp, phase)
    explicit = phase_amplitude(amp, phase, grat)
    np.testing.assert_array_equal(host(amp), amp0)
    np.testing.assert_array_equal(host(phase), phase0)
    np.testing.assert_array_equal(host(grat), grat0)
    np.testing.assert_array_equal(host(first), host(second))
    np.testing.assert_array_equal(host(first), host(explicit))
    assert kernels.backend_of(first) is library(backend)
    assert host(first).dtype == np.uint8


def test_phase_amplitude_accepts_integers(backend):
    rng = np.random.default_rng(SEED)
    amp = rng.integers(0, 256, (M, N), dtype=np.uint8)
    phase = rng.integers(-3, 4, (M, N)).astype(np.int32)
    np.testing.assert_array_equal(
        host(phase_amplitude(on(backend, amp), on(backend, phase))),
        host(
            phase_amplitude(
                on(backend, amp, np.float32), on(backend, phase, np.float32)
            )
            if backend != "numpy"
            else phase_amplitude(amp.astype(float), phase.astype(float))
        ),
    )


def test_device_phase_amplitude_matches_numpy(backend, amp_phase):
    """Device float32 against numpy float64: the same levels at this size
    (measured: 0 of the 3360 pixels differ on CUDA and Metal)."""
    amp, phase = amp_phase
    expected = phase_amplitude(amp, phase)
    found = phase_amplitude(
        on(backend, amp, np.float32), on(backend, phase, np.float32)
    )
    np.testing.assert_array_equal(host(found), expected)


def test_phase_amplitude_rejects_mixed_libraries(backend, amp_phase):
    if backend == "numpy":
        pytest.skip("one library")
    amp, phase = amp_phase
    with pytest.raises(TypeError):
        phase_amplitude(on(backend, amp, np.float32), phase)


@pytest.mark.parametrize("amp0", [0.1, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("phi0", [0.0, 1.0, -2.5])
def test_phase_amplitude_first_order_is_target_field(backend, amp0, phi0):
    """Bolduc et al. (2013) eq. 4: the first order is -A exp(i phi).

    Row 0 holds the maximum amplitude 1, row 1 amp0, both with phase phi0.
    Grating at 90 deg with one period per row, so the first order of a row
    is its DFT bin 1 / BOLDUC_PITCH.
    """
    amp = np.array([[1.0] * BOLDUC_PITCH, [amp0] * BOLDUC_PITCH])
    phase = np.full(amp.shape, phi0)
    pattern = phase_amplitude(
        on(backend, amp, np.float32),
        on(backend, phase, np.float32),
        theta=90,
        pitch=BOLDUC_PITCH,
    )
    field = np.exp(2j * np.pi * host(pattern) / CAL_VALUE)
    first_order = np.fft.fft(field, axis=1)[:, 1] / BOLDUC_PITCH
    target = -np.exp(1j * phi0) * amp[:, 0] / (1 + AMP_NORM_EPS)
    # Koksma bound of the P-point sum, variation <= 4 pi per part, plus the
    # largest rounding of the phase, pi / CAL_VALUE, plus the float32
    # rounding of the hologram's phase (|.| <= 2 pi) on the devices
    tol = np.sqrt(2) * 4 * np.pi / BOLDUC_PITCH + np.pi / CAL_VALUE
    if backend != "numpy":
        tol += FLOAT32_ULPS * FLOAT32_EPS * 2 * np.pi
    assert np.abs(first_order - target).max() <= tol


def test_phase_amplitude_rejects_bad_input(amp_phase):
    amp, phase = amp_phase
    with pytest.raises(ValueError):
        phase_amplitude(amp, phase[:, 1:])
    with pytest.raises(ValueError):
        phase_amplitude(amp, phase, grating(M, N + 1))
    with pytest.raises(ValueError):
        phase_amplitude(amp, phase, cal_value=UINT8_MAX + 1)


def test_phase_amplitude_of_negative_amplitudes_is_zero(backend):
    amp, phase = -np.ones((M, N)), np.ones((M, N))
    found = phase_amplitude(
        on(backend, amp, np.float32), on(backend, phase, np.float32)
    )
    np.testing.assert_array_equal(host(found), 0)


def test_phase_amplitude_keeps_a_0d_shape(backend):
    half = on(backend, 0.5, np.float32)
    assert phase_amplitude(half, half, half).shape == ()


@pytest.mark.parametrize("theta", [45, 0, 45.0])
@pytest.mark.parametrize("shape", [(), (M,), (2, M, N)])
@pytest.mark.parametrize("pattern", [phase_amplitude, phase_only])
def test_patterns_reject_input_not_2d(pattern, shape, theta):
    zeros = np.zeros(shape)
    with pytest.raises(ValueError, match="must be 2-D"):
        pattern(zeros, zeros, theta=theta)


def patterns(amp, phase) -> list:
    """THREAD_CALLS rounds of the three patterns, the grating made anew."""
    found = []
    for _ in range(THREAD_CALLS):
        grating.cache_clear()
        found.append(
            (
                phase_amplitude(amp, phase),
                phase_only(amp, phase),
                grating(*amp.shape, THETA, PITCH),
            )
        )
    return found


def test_patterns_from_two_threads(amp_phase):
    expected = patterns(*amp_phase)[0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(patterns, *amp_phase) for _ in range(2)]
    for future in futures:
        for found in future.result():
            for got, want in zip(found, expected, strict=True):
                np.testing.assert_array_equal(got, want)


def test_patterns_nan_pixels_are_zero(amp_phase):
    amp, phase = (a.copy() for a in amp_phase)
    full = phase_amplitude(amp, phase), phase_only(amp, phase)
    # not amp's maximum, which would change the normalisation
    assert amp[1, 2] < amp.max()
    amp[1, 2] = np.nan
    phase[3, 4] = np.nan
    full[0][1, 2] = full[0][3, 4] = full[1][3, 4] = 0
    np.testing.assert_array_equal(phase_amplitude(amp, phase), full[0])
    np.testing.assert_array_equal(phase_only(amp, phase), full[1])


def test_patterns_take_non_contiguous_arrays(amp_phase):
    amp, phase = (a[:, ::2] for a in amp_phase)
    grat = np.asfortranarray(grating(*amp.shape, THETA, PITCH), dtype=np.float64)
    tight = np.ascontiguousarray(amp), np.ascontiguousarray(phase)
    np.testing.assert_array_equal(
        phase_amplitude(amp, phase, grat), phase_amplitude(*tight)
    )
    np.testing.assert_array_equal(phase_only(amp, phase), phase_only(*tight))
    np.testing.assert_array_equal(inv_sinc(amp), inv_sinc(tight[0]))


def test_inv_sinc_accepts_integers():
    assert inv_sinc(np.array([0, 1])).tolist() == [-np.pi, 0.0]


def test_phase_only_rejects_mismatched_shapes(amp_phase):
    amp, phase = amp_phase
    with pytest.raises(ValueError):
        phase_only(amp, phase[:, 1:])


@pytest.mark.parametrize("theta, pitch", [(45, 8), (90, 7)])
def test_phase_only_closed_form(backend, amp_phase, theta, pitch):
    amp, phase = (on(backend, a, np.float32) for a in amp_phase)
    amp0, phase0 = host(amp).copy(), host(phase).copy()
    pattern = phase_only(amp, phase, theta, pitch)
    np.testing.assert_array_equal(host(amp), amp0)
    np.testing.assert_array_equal(host(phase), phase0)
    np.testing.assert_array_equal(
        host(pattern), host(phase_only(amp, phase, theta, pitch))
    )
    target = phase0 + 2 * np.pi * grating_closed_form(M, N, theta, pitch)
    # floor quantisation: displayed phase within one level below the target;
    # the devices round phase + 2 pi grat (|.| <= 4 pi) in float32
    shown = 2 * np.pi * (host(pattern) + 0.5) / CAL_VALUE
    tol = np.pi / CAL_VALUE + grating_tol(M, N, pitch)
    if backend != "numpy":
        tol += FLOAT32_ULPS * FLOAT32_EPS * 4 * np.pi
    assert circular_distance(shown, target).max() <= tol


def test_device_phase_only_matches_numpy(backend, amp_phase):
    """Device float32 against numpy float64: the same levels at this size
    (measured: 0 of the 3360 pixels differ on CUDA and Metal)."""
    amp, phase = amp_phase
    found = phase_only(on(backend, amp, np.float32), on(backend, phase, np.float32))
    np.testing.assert_array_equal(host(found), phase_only(amp, phase))


def test_phase_only_accepts_integers(backend):
    rng = np.random.default_rng(SEED)
    phase = rng.integers(-3, 4, (M, N)).astype(np.int32)
    intensity = np.ones((M, N), dtype=np.uint8)
    np.testing.assert_array_equal(
        host(phase_only(on(backend, intensity), on(backend, phase))),
        host(phase_only(on(backend, intensity), on(backend, phase, np.float64)))
        if backend == "numpy"
        else host(phase_only(on(backend, intensity), on(backend, phase, np.float32))),
    )


def band(index, centre, width):
    start = centre - width // 2
    return (index >= start) & (index < start + width)


@pytest.mark.parametrize(
    "m, n, i0, j0, width",
    [
        (10, 12, None, None, 2),
        (10, 12, None, None, 3),
        (9, 9, 0, 0, 2),
        (9, 9, -5, 20, 2),
    ],
)
def test_cross(backend, m, n, i0, j0, width):
    ii, jj = np.mgrid[0:m, 0:n]
    ci = m // 2 if i0 is None else i0
    cj = n // 2 if j0 is None else j0
    expected = band(ii, ci, width) | band(jj, cj, width)
    out = cross(m, n, i0, j0, width, backend=library(backend))
    assert host(out).dtype == np.uint8
    np.testing.assert_array_equal(host(out), expected)


def test_checkerboard(backend):
    gridsize = 3
    ii, jj = np.mgrid[0:M, 0:N]
    expected = (ii // gridsize + jj // gridsize) % 2 == 1
    out = host(checkerboard(M, N, gridsize, backend=library(backend)))
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("ll", [1, 2, -1])
def test_black_hole_phase_profile(backend, ll):
    x_center, y_center, r_velocity, pitch = 3.5, -2.0, 50e-6, 8e-6
    y, x = np.mgrid[0:M, 0:N]
    x = (x - N / 2 - x_center) * pitch
    y = (y - M / 2 - y_center) * pitch
    radial = 2 * np.pi * np.sqrt(np.hypot(x, y) / r_velocity)
    expected = ll * np.arctan2(y, x) - radial
    out = black_hole_phase_profile(
        M,
        N,
        x_center,
        y_center,
        ll,
        r_velocity=r_velocity,
        SLM_pitch=pitch,
        backend=library(backend),
    )
    scale = abs(ll) * np.pi + radial.max()
    assert circular_distance(host(out), expected).max() <= elementwise_tol(out, scale)


def test_black_hole_phase_profile_requires_r_velocity():
    with pytest.raises(TypeError):
        black_hole_phase_profile(M, N, 0, 0)  # ty: ignore[missing-argument]  # the missing argument is the test
    with pytest.raises(ValueError):
        black_hole_phase_profile(M, N, 0, 0, r_velocity=0)


@pytest.mark.parametrize("m, width", [(100, 250), (100, 21), (101, 40)])
def test_bragg_density_profile(backend, m, width):
    kp, alpha, pitch = 1.3e4, 0.1, 8e-6
    ii, jj = np.mgrid[0:m, 0:N]
    argument = 2 * np.pi * kp * jj * pitch
    expected = 1 - alpha * (1 + np.cos(argument)) / 2
    expected[~band(ii, m // 2, width)] = 0
    out = bragg_density_profile(m, N, kp, alpha, pitch, width, backend=library(backend))
    tol = elementwise_tol(out, alpha * argument.max())
    np.testing.assert_allclose(host(out), expected, rtol=0, atol=tol)


def test_lens(backend):
    f, d, wvl = 0.5, 8e-6, 780e-9
    y, x = np.mgrid[0:M, 0:N]
    r2 = ((x - N / 2) * d) ** 2 + ((y - M / 2) * d) ** 2
    expected = np.pi * r2 / (wvl * f)
    out = lens(M, N, f, d, wvl, backend=library(backend))
    assert circular_distance(host(out), expected).max() <= elementwise_tol(
        out, expected.max()
    )


@pytest.mark.parametrize("ll", [1, 2, -1])
def test_vortex(backend, ll):
    i0, j0 = 20.3, 33.7
    ii, jj = np.mgrid[0:M, 0:N]
    expected = ll * np.arctan2(jj - j0, ii - i0)
    out = vortex(M, N, i0, j0, ll, backend=library(backend))
    assert circular_distance(host(out), expected).max() <= elementwise_tol(
        out, abs(ll) * np.pi
    )


def test_vortex_core_is_zero(backend):
    assert host(vortex(M, N, 20, 30, -1, backend=library(backend)))[20, 30] == 0


@pytest.mark.parametrize("k", [2, 4, 10])
def test_hyper_gaussian(backend, k):
    radius = 12
    y, x = np.mgrid[0:M, 0:N]
    r = np.hypot(x - N / 2, y - M / 2)
    out = hyper_gaussian(M, N, radius, k, backend=library(backend))
    # exp(-u) with u = (r / R)**k off by k ulp: u exp(-u) k eps <= k eps / e
    np.testing.assert_allclose(
        host(out), np.exp(-((r / radius) ** k)), rtol=0, atol=elementwise_tol(out, k)
    )
    assert host(out)[M // 2, N // 2] == 1
    assert host(out)[M // 2, N // 2 + radius] == pytest.approx(np.exp(-1))


def test_disk_is_the_mask(backend):
    radius = 12
    ii, jj = np.mgrid[0:M, 0:N]
    expected = np.where(np.hypot(ii - M / 2, jj - N / 2) < radius, 7, 0)
    out = host(disk(M, N, radius, 7, backend=library(backend)))
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, expected)


def test_circle_is_the_annulus(backend):
    radius, width = 15, 6
    ii, jj = np.mgrid[0:M, 0:N]
    r = np.hypot(ii - M // 2, jj - N // 2)
    expected = np.where(np.abs(r - radius) < width / 2, 255, 0)
    out = circle(M, N, radius, width, backend=library(backend))
    np.testing.assert_array_equal(host(out), expected)


def test_circle_value(backend):
    out = host(circle(M, N, 15, 6, 7, backend=library(backend)))
    r = np.hypot(*np.mgrid[-(M // 2) : M - M // 2, -(N // 2) : N - N // 2])
    np.testing.assert_array_equal(out, np.where(np.abs(r - 15) < 3, 7, 0))


def test_snake_instability(backend):
    ii, _ = np.mgrid[0:M, 0:N]
    out = snake_instability(M, N, backend=library(backend))
    expected = np.where(ii >= M // 2, np.pi, 0)
    np.testing.assert_allclose(
        host(out), expected, rtol=0, atol=elementwise_tol(out, np.pi)
    )


def test_codify_two_values(backend):
    f1, f2, size, x_shift, y_shift = 0.3, 0.7, 8, 5, -3
    # positive shifts move the square to lower indices
    top, left = M // 2 - size - y_shift, N // 2 - size - x_shift
    expected = np.zeros((M, N))
    expected[top : top + 2 * size, left : left + size] = 2 * np.pi * f1
    expected[top : top + 2 * size, left + size : left + 2 * size] = 2 * np.pi * f2
    out = codify_two_values(
        M,
        N,
        f1,
        f2,
        size,
        x_shift=x_shift,
        y_shift=y_shift,
        backend=library(backend),
    )
    tol = elementwise_tol(out, 2 * np.pi)
    assert circular_distance(host(out), expected).max() <= tol
    assert np.abs(host(out)).max() <= np.pi + tol


def test_hyberbolic_tangent(backend):
    width, contrast, angle = 5.0, 0.8, np.deg2rad(30)
    i, j = np.mgrid[0:M, 0:N]
    u = (np.cos(angle) * (j - N / 2) + np.sin(angle) * (i - M / 2)) / width
    expected = 1 - contrast + contrast * (1 + np.tanh(u)) / 2
    out = hyberbolic_tangent(M, N, width, contrast, 30, backend=library(backend))
    np.testing.assert_allclose(
        host(out), expected, rtol=0, atol=elementwise_tol(out, N / width)
    )


def test_hyberbolic_tangent_2d(backend):
    contrast, angle, xi = 0.8, np.deg2rad(30), 4.0
    i, j = np.mgrid[0:M, 0:N]
    x, y = j - N / 2 + 7, i - M / 2 - 3
    u = np.hypot(np.cos(angle) * x, np.sin(angle) * y) / xi
    expected = 1 - contrast + contrast * np.tanh(u)
    out = hyberbolic_tangent_2d(
        M, N, contrast, 30, (7, -3), xi, backend=library(backend)
    )
    np.testing.assert_allclose(
        host(out), expected, rtol=0, atol=elementwise_tol(out, N / xi)
    )


def test_smooth_ring(backend):
    ell, p, r0, dr = 2, 0.3, 15, 6
    i, j = np.mgrid[0:M, 0:N]
    x, y = j - N / 2, i - M / 2
    r = np.hypot(x, y)
    amp, phase = smooth_ring(M, N, ell, p, r0, dr, backend=library(backend))
    np.testing.assert_allclose(
        host(amp),
        np.exp(-(((r - r0) / (dr / 2)) ** 2)),
        rtol=0,
        atol=elementwise_tol(amp, N),
    )
    tol = elementwise_tol(phase, ell * np.pi + p * r.max())
    expected = ell * np.arctan2(y, x) + p * r
    assert circular_distance(host(phase), expected).max() <= tol
    assert np.abs(host(phase)).max() <= np.pi + tol


@pytest.mark.parametrize("mach", [0.9, -0.9])
def test_jrs(backend, mach):
    y0, x0, xi = 20, 30, 4.0
    i, j = np.mgrid[0:M, 0:N]
    eps2 = 1 - mach**2
    u = np.sqrt(eps2) * (j - x0) / xi
    v = eps2 * (i - y0) / xi
    d = 3 / 2 + v**2 + u**2
    amp, phase = jrs(M, N, y0, x0, mach, xi, backend=library(backend))
    np.testing.assert_allclose(
        host(amp),
        np.sqrt(1 - 4 * eps2 * (3 / 2 + v**2 - u**2) / d**2),
        rtol=0,
        atol=elementwise_tol(amp),
    )
    np.testing.assert_allclose(
        host(phase),
        -2 * np.sqrt(2) * np.sqrt(eps2) * u / d,
        rtol=0,
        atol=elementwise_tol(phase),
    )


@pytest.mark.parametrize("mach", [np.sqrt(5 / 8), -np.sqrt(5 / 8), 1.0])
def test_jrs_domain_bounds(backend, mach):
    amp, phase = jrs(M, N, 20, 30, float(mach), 4.0, backend=library(backend))
    assert np.isfinite(host(amp)).all()
    assert np.isfinite(host(phase)).all()


@pytest.mark.parametrize("mach", [0.0, 0.5, -0.5, 0.79, 1.01, -1.01, np.nan])
def test_jrs_rejects_mach(mach):
    with pytest.raises(ValueError, match="Mach"):
        jrs(M, N, 20, 30, mach, 4.0)


@pytest.mark.parametrize("ll", [1, -1])
def test_wrapped_phase_is_pi_not_minus_pi(backend, ll):
    # above the core arctan2 is pi, so ll = -1 gives -pi before the wrap
    out = host(vortex(M, N, 20, 30, ll, backend=library(backend)))
    assert (out[:20, 30] == out.dtype.type(np.pi)).all()


# Monitors (name, x, y, width, height) of the SLMscreen tests, positions in px
# What SLMscreen uses of cv2: the fake refuses any other name
CV2_NAMES = [
    "WINDOW_FULLSCREEN",
    "WINDOW_NORMAL",
    "WND_PROP_FULLSCREEN",
    "destroyWindow",
    "imshow",
    "moveWindow",
    "namedWindow",
    "setWindowProperty",
    "waitKey",
]
FAKE_MONITORS = [
    ("HDMI-1", 0, 0, 40, 30),
    ("HDMI-11", 40, 7, 20, 10),
    ("DP-2", 60, 9, 16, 8),
]


def fake_screen(monkeypatch) -> list:
    """Fake cv2 and screeninfo in sys.modules; return the window moves."""
    moves = []
    fields = ("name", "x", "y", "width", "height")
    monitors = [
        SimpleNamespace(**dict(zip(fields, m, strict=True))) for m in FAKE_MONITORS
    ]
    cv2 = Mock(spec=CV2_NAMES)
    cv2.moveWindow = lambda name, x, y: moves.append((x, y))
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(
        sys.modules,
        "screeninfo",
        Mock(spec=["get_monitors"], get_monitors=lambda: monitors),
    )
    return moves


@pytest.mark.parametrize(
    "position, monitor",
    [("HDMI-1", 0), ("HDMI-11", 1), ("DP", 2), (2, 2), (11, 1)],
)
def test_slm_screen_monitor(monkeypatch, position, monitor):
    from PhaseUtils.SLM import SLMscreen

    moves = fake_screen(monkeypatch)
    screen = SLMscreen(position)
    _, x, y, width, height = FAKE_MONITORS[monitor]
    assert moves == [(x, y)]
    assert (screen.resX, screen.resY) == (width, height)


@pytest.mark.parametrize("position", ["HDMI", "VGA"])
def test_slm_screen_needs_one_match(monkeypatch, position):
    from PhaseUtils.SLM import SLMscreen

    moves = fake_screen(monkeypatch)
    with pytest.raises(ConnectionError, match=r"HDMI-1.*HDMI-11.*DP-2"):
        SLMscreen(position)
    assert moves == []


# Each pattern generator, its arguments, the magnitude of its argument (for
# the float32 tolerance) and whether it is a phase (compared mod 2 pi)
GENERATORS = [
    (circle, (M, N, 15, 6), {}, 1.0, False),
    (disk, (M, N, 12), {}, 1.0, False),
    (hyper_gaussian, (M, N, 12, 4), {}, 4.0, False),
    (cross, (M, N), {}, 1.0, False),
    (snake_instability, (M, N), {}, np.pi, True),
    (checkerboard, (M, N, 3), {}, 1.0, False),
    (vortex, (M, N, 20.3, 33.7, 2), {}, 2 * np.pi, True),
    (lens, (M, N, 0.5), {}, 1.0, True),
    (
        bragg_density_profile,
        (M, N, 1.3e4, 0.1, 8e-6, 21),
        {},
        0.1 * 2 * np.pi * 0.104 * N,
        False,
    ),
    (codify_two_values, (M, N, 0.3, 0.7, 8), {}, 2 * np.pi, True),
    (hyberbolic_tangent, (M, N, 5.0, 0.8, 30), {}, N / 5.0, False),
    (hyberbolic_tangent_2d, (M, N, 0.8, 30, (2, 3), 4.0), {}, N / 4.0, False),
    (jrs, (M, N, 20, 30, 0.9, 4.0), {}, 1.0, False),
    (smooth_ring, (M, N, 2, 0.3, 15, 6), {}, 2 * np.pi + 0.3 * N, True),
    (
        black_hole_phase_profile,
        (M, N, 3.5, -2, 1),
        {"r_velocity": 50e-6},
        4 * np.pi,
        True,
    ),
]


@pytest.mark.parametrize(
    "function, args, kwargs, scale, phase",
    GENERATORS,
    ids=[g[0].__name__ for g in GENERATORS],
)
def test_generator_device_matches_numpy(backend, function, args, kwargs, scale, phase):
    """Every pattern on every backend: the backend's array, numpy's shape and
    values (exact where integer), within float32 on the devices. numpy's
    values are pinned by the closed forms above."""
    found = function(*args, **kwargs, backend=library(backend))
    found = found if isinstance(found, tuple) else (found,)
    assert all(kernels.backend_of(got) is library(backend) for got in found)
    if backend == "numpy":
        return
    expected = function(*args, **kwargs)
    expected = expected if isinstance(expected, tuple) else (expected,)
    for want, got in zip(expected, found, strict=True):
        got = host(got)
        assert got.shape == want.shape
        if want.dtype.kind in "biu":
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
        else:
            tol = elementwise_tol(got, scale)
            valid = ~np.isnan(want)
            np.testing.assert_array_equal(np.isnan(got), ~valid)
            if phase:
                assert circular_distance(got[valid], want[valid]).max() <= tol
            else:
                assert np.abs(got[valid] - want[valid]).max() <= tol


def test_mgrid(backend):
    yy, xx = mgrid(3, 4, backend=library(backend))
    ii, jj = np.mgrid[0:3, 0:4]
    np.testing.assert_array_equal(host(yy), ii)
    np.testing.assert_array_equal(host(xx), jj)
    assert host(yy).dtype == np.int64


def dithering_reference(image, diff_map):
    """The sequential scan, pushed forwards in image's dtype, in Python."""
    ni = image.copy()
    weight = [ni.dtype.type(c0) / ni.dtype.type(c1) for _, _, c0, c1 in diff_map]
    rows, cols = ni.shape
    for y in range(rows):
        for x in range(cols):
            level = np.round(ni[y, x])
            error = ni[y, x] - level
            ni[y, x] = level
            for (dx, dy, _, _), w in zip(diff_map, weight, strict=True):
                if 0 <= x + dx < cols and 0 <= y + dy < rows:
                    ni[y + dy, x + dx] += error * w
    return ni


@pytest.mark.parametrize("name", sorted(DIFFUSION_MAPS))
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_dithering_is_the_sequential_scan(name, dtype):
    rng = np.random.default_rng(SEED)
    image = (rng.random((M, N)) * 3).astype(dtype)
    image0 = image.copy()
    out = error_diffusion_dithering(image, DIFFUSION_MAPS[name])
    np.testing.assert_array_equal(image, image0)
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, dithering_reference(image, DIFFUSION_MAPS[name]))


# A map whose rows take error from two rows up only: rows y and y + 1 run
# independently, and may finish out of order
SKIP_ROW_MAP = np.array([[1, 0, 1, 2], [0, 2, 1, 2]])


@pytest.mark.parametrize(
    "diff_map",
    [DIFFUSION_MAPS[name] for name in sorted(DIFFUSION_MAPS)] + [SKIP_ROW_MAP],
    ids=[*sorted(DIFFUSION_MAPS), "skip-row"],
)
def test_dithering_wraps_the_error_ring(diff_map):
    """Tall enough to reuse libphaseutils_cpu's ring of error rows (128 rows
    for a map of depth 2, native/cpu/slm.cpp RING_SPARE_ROWS) twice."""
    image = np.random.default_rng(SEED).random((DITHER_ROWS, 16)) * 3
    np.testing.assert_array_equal(
        error_diffusion_dithering(image, diff_map), dithering_reference(image, diff_map)
    )


@pytest.mark.parametrize("name", sorted(DIFFUSION_MAPS))
def test_dithering_threads_agree(name):
    """The rows in parallel give the one-thread result bit for bit."""
    cpu = kernels.kernels_of(Backend.CPU)
    image = np.random.default_rng(SEED).random((DITHER_ROWS, DITHER_COLS))
    threads = cpu.threads()
    try:
        cpu.set_threads(1)
        serial = error_diffusion_dithering(image, DIFFUSION_MAPS[name])
    finally:
        cpu.set_threads(threads)
    np.testing.assert_array_equal(
        error_diffusion_dithering(image, DIFFUSION_MAPS[name]), serial
    )


@pytest.mark.parametrize("name", sorted(DIFFUSION_MAPS))
def test_error_diffusion_dithering(backend, name):
    diff_map = DIFFUSION_MAPS[name]
    ii, jj = np.mgrid[0:M, 0:N]
    image = (ii + jj) / (M + N - 2)
    out = error_diffusion_dithering(on(backend, image, np.float32), diff_map)
    assert kernels.backend_of(out) is library(backend)
    out = host(out)
    assert set(np.unique(out)) <= {0.0, 1.0}
    # each pixel's error, at most 1/2, leaks only from the pixels within the
    # map's reach of the bottom, left and right edges
    reach = max(np.abs(diff_map[:, 0]).max(), diff_map[:, 1].max())
    tol = 0.5 * reach * (N + 2 * M) / (M * N)
    assert abs(out.mean() - image.mean()) <= tol


def test_device_dithering_matches_numpy(backend):
    image = np.random.default_rng(SEED).random((M, N)).astype(np.float32)
    found = error_diffusion_dithering(on(backend, image))
    assert host(found).dtype == np.float32
    np.testing.assert_array_equal(host(found), error_diffusion_dithering(image))


def test_dithering_rejects_backward_maps():
    image = np.zeros((M, N))
    with pytest.raises(ValueError):
        error_diffusion_dithering(image, np.array([[-1, 0, 1, 2]]))
    with pytest.raises(ValueError):
        error_diffusion_dithering(image, np.array([[1, 0, 1, 0]]))
    with pytest.raises(ValueError):
        error_diffusion_dithering(image[0])
