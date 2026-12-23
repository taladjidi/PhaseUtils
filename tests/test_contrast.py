"""Closed-form tests of PhaseUtils.contrast.

Synthetic off-axis interferogram I = |E_ref exp(-i k_c.r) + E|^2 with a plane
reference E_ref = 1 and a carrier k_c of (Nx/4, Ny/4) periods across the image,
so the fringe peak sits at (Ny/4, Nx/4) in the rfft2 spectrum, outside the
Ny // 4 disk around DC. The signal is E = a exp(i phi) with
a = A0 + DA cos(2 pi x / Nx) and phi = PHI_X sin(2 pi x / Nx) + PHI_Y cos(4 pi y / Ny).
Closed forms:
- fringe field conj(E_ref) E = a exp(i phi), with the global phase set to zero
  at the image centre: arg = phi - phi(Ny/2, Nx/2);
- continuous part |E_ref|^2 + |E|^2 = 1 + a^2;
- contrast 2 |E_ref| |E| / (|E_ref|^2 + |E|^2) = 2 a / (1 + a^2).
E is band-limited (a few periods) and periodic, so the Fourier filters separate
the terms exactly and only float32 round-off is left.
"""

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from conftest import BACKEND_OF, host, on_backend

from PhaseUtils import contrast
from PhaseUtils.kernels import Backend, find_backend
from PhaseUtils.kernels.contrast import correlation_peak

# signal amplitude: mean and modulation depth (units of |E_ref|)
A0 = 0.5
DA = 0.2
# phase modulation depths along x and y (rad)
PHI_X = 0.8
PHI_Y = 0.5
# max error of the fast recoveries (rad for phases, units of |E_ref|^2 for
# fields and contrast): measured max 1.6e-6 (float32 FFT round-off, MLX)
TOL_FAST = 1e-5
# same for im_osc, contr and phase: measured max 5.5e-7
TOL_IM_OSC = 1e-5
# interferogram shapes (Ny, Nx): square and non-square, even sizes
SHAPES_FAST = [(256, 256), (256, 384)]
# sizes of 2 mod 4, whose band centre and decimated grid the gather fixed
SHAPES_TWO_MOD_FOUR = [(258, 386)]
# odd rows, odd columns: im_osc_fast_t rejects them, carrier_offset takes them
SHAPES_ODD = [(257, 384), (256, 385)]
# 12-bit camera counts of the interferogram's unit (|E_ref|^2 = 1)
COUNTS = 1000.0
# device field vs numpy's, over the numpy field's max: measured max 7.7e-7 (MLX)
TOL_DEVICE = 1e-5
# angle and rotation of unit-variance complex64 values: measured max 3.2e-7 (MLX)
TOL_ANGLE = 1e-6
SEED = 0
# sub-bin tilt (column, row) of the Gaussian beam off the carrier, and the
# centroid's error in bins: measured max 2.6e-5 (numpy, MLX)
TILT_BINS = (3.3, -2.6)
TOL_TILT_BINS = 2e-4
# the correlation of two band powers of _tilted_beam (waist N / 8, so
# |spectrum|^2 ~ exp(-pi^2 b^2 / 32) in bins b) is exp(-(n - s)^2 /
# CORRELATION_SCALE) at lag n for a shift s, in bins^2
CORRELATION_SCALE = 64 / np.pi**2
# the rigid shift against its closed form, in bins: measured max 9.7e-7 (MLX)
TOL_RIGID_BINS = 1e-5
# a camera pixel pitch (m), so that k is in rad/m
PITCH = 3.45e-6
# im_osc detects the fringe peak from the spectrum gradient; on this noise-free
# signal it needs 512 px (at 256 px no spot passes the Otsu threshold); widths
# of 2 mod 4 and an odd height pin the recentring of the fringe peak
SHAPES_IM_OSC = [(512, 512), (512, 768), (512, 514), (513, 512)]
# noisy Gaussian signal for im_osc: image (Ny, Nx), camera counts at the
# interferogram's peak, and (1/e amplitude radius = Ny / divisor, least overlap
# with the planted field)
NOISY_SHAPE = (512, 512)
NOISY_COUNTS = 10000.0
NOISY_WAISTS = [(16, 0.98), (32, 0.94)]
# a wide frame, and a carrier (row, column bins) outside the disk of Ny // 4 bins
# but at 0.19 cycles/px (measured overlap of the first Gaussian above: 0.988)
WIDE_SHAPE = (512, 1024)
LOW_CARRIER = (12, 192)
# speckles on wide frames: image (Ny, Nx), cutoff (cycles/px), reference over the
# speckle's rms amplitude, carrier (row, column bins). The fringe is at 0.35, 0.20
# and 0.19 cycles/px; outside the disk of Ny // 4 bins, the spectrum of |E|^2
# outshines the first and the last. Measured overlaps 0.99968, 0.99999, 0.99983.
SPECKLE_CASES = [
    ((512, 1024), 0.1, 0.3, (128, 256)),
    ((512, 1024), 0.04, 1.0, (51, 174)),
    ((512, 2048), 0.05, 0.2, (51, 327)),
]
SPECKLE_OVERLAP = 0.999
# a stray fringe in the camera's gain, brighter than the shot noise and far from the
# carrier: column bin, depth, cutoff of the speckle under it (measured 0.99999)
STRAY_COLUMN = 254
STRAY_DEPTH = 0.1
STRAY_CUTOFF = 0.04
# Gaussian beam I = exp(-2 ((x - X0)^2 + (y - Y0)^2) / W0^2) (px)
GAUSS_SHAPE = (256, 256)
X0 = 120.3
Y0 = 130.7
W0 = 40.0
# centre and waist fit error (px): measured max 3e-3
TOL_FIT = 1e-2
# a beam far off the centre of a non-square image: (Ny, Nx), centre (x, y), px,
# and the fit error on it (px)
OFF_SHAPE = (256, 320)
OFF_CENTRE = (40.0, 200.0)
TOL_OFF_FIT = 1e-3
# two-tone frame of the band edges: size and band radius R (bins), and the
# continuum radius int((sqrt(2) - 1) R) = 13
TONE_SIZE = 256
TONE_RADIUS = 32
TONE_CONT = 13
# Scan 08301817 (Superfluidity): fluid_dn.npy, fluid_dn_ref.npy and their
# fields field_fluid.npy, field_fluid_ref.npy (100 frames), the reference
# arm's ref_arm_fluid.npy; read-only, memory-mapped.
# The two directories come from PHASEUTILS_SCAN_08301817 and
# PHASEUTILS_REF_08301817.
# field_fluid = 4 im_osc_fast_t(fluid_dn / A_ref, CARRIER, RADIUS). The
# scan's kx_fluid.npy (Sep 2024) predates field_fluid_ref.npy (Nov 2024) and
# is not the barycentre of it: the check recomputes the owner's barycentre.
CARRIER_08301817 = (1028, 616)
RADIUS_08301817 = 514
# camera pixel pitch (m): d_real of the owner's scan_k_tur_setup.py
PITCH_08301817 = 3.45e-6
OVERLAP_08301817 = 0.9999
# frames of the kx check (none of the bad frames 38, 56, 64, 70, 95)
FRAMES_08301817 = [0, 1, 2]
# kx, ky vs the owner's barycentres (rad/m, of about 2e3): measured max 0.027 (cupy)
TOL_K_08301817 = 0.5


def _signal(ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude a and phase phi of the signal field on an (ny, nx) grid."""
    y, x = np.mgrid[:ny, :nx].astype(np.float64)
    amplitude = A0 + DA * np.cos(2 * np.pi * x / nx)
    phi = PHI_X * np.sin(2 * np.pi * x / nx) + PHI_Y * np.cos(4 * np.pi * y / ny)
    return amplitude, phi


def _interferogram(ny: int, nx: int) -> np.ndarray:
    """|E_ref exp(-i k_c.r) + E|^2 in float32, with E_ref = 1."""
    amplitude, phi = _signal(ny, nx)
    y, x = np.mgrid[:ny, :nx].astype(np.float64)
    carrier = 2 * np.pi * ((nx // 4) * x / nx + (ny // 4) * y / ny)
    field = amplitude * np.exp(1j * phi)
    return (np.abs(np.exp(-1j * carrier) + field) ** 2).astype(np.float32)


def _phase_error(measured: np.ndarray, expected: np.ndarray) -> float:
    """Max of |measured - expected| wrapped to (-pi, pi]."""
    return float(np.abs(np.angle(np.exp(1j * (measured - expected)))).max())


def _centred_phase(phi: np.ndarray) -> np.ndarray:
    """phi with its value at the image centre subtracted."""
    return phi - phi[phi.shape[0] // 2, phi.shape[1] // 2]


def test_import_needs_no_optional_dependency(tmp_path):
    code = (
        "import sys, PhaseUtils.contrast;"
        "print(sorted(m for m in sys.modules"
        " if m.split('.')[0] in {'skimage', 'matplotlib', 'pyfftw', 'cupy'}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout == "[]\n"
    assert os.listdir(tmp_path) == []


def _is_on(A, backend: str) -> bool:
    """Whether A is an array of the backend fixture's library."""
    return find_backend(A) is Backend(BACKEND_OF[backend])


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_im_osc_fast_field_and_cont(backend, shape):
    amplitude, phi = _signal(*shape)
    im_cont, field = contrast.im_osc_fast(
        on_backend(backend, _interferogram(*shape)), cont=True
    )
    assert _is_on(field, backend) and _is_on(im_cont, backend)
    assert field.shape == shape
    field, im_cont = host(field), host(im_cont)
    assert field.dtype == np.complex64
    assert _phase_error(np.angle(field), _centred_phase(phi)) < TOL_FAST
    np.testing.assert_allclose(np.abs(field), amplitude, atol=TOL_FAST)
    np.testing.assert_allclose(im_cont, 1 + amplitude**2, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_im_osc_fast_batch_cont(backend, shape):
    amplitude, _ = _signal(*shape)
    stack = on_backend(backend, np.stack([_interferogram(*shape)] * 2))
    im_cont, field = map(host, contrast.im_osc_fast(stack, cont=True))
    np.testing.assert_allclose(im_cont, np.stack([1 + amplitude**2] * 2), atol=TOL_FAST)
    np.testing.assert_allclose(np.abs(field), np.stack([amplitude] * 2), atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST + SHAPES_TWO_MOD_FOUR)
def test_im_osc_fast_t_on_even_pixels(backend, shape):
    amplitude, phi = _signal(*shape)
    carrier = (shape[0] // 4, shape[1] // 4)
    im_cont, field = contrast.im_osc_fast_t(
        on_backend(backend, _interferogram(*shape)), center=carrier, cont=True
    )
    assert _is_on(field, backend)
    field, im_cont = host(field), host(im_cont)
    half = (shape[0] // 2, shape[1] // 2)
    assert field.shape == half
    assert im_cont.shape == half
    assert np.isrealobj(im_cont)
    assert _phase_error(np.angle(field), _centred_phase(phi[::2, ::2])) < TOL_FAST
    np.testing.assert_allclose(np.abs(field), amplitude[::2, ::2], atol=TOL_FAST)
    np.testing.assert_allclose(im_cont, 1 + amplitude[::2, ::2] ** 2, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_TWO_MOD_FOUR)
def test_im_osc_fast_two_mod_four(backend, shape):
    amplitude, phi = _signal(*shape)
    carrier = (shape[0] // 4, shape[1] // 4)
    field = host(
        contrast.im_osc_fast(
            on_backend(backend, _interferogram(*shape)), center=carrier
        )
    )
    assert _phase_error(np.angle(field), _centred_phase(phi)) < TOL_FAST
    np.testing.assert_allclose(np.abs(field), amplitude, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_ODD)
def test_im_osc_fast_t_rejects_odd_sizes(backend, shape):
    # an odd axis's (N // 2)-point inverse DFT samples pixel i N / (N // 2), not 2 i
    im = on_backend(backend, _interferogram(*shape))
    with pytest.raises(ValueError, match="even rows and columns"):
        contrast.im_osc_fast_t(im, center=(shape[0] // 4, shape[1] // 4))


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_phase_fast_both_modes(backend, shape):
    amplitude, phi = _signal(*shape)
    im = on_backend(backend, _interferogram(*shape))
    phase = contrast.phase_fast(im)
    phase_c, im_cont = contrast.phase_fast(im, cont=True)
    assert _is_on(phase, backend)
    phase, phase_c, im_cont = host(phase), host(phase_c), host(im_cont)
    assert phase.shape == shape
    assert phase.dtype == np.float32
    assert _phase_error(phase, _centred_phase(phi)) < TOL_FAST
    np.testing.assert_array_equal(phase_c, phase)
    np.testing.assert_allclose(im_cont, 1 + amplitude**2, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_contr_fast(backend, shape):
    amplitude, _ = _signal(*shape)
    np.testing.assert_allclose(
        host(contrast.contr_fast(on_backend(backend, _interferogram(*shape)))),
        2 * amplitude / (1 + amplitude**2),
        atol=TOL_FAST,
    )


def test_angle_and_rotation(backend):
    rng = np.random.default_rng(SEED)
    field = (rng.normal(size=(3, 5, 7)) + 1j * rng.normal(size=(3, 5, 7))).astype(
        np.complex64
    )
    angle = host(contrast.angle_fast(on_backend(backend, field)))
    np.testing.assert_allclose(angle, np.angle(field), atol=TOL_ANGLE)
    value = np.complex64(-3 + 4j)
    # in place on numpy and cupy: on a copy
    turned = host(
        contrast.exp_angle_fast_scalar(on_backend(backend, field.copy()), value)
    )
    np.testing.assert_allclose(
        turned, field * np.exp(-1j * np.angle(value)), atol=TOL_ANGLE
    )


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_device_matches_numpy_on_uint16(backend, shape):
    counts = np.round(COUNTS * _interferogram(*shape)).astype(np.uint16)
    on_cpu = contrast.im_osc_fast_t(counts)
    floats = host(
        contrast.im_osc_fast_t(on_backend(backend, counts.astype(np.float32)))
    )
    field = host(contrast.im_osc_fast_t(on_backend(backend, counts)))
    np.testing.assert_array_equal(field, floats)
    error = np.abs(field - on_cpu).max() / np.abs(on_cpu).max()
    assert error < TOL_DEVICE


def _tilted_beam(shape: tuple[int, int], bins: tuple[float, float]) -> np.ndarray:
    """Interferogram of a Gaussian beam of waist N / 8 tilted by `bins`
    (column, row) bins off the carrier (Ny // 4, Nx // 4), with E_ref = 1."""
    ny, nx = shape
    y, x = np.mgrid[:ny, :nx].astype(np.float64)
    envelope = np.exp(
        -((x - nx / 2) ** 2 / (nx / 8) ** 2 + (y - ny / 2) ** 2 / (ny / 8) ** 2)
    )
    tilt = 2 * np.pi * (bins[0] * x / nx + bins[1] * y / ny)
    carrier = 2 * np.pi * ((nx // 4) * x / nx + (ny // 4) * y / ny)
    field = A0 * envelope * np.exp(1j * tilt)
    return (np.abs(np.exp(-1j * carrier) + field) ** 2).astype(np.float32)


@pytest.mark.parametrize("shape", SHAPES_FAST + SHAPES_ODD)
def test_carrier_offset_of_tilted_beam(backend, shape):
    im = on_backend(backend, _tilted_beam(shape, TILT_BINS))
    carrier = (shape[0] // 4, shape[1] // 4)
    k = host(contrast.carrier_offset(im, center=carrier, pitch=PITCH))
    assert k.shape == (2,)
    # closed form: kx = 2 pi bx / (Nx pitch), ky = 2 pi by / (Ny pitch)
    bins = k * np.array([shape[1], shape[0]]) * PITCH / (2 * np.pi)
    np.testing.assert_allclose(bins, TILT_BINS, atol=TOL_TILT_BINS)


def _parabola_peak(shift: float) -> float:
    """The parabola's vertex through the three samples about the peak of a
    Gaussian correlation exp(-(n - shift)^2 / CORRELATION_SCALE)."""
    peak = np.round(shift)
    before, top, after = np.exp(
        -((peak + np.array([-1, 0, 1]) - shift) ** 2) / CORRELATION_SCALE
    )
    return peak + 0.5 * (before - after) / (before - 2 * top + after)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_carrier_offset_rigid_shift_from_rest(backend, shape):
    # a stack: the tilted beam, and the beam at rest itself; rest on the host
    frames = np.stack([_tilted_beam(shape, TILT_BINS), _tilted_beam(shape, (0, 0))])
    rest = frames[1]
    carrier = (shape[0] // 4, shape[1] // 4)
    k = host(
        contrast.carrier_offset(
            on_backend(backend, frames), center=carrier, pitch=PITCH, rest=rest
        )
    )
    assert k.shape == (2, 2)
    # the same conversion as the centroid's: kx = 2 pi bx / (Nx pitch), ...
    bins = k * np.array([shape[1], shape[0]]) * PITCH / (2 * np.pi)
    expected = [[_parabola_peak(TILT_BINS[0]), _parabola_peak(TILT_BINS[1])], [0, 0]]
    np.testing.assert_allclose(bins, expected, atol=TOL_RIGID_BINS)


@pytest.mark.parametrize(
    "cell", [(3, 5), (10, 8), (10, 9), (11, 12), (20, 16), (17, 3)]
)
def test_correlation_peak_closed_form(backend, cell):
    rows, cols = 20, 16
    row, col = cell[0], cell[1]
    correlation = np.zeros((rows, cols), dtype=np.float32)
    correlation[row % rows, col % cols] = 1
    got = host(correlation_peak(on_backend(backend, correlation)))
    # a lag strictly past half the axis reads negative; exactly half stays
    expected = [
        col - cols if col % cols > cols / 2 else col % cols,
        row - rows if row % rows > rows / 2 else row % rows,
    ]
    np.testing.assert_array_equal(got, expected)


def test_carrier_offset_rest_nan_on_zero_power(backend):
    shape = SHAPES_FAST[0]
    beam = _tilted_beam(shape, TILT_BINS)
    zeros = np.zeros(shape, dtype=beam.dtype)
    carrier = (shape[0] // 4, shape[1] // 4)
    for im, rest in [(zeros, beam), (beam, zeros)]:
        k = host(
            contrast.carrier_offset(
                on_backend(backend, im), center=carrier, rest=on_backend(backend, rest)
            )
        )
        assert np.isnan(k).all()


def test_carrier_offset_rejects_another_rest_shape():
    im = _tilted_beam(SHAPES_FAST[0], TILT_BINS)
    with pytest.raises(ValueError):
        contrast.carrier_offset(im, rest=im[:, 1:])


def test_reference_amplitude(backend):
    intensity = np.array([[0.0, 0.5e-4], [0.25, 1.0]])
    amplitude = host(contrast.reference_amplitude(on_backend(backend, intensity)))
    # sqrt: 0, 0.00707 (<= 1e-2 of the max 1: set to 1), 0.5, 1
    np.testing.assert_allclose(amplitude, [[1.0, 1.0], [0.5, 1.0]], rtol=1e-7)
    assert amplitude.dtype == np.float32


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_im_osc_field_and_cont(backend, shape):
    pytest.importorskip("skimage")
    amplitude, phi = _signal(*shape)
    out = contrast.im_osc(on_backend(backend, _interferogram(*shape)), cont=True)
    assert all(_is_on(A, backend) for A in out)
    im_cont, field = map(host, out)
    assert field.shape == shape
    assert _phase_error(np.angle(field), _centred_phase(phi)) < TOL_IM_OSC
    np.testing.assert_allclose(np.abs(field), amplitude, atol=TOL_IM_OSC)
    np.testing.assert_allclose(im_cont, 1 + amplitude**2, atol=TOL_IM_OSC)


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_contr(backend, shape):
    pytest.importorskip("skimage")
    amplitude, _ = _signal(*shape)
    np.testing.assert_allclose(
        host(contrast.contr(on_backend(backend, _interferogram(*shape)))),
        2 * amplitude / (1 + amplitude**2),
        atol=TOL_IM_OSC,
    )


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_phase(backend, shape):
    pytest.importorskip("skimage")
    _, phi = _signal(*shape)
    phase = host(contrast.phase(on_backend(backend, _interferogram(*shape))))
    assert _phase_error(phase, _centred_phase(phi)) < TOL_IM_OSC


def _gaussian_beam(
    shape: tuple[int, int] = GAUSS_SHAPE, centre: tuple[float, float] = (X0, Y0)
) -> np.ndarray:
    """Gaussian beam intensity of waist W0 centred on centre = (x, y)."""
    y, x = np.mgrid[: shape[0], : shape[1]].astype(np.float64)
    return np.exp(-2 * ((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / W0**2)


def test_centre_of_gaussian(backend):
    cx, cy = contrast.centre(on_backend(backend, _gaussian_beam()), truncate=False)
    assert abs(cx - X0) < TOL_FIT
    assert abs(cy - Y0) < TOL_FIT
    assert contrast.centre(_gaussian_beam()) == (int(X0), int(Y0))


def test_waist_of_gaussian(backend):
    wx, wy = contrast.waist(on_backend(backend, _gaussian_beam()))
    assert abs(wx - W0) < TOL_FIT
    assert abs(wy - W0) < TOL_FIT


def test_centre_and_waist_off_centre(backend):
    im = on_backend(backend, _gaussian_beam(OFF_SHAPE, OFF_CENTRE))
    centre = contrast.centre(im, truncate=False)
    np.testing.assert_allclose(centre, OFF_CENTRE, rtol=0, atol=TOL_OFF_FIT)
    np.testing.assert_allclose(contrast.waist(im), W0, rtol=0, atol=TOL_OFF_FIT)


def _gaussian_signal(shape: tuple[int, int], waist: float) -> np.ndarray:
    """A flat-phase Gaussian signal A0 exp(-r^2 / waist^2) centred on the frame."""
    ny, nx = shape
    y, x = np.mgrid[:ny, :nx].astype(np.float64)
    return A0 * np.exp(-((x - nx / 2) ** 2 + (y - ny / 2) ** 2) / waist**2)


def _speckle(shape: tuple[int, int], cutoff: float) -> np.ndarray:
    """A complex speckle of unit rms, white below cutoff cycles/px."""
    rng = np.random.default_rng(SEED)
    spectrum = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    frequency = np.hypot(np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1]))
    field = np.fft.ifft2(spectrum * (frequency < cutoff))
    return field / np.sqrt(np.mean(np.abs(field) ** 2))


def _noisy_interferogram(
    field: np.ndarray,
    reference: float,
    carrier: tuple[int, int],
    gain: np.ndarray | float = 1.0,
) -> np.ndarray:
    """|reference + E exp(i k_c.r)|^2 times the camera's gain, with shot noise,
    peak NOISY_COUNTS; the carrier k_c in (row, column) bins."""
    ny, nx = field.shape
    y, x = np.mgrid[:ny, :nx].astype(np.float64)
    tilt = 2 * np.pi * (carrier[1] * x / nx + carrier[0] * y / ny)
    intensity = gain * np.abs(reference + field * np.exp(1j * tilt)) ** 2
    mean = NOISY_COUNTS * intensity / intensity.max()
    return np.random.default_rng(SEED).poisson(mean).astype(np.uint16)


@pytest.mark.parametrize("divisor, least", NOISY_WAISTS)
def test_im_osc_noisy_gaussian(divisor, least):
    pytest.importorskip("skimage")
    ny, nx = NOISY_SHAPE
    planted = _gaussian_signal(NOISY_SHAPE, ny / divisor)
    im = _noisy_interferogram(planted, 1.0, (ny // 4, nx // 4))
    assert _overlap(contrast.im_osc(im), planted) >= least


def test_im_osc_low_carrier_on_a_wide_frame():
    pytest.importorskip("skimage")
    divisor, least = NOISY_WAISTS[0]
    planted = _gaussian_signal(WIDE_SHAPE, WIDE_SHAPE[0] / divisor)
    im = _noisy_interferogram(planted, 1.0, LOW_CARRIER)
    assert _overlap(contrast.im_osc(im), planted) >= least


@pytest.mark.parametrize("shape, cutoff, reference, carrier", SPECKLE_CASES)
def test_im_osc_speckle_on_a_wide_frame(shape, cutoff, reference, carrier):
    pytest.importorskip("skimage")
    planted = _speckle(shape, cutoff)
    im = _noisy_interferogram(planted, reference, carrier)
    assert _overlap(contrast.im_osc(im), planted) >= SPECKLE_OVERLAP


def test_im_osc_ignores_a_stray_fringe():
    pytest.importorskip("skimage")
    ny, nx = NOISY_SHAPE
    planted = _speckle(NOISY_SHAPE, STRAY_CUTOFF)
    gain = 1 + STRAY_DEPTH * np.cos(2 * np.pi * STRAY_COLUMN * np.arange(nx) / nx)
    im = _noisy_interferogram(planted, 1.0, (ny // 4, nx // 4), gain)
    assert _overlap(contrast.im_osc(im), planted) >= SPECKLE_OVERLAP


def test_im_osc_no_fringe():
    pytest.importorskip("skimage")
    with pytest.raises(ValueError, match="no fringe spot"):
        contrast.im_osc(np.ones(NOISY_SHAPE, dtype=np.float32))


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_im_osc_big(shape):
    pytest.importorskip("skimage")
    amplitude, phi = _signal(*shape)
    field = contrast.im_osc(_interferogram(*shape), big=True)
    assert _phase_error(np.angle(field), _centred_phase(phi)) < TOL_IM_OSC
    np.testing.assert_allclose(np.abs(field), amplitude, atol=TOL_IM_OSC)


def test_default_band():
    # (1080 // 4, (1920 // 2 + 1) // 2), min(1080, 1920) // 4
    assert contrast.default_band((1080, 1920)) == ((270, 480), 270)


def _tone(row: int, col: int) -> np.ndarray:
    """exp(2 pi i (row y + col x) / TONE_SIZE) on a square TONE_SIZE image."""
    y, x = np.mgrid[:TONE_SIZE, :TONE_SIZE]
    return np.exp(2j * np.pi * (row * y + col * x) / TONE_SIZE)


@pytest.mark.parametrize(
    "recover, step", [(contrast.im_osc_fast, 1), (contrast.im_osc_fast_t, 2)]
)
def test_band_edges(backend, recover, step):
    # continuum tones at and just past the continuum radius; band tones one
    # bin inside the band's radius and at it (outside the open disk)
    c = TONE_SIZE // 4
    kept = _tone(0, TONE_CONT).real
    inside = TONE_RADIUS - 1
    im = 4 + kept + _tone(0, TONE_CONT + 1).real
    im += _tone(c, c + inside).real + _tone(c, c + TONE_RADIUS).real
    im_cont, field = map(
        host,
        recover(
            on_backend(backend, im.astype(np.float32)),
            radius=TONE_RADIUS,
            center=(c, c),
            cont=True,
        ),
    )
    np.testing.assert_allclose(im_cont, 4 + kept[::step, ::step], atol=TOL_FAST)
    # half of the cosine, its phase zero at the centre x = TONE_SIZE / 2
    expected = 0.5 * _tone(0, inside)[::step, ::step] * (-1) ** inside
    np.testing.assert_allclose(field, expected, atol=TOL_FAST)


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """|<a, b>| / (|a| |b|): 1 when a and b agree up to a global complex factor."""
    a = a.astype(np.complex128).ravel()
    b = b.astype(np.complex128).ravel()
    return float(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _scan_08301817() -> tuple[pathlib.Path, pathlib.Path]:
    """The scan's directory and its reference arm's; skips where absent."""
    names = ("PHASEUTILS_SCAN_08301817", "PHASEUTILS_REF_08301817")
    if not all(os.environ.get(name) for name in names):
        pytest.skip(f"{' and '.join(names)} not set")
    scan, reference = (pathlib.Path(os.environ[name]) for name in names)
    if (
        not (scan / "fluid_dn.npy").exists()
        or not (reference / "ref_arm_fluid.npy").exists()
    ):
        pytest.skip("scan 08301817 not found")
    return scan, reference


def test_08301817_frame_0(backend):
    scan, reference = _scan_08301817()
    dn = np.load(scan / "fluid_dn.npy", mmap_mode="r")
    stored = np.load(scan / "field_fluid.npy", mmap_mode="r")[0]
    amplitude = contrast.reference_amplitude(
        np.load(reference / "ref_arm_fluid.npy", mmap_mode="r")
    )
    im = on_backend(backend, dn[0] / amplitude)
    field = host(
        contrast.im_osc_fast_t(im, center=CARRIER_08301817, radius=RADIUS_08301817)
    )
    assert _overlap(field, stored) >= OVERLAP_08301817


def _owner_wavevector(field: np.ndarray, pitch: float) -> np.ndarray:
    """(kx, ky) in rad/m of decimated fields by the owner's barycentre of
    |fftshift(fft2(field))| (Superfluidity super_git/scan_k_tur_setup.py,
    velocities), whose cells are 2 pitch."""
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(field), axes=(-2, -1)))
    by_col = magnitude.sum(axis=-2)
    by_row = magnitude.sum(axis=-1)
    rows, cols = field.shape[-2:]
    x = (by_col * np.arange(cols)).sum(-1) / by_col.sum(-1) - cols / 2
    y = (by_row * np.arange(rows)).sum(-1) / by_row.sum(-1) - rows / 2
    return 2 * np.pi * np.stack([x / cols, y / rows], axis=-1) / (2 * pitch)


def test_08301817_carrier_offset(backend):
    scan, reference = _scan_08301817()
    dn = np.load(scan / "fluid_dn_ref.npy", mmap_mode="r")[FRAMES_08301817]
    stored = np.load(scan / "field_fluid_ref.npy", mmap_mode="r")[FRAMES_08301817]
    amplitude = contrast.reference_amplitude(
        np.load(reference / "ref_arm_fluid.npy", mmap_mode="r")
    )
    k = host(
        contrast.carrier_offset(
            on_backend(backend, dn / amplitude),
            center=CARRIER_08301817,
            radius=RADIUS_08301817,
            pitch=PITCH_08301817,
        )
    )
    expected = _owner_wavevector(np.asarray(stored), PITCH_08301817)
    np.testing.assert_allclose(k, expected, atol=TOL_K_08301817)
