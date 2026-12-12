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
import subprocess
import sys

import numpy as np
import pytest

from PhaseUtils import contrast

# signal amplitude: mean and modulation depth (units of |E_ref|)
A0 = 0.5
DA = 0.2
# phase modulation depths along x and y (rad)
PHI_X = 0.8
PHI_Y = 0.5
# max error of the fast recoveries (rad for phases, units of |E_ref|^2 for
# fields and contrast): measured max 7.3e-7 (float32 FFT round-off)
TOL_FAST = 1e-5
# same for im_osc, contr and phase: measured max 5.5e-7
TOL_IM_OSC = 1e-5
# interferogram shapes (Ny, Nx): square and non-square, even sizes
SHAPES_FAST = [(256, 256), (256, 384)]
# im_osc detects the fringe peak from the spectrum gradient; on this noise-free
# signal it needs 512 px (at 256 px no spot passes the Otsu threshold)
SHAPES_IM_OSC = [(512, 512), (512, 768)]
# Gaussian beam I = exp(-2 ((x - X0)^2 + (y - Y0)^2) / W0^2) (px)
GAUSS_SHAPE = (256, 256)
X0 = 120.3
Y0 = 130.7
W0 = 40.0
# centre and waist fit error (px): measured max 3e-3
TOL_FIT = 1e-2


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


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_im_osc_fast_field_and_cont(shape):
    amplitude, phi = _signal(*shape)
    im_cont, field = contrast.im_osc_fast(_interferogram(*shape), cont=True)
    assert field.shape == shape
    assert _phase_error(np.angle(field), _centred_phase(phi)) < TOL_FAST
    np.testing.assert_allclose(np.abs(field), amplitude, atol=TOL_FAST)
    np.testing.assert_allclose(im_cont, 1 + amplitude**2, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_im_osc_fast_batch_cont(shape):
    amplitude, _ = _signal(*shape)
    stack = np.stack([_interferogram(*shape)] * 2)
    im_cont, field = contrast.im_osc_fast(stack, cont=True)
    np.testing.assert_allclose(im_cont, np.stack([1 + amplitude**2] * 2), atol=TOL_FAST)
    np.testing.assert_allclose(np.abs(field), np.stack([amplitude] * 2), atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_im_osc_fast_t_on_even_pixels(shape):
    amplitude, phi = _signal(*shape)
    im_cont, field = contrast.im_osc_fast_t(_interferogram(*shape), cont=True)
    half = (shape[0] // 2, shape[1] // 2)
    assert field.shape == half
    assert im_cont.shape == half
    assert np.isrealobj(im_cont)
    assert _phase_error(np.angle(field), _centred_phase(phi)[::2, ::2]) < TOL_FAST
    np.testing.assert_allclose(np.abs(field), amplitude[::2, ::2], atol=TOL_FAST)
    np.testing.assert_allclose(im_cont, 1 + amplitude[::2, ::2] ** 2, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_phase_fast_both_modes(shape):
    amplitude, phi = _signal(*shape)
    im = _interferogram(*shape)
    phase = contrast.phase_fast(im)
    phase_c, im_cont = contrast.phase_fast(im, cont=True)
    assert phase.shape == shape
    assert _phase_error(phase, _centred_phase(phi)) < TOL_FAST
    np.testing.assert_array_equal(phase_c, phase)
    np.testing.assert_allclose(im_cont, 1 + amplitude**2, atol=TOL_FAST)


@pytest.mark.parametrize("shape", SHAPES_FAST)
def test_contr_fast(shape):
    amplitude, _ = _signal(*shape)
    np.testing.assert_allclose(
        contrast.contr_fast(_interferogram(*shape)),
        2 * amplitude / (1 + amplitude**2),
        atol=TOL_FAST,
    )


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_im_osc_field_and_cont(shape):
    pytest.importorskip("skimage")
    amplitude, phi = _signal(*shape)
    im_cont, field = contrast.im_osc(_interferogram(*shape), cont=True)
    assert field.shape == shape
    assert _phase_error(np.angle(field), _centred_phase(phi)) < TOL_IM_OSC
    np.testing.assert_allclose(np.abs(field), amplitude, atol=TOL_IM_OSC)
    np.testing.assert_allclose(im_cont, 1 + amplitude**2, atol=TOL_IM_OSC)


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_contr(shape):
    pytest.importorskip("skimage")
    amplitude, _ = _signal(*shape)
    np.testing.assert_allclose(
        contrast.contr(_interferogram(*shape)),
        2 * amplitude / (1 + amplitude**2),
        atol=TOL_IM_OSC,
    )


@pytest.mark.parametrize("shape", SHAPES_IM_OSC)
def test_phase(shape):
    pytest.importorskip("skimage")
    _, phi = _signal(*shape)
    phase = contrast.phase(_interferogram(*shape))
    assert _phase_error(phase, _centred_phase(phi)) < TOL_IM_OSC


def _gaussian_beam() -> np.ndarray:
    """Gaussian beam intensity of waist W0 centred on (X0, Y0)."""
    y, x = np.mgrid[: GAUSS_SHAPE[0], : GAUSS_SHAPE[1]].astype(np.float64)
    return np.exp(-2 * ((x - X0) ** 2 + (y - Y0) ** 2) / W0**2)


def test_centre_of_gaussian():
    cx, cy = contrast.centre(_gaussian_beam(), truncate=False)
    assert abs(cx - X0) < TOL_FIT
    assert abs(cy - Y0) < TOL_FIT
    assert contrast.centre(_gaussian_beam()) == (int(X0), int(Y0))


def test_waist_of_gaussian():
    wx, wy = contrast.waist(_gaussian_beam())
    assert abs(wx - W0) < TOL_FIT
    assert abs(wy - W0) < TOL_FIT
