# -*- coding: utf-8 -*-
"""
Created by Tangui Aladjidi at 19/03/2021
"""

import math
from functools import cache, lru_cache
from types import ModuleType
from typing import Any

import numba
import numpy as np

from . import kernels
from .kernels import Backend

# inv_sinc interpolates x(t), the root in [-pi, 0] of sin(x)/x = 1 - t**2,
# linearly on INV_SINC_SAMPLES nodes uniform in t in [0, 1]: O(1) per value,
# and x(t) is smooth where x(y) has a sqrt singularity at y = 1. With
# |x''(t)| <= 10 pi (its value at t = 1) and |d/dx sin(x)/x| <= 1/2,
# |sinc(inv_sinc(y)) - y| <= 5 pi h**2 / 8 with h = 1/(INV_SINC_SAMPLES - 1):
# 1.2e-7 here, far below an 8-bit phase step.
INV_SINC_SAMPLES = 2**12
# Samples of sin(x)/x on [-pi, 0] that place the nodes. Their spacing in t is
# at most sqrt(6)/6 * pi / (INV_SINC_DENSE_SAMPLES - 1), so the nodes add at
# most 5 pi / 8 times its square, 7.5e-10, to the error above.
INV_SINC_DENSE_SAMPLES = 2**16
_INV_SINC_DENSE_X = np.linspace(-np.pi, 0.0, INV_SINC_DENSE_SAMPLES)
# x at t_k = k / (INV_SINC_SAMPLES - 1); t of the dense samples, reversed to
# increase as np.interp requires
INV_SINC_X = np.interp(
    np.linspace(0.0, 1.0, INV_SINC_SAMPLES),
    np.sqrt(1.0 - np.sinc(_INV_SINC_DENSE_X / np.pi))[::-1],
    _INV_SINC_DENSE_X[::-1],
)
INV_SINC_X.setflags(write=False)
# Added to the amplitude maximum so the normalised amplitude stays below 1 and
# an all-zero amplitude stays finite (dimensionless)
AMP_NORM_EPS = 1e-3
# Largest pixel value of the uint8 patterns sent to the SLM
UINT8_MAX = 255
# Default pixel value giving a 2pi phase shift: UINT8_MAX, so a pattern value
# round(psi * cal_value) with psi in [0, 1] never wraps in the uint8 cast
DEFAULT_CAL_VALUE = UINT8_MAX
# Number of (m, n, theta, pitch, backend) gratings kept by grating's cache
GRATING_CACHE_SIZE = 10
# The float dtype the patterns are computed in, per backend: float64 on numpy
# (as before), float32 on the devices (design/native-build.md: the device
# paths compute in float32; Metal has no float64)
PATTERN_DTYPE = {
    Backend.CPU: np.dtype(np.float64),
    Backend.CUDA: np.dtype(np.float32),
    Backend.METAL: np.dtype(np.float32),
}
# The float dtype error_diffusion_dithering gives an image that is neither
# float32 nor float64, per backend (Metal has no float64)
DITHER_DEFAULT_DTYPE = {
    Backend.CPU: np.dtype(np.float64),
    Backend.CUDA: np.dtype(np.float64),
    Backend.METAL: np.dtype(np.float32),
}
TWO_PI = 2.0 * math.pi
DIFFUSION_MAPS = {}
DIFFUSION_MAPS["floyd-steinberg"] = np.array(
    [
        [1, 0, 7, 16],
        [-1, 1, 3, 16],
        [0, 1, 5, 16],
        [1, 1, 1, 16],
    ]
)
DIFFUSION_MAPS["atkinson"] = np.array(
    [
        [1, 0, 1, 8],
        [2, 0, 1, 8],
        [-1, 1, 1, 8],
        [0, 1, 1, 8],
        [1, 1, 1, 8],
        [0, 2, 1, 8],
    ]
)
DIFFUSION_MAPS["jarvis-judice-ninke"] = np.array(
    [
        [1, 0, 7, 48],
        [2, 0, 5, 48],
        [-2, 1, 3, 48],
        [-1, 1, 5, 48],
        [0, 1, 7, 48],
        [1, 1, 5, 48],
        [2, 1, 3, 48],
        [-2, 2, 1, 48],
        [-1, 2, 3, 48],
        [0, 2, 5, 48],
        [1, 2, 3, 48],
        [2, 2, 1, 48],
    ]
)
DIFFUSION_MAPS["stucki"] = np.array(
    [
        [1, 0, 8, 42],
        [2, 0, 4, 42],
        [-2, 1, 2, 42],
        [-1, 1, 4, 42],
        [0, 1, 8, 42],
        [1, 1, 4, 42],
        [2, 1, 2, 42],
        [-2, 2, 1, 42],
        [-1, 2, 2, 42],
        [0, 2, 4, 42],
        [1, 2, 2, 42],
        [2, 2, 1, 42],
    ]
)
DIFFUSION_MAPS["burkes"] = np.array(
    [
        [1, 0, 8, 32],
        [2, 0, 4, 32],
        [-2, 1, 2, 32],
        [-1, 1, 4, 32],
        [0, 1, 8, 32],
        [1, 1, 4, 32],
        [2, 1, 2, 32],
    ]
)
DIFFUSION_MAPS["sierra3"] = np.array(
    [
        [1, 0, 5, 32],
        [2, 0, 3, 32],
        [-2, 1, 2, 32],
        [-1, 1, 4, 32],
        [0, 1, 5, 32],
        [1, 1, 4, 32],
        [2, 1, 2, 32],
        [-1, 2, 2, 32],
        [0, 2, 3, 32],
        [1, 2, 2, 32],
    ]
)
DIFFUSION_MAPS["sierra2"] = np.array(
    [
        [1, 0, 4, 16],
        [2, 0, 3, 16],
        [-2, 1, 1, 16],
        [-1, 1, 2, 16],
        [0, 1, 3, 16],
        [1, 1, 2, 16],
        [2, 1, 1, 16],
    ]
)
DIFFUSION_MAPS["sierra-2-4a"] = np.array(
    [
        [1, 0, 2, 4],
        [-1, 1, 1, 4],
        [0, 1, 1, 4],
    ]
)


class SLMscreen:
    """Borderless full-screen window on the SLM's monitor.

    Needs the `slm` extra (opencv-python, screeninfo), imported on use only.
    """

    def __init__(self, position: int, name: str = "SLM"):
        """Initializes the SLM screen

        Args:
            position (int): Position of the SLM screen
            name (str, optional): Name of the SLM window. Defaults to "SLM".
        """
        import cv2
        import screeninfo

        self.shift = None
        for m in screeninfo.get_monitors():
            if m.name is None:
                continue
            if str(position) in m.name:
                self.shift = m.x
                self.resX = m.width
                self.resY = m.height
        if self.shift is None:
            raise ConnectionError("Could not find SLM !")
        else:
            self.name = name
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.moveWindow(name, self.shift, 0)
            cv2.setWindowProperty(
                name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
            self.update(np.ones((self.resY, self.resX), dtype=np.uint8))

    def update(self, A: np.ndarray, delay: int = 1):
        """Updates the pattern on the SLM

        Args:
            A (np.ndarray): Array
            delay (int, optional): Delay in ms. Defaults to 1.
        """
        import cv2

        assert (
            A.dtype == np.uint8
        ), "Only 8 bits patterns are supported by the SLM !"
        cv2.imshow(self.name, A)
        cv2.waitKey(1 + delay)

    def close(self):
        import cv2

        cv2.destroyWindow(self.name)


@numba.njit(cache=True, parallel=True, boundscheck=False)
def _inv_sinc(y: np.ndarray, x_nodes: np.ndarray) -> np.ndarray:
    """Linear interpolation of x(t), t = sqrt(1 - y), on uniform nodes in t.

    Args:
        y (np.ndarray): 1-D values, clamped to [0, 1]; NaN gives NaN.
        x_nodes (np.ndarray): x(t) at t = k / (len(x_nodes) - 1).

    Returns:
        np.ndarray: x for each y.
    """
    last = x_nodes.shape[0] - 1
    out = np.empty(y.shape, dtype=np.float64)
    for k in numba.prange(y.shape[0]):
        if np.isnan(y[k]):
            out[k] = np.nan
        else:
            pos = math.sqrt(1.0 - min(max(y[k], 0.0), 1.0)) * last
            node = min(int(pos), last - 1)
            frac = pos - node
            out[k] = x_nodes[node] + frac * (x_nodes[node + 1] - x_nodes[node])
    return out


@cache
def _inv_sinc_table(backend: Backend) -> Any:
    """INV_SINC_X as float32 on a device backend, uploaded once."""
    return kernels.kernels_of(backend).from_host(INV_SINC_X.astype(np.float32))


def _slm_kernels() -> ModuleType:
    """PhaseUtils.kernels.slm, imported on first use (it loads the native library)."""
    from .kernels import slm

    return slm


def _common_backend(*arrays: Any) -> Backend:
    """Return the backend of arrays of one array library.

    Raises:
        TypeError: If they are not numpy, cupy or mlx arrays of one library.
    """
    backends = {kernels.backend_of(A) for A in arrays}
    if len(backends) > 1:
        raise TypeError(
            "the arrays must come from one array library, not "
            f"{sorted(backend.value for backend in backends)}"
        )
    else:
        return backends.pop()


def inv_sinc(y: Any) -> Any:
    """Inverse of sin(x)/x on x in [-pi, 0].

    Args:
        y (Any): Values in [0, 1], a numpy (or array-like), cupy or mlx
          array. Values outside are clamped: below 0 gives -pi, above 1
          gives 0.

    Returns:
        Any: x in [-pi, 0] such that sin(x)/x = y, with the shape and array
          library of y: float64 on numpy, float32 on the devices.
    """
    backend = kernels.find_backend(y) or Backend.CPU
    match backend:
        case Backend.CPU:
            y = np.asarray(y, dtype=np.float64)
            return _inv_sinc(y.ravel(), INV_SINC_X).reshape(y.shape)
        case _:
            dev = kernels.kernels_of(backend)
            return _slm_kernels().inv_sinc(dev, y, _inv_sinc_table(backend))


def _check_cal_value(cal_value: float) -> None:
    """Raise ValueError unless 0 < cal_value <= UINT8_MAX (no uint8 wrap)."""
    if not 0 < cal_value <= UINT8_MAX:
        raise ValueError(
            f"cal_value must be in (0, {UINT8_MAX}] for uint8 patterns, "
            f"got {cal_value}"
        )


@numba.njit(fastmath=True, cache=True, parallel=True, boundscheck=False)
def _phase_amplitude(
    x_amp: np.ndarray, phase: np.ndarray, grat: np.ndarray
) -> np.ndarray:
    """Bolduc et al. hologram in units of 2pi, in a new array.

    Args:
        x_amp (np.ndarray): inv_sinc of the normalised amplitude, in [-pi, 0].
        phase (np.ndarray): Target phase in rad.
        grat (np.ndarray): Grating in units of its period, in [0, 1).

    Returns:
        np.ndarray: M * Mod(F + 2pi grat, 2pi) / 2pi, in [0, 1).
    """
    out = np.empty(x_amp.shape, dtype=np.float64)
    for i in numba.prange(x_amp.shape[0]):
        for j in range(x_amp.shape[1]):
            # eq. 4: M = 1 + sinc^-1(A) / pi
            mod_depth = 1.0 + x_amp[i, j] / np.pi
            # eq. 9 with F = phase - pi * M
            arg = phase[i, j] - np.pi * mod_depth + 2.0 * np.pi * grat[i, j]
            out[i, j] = mod_depth * (arg % (2.0 * np.pi)) / (2.0 * np.pi)
    return out


def _device_nanmax(backend: Backend, A: Any) -> Any:
    """Return the largest value of a device array, NaN ignored, on the device."""
    xp = kernels.kernels_of(backend).xp
    match backend:
        case Backend.CUDA:
            return xp.nanmax(A)
        case Backend.METAL:
            return xp.max(xp.where(xp.isnan(A), -math.inf, A))
        case _:
            raise AssertionError(f"{backend} is not a device backend")


def phase_amplitude(
    amp: Any,
    phase: Any,
    grat: Any | None = None,
    theta: int = 45,
    pitch: int = 8,
    cal_value: int = DEFAULT_CAL_VALUE,
) -> Any:
    """Function to generate SLM pattern with given amplitude and phase
    Based on Bolduc et al. Exact solution to simultaneous intensity and
    phase encryption with a single phase-only hologram
    https://opg.optica.org/ol/fulltext.cfm?uri=ol-38-18-3546&id=260924

    The first diffraction order of the pattern has amplitude
    amp / (max(amp) + AMP_NORM_EPS) and phase `phase` (up to a constant).
    The inputs are not modified; integer arrays are accepted. numpy runs in
    float64; cupy and mlx run one float32 kernel (shared_source/slm.h), the
    grating of their backend cached on the device.

    Args:
        amp (Any): Amplitude mask (not intensity), any real dtype: a numpy,
          cupy or mlx array.
        phase (Any): Phase mask in rad, same shape and array library as amp.
        grat (Any, optional): Grating in units of its period, same shape and
          array library as amp. Defaults to ``grating(*amp.shape, theta, pitch)``
          of amp's backend.
        theta (int, optional): Angle of the grating in degrees, used when
          grat is None. Defaults to 45.
        pitch (int, optional): Period of the grating in px, used when grat
          is None. Defaults to 8.
        cal_value (int, optional): Pixel value corresponding to a 2pi
          dephasing on the SLM, in (0, 255]. Defaults to 255.

    Returns:
        Any: The uint8 phase mask to display on the SLM, of amp's library.

    Raises:
        ValueError: If the shapes of amp, phase and grat differ, or cal_value
          is outside (0, 255].
        TypeError: If the arrays come from different array libraries.
    """
    if amp.shape != phase.shape:
        raise ValueError(
            f"Shape mismatch between amp {amp.shape} and phase {phase.shape}"
        )
    _check_cal_value(cal_value)
    backend = _common_backend(amp, phase)
    if grat is None:
        grat = grating(*amp.shape, theta, pitch, backend=backend)
    elif grat.shape != amp.shape:
        raise ValueError(
            f"Shape mismatch between grat {grat.shape} and amp {amp.shape}"
        )
    else:
        _common_backend(amp, grat)
    match backend:
        case Backend.CPU:
            # normalised below 1, the domain of inv_sinc, into a new array
            x_amp = inv_sinc(amp / (np.nanmax(amp) + AMP_NORM_EPS))
            psi = _phase_amplitude(x_amp, phase, grat)
            return np.round(psi * cal_value).astype(np.uint8)
        case _:
            return _slm_kernels().phase_amplitude(
                kernels.kernels_of(backend),
                amp,
                phase,
                grat,
                _inv_sinc_table(backend),
                _device_nanmax(backend, amp),
                AMP_NORM_EPS,
                cal_value,
            )


def phase_only(
    intensity: Any,
    phase: Any,
    theta: int = 45,
    pitch: int = 8,
    cal_value: int = DEFAULT_CAL_VALUE,
) -> Any:
    """Function to generate SLM pattern with only phase

    The inputs are not modified; integer arrays are accepted. numpy runs in
    float64; cupy and mlx run one float32 kernel (shared_source/slm.h).

    Args:
        intensity (Any): Intensity mask, only checked against the shape of
          phase: a phase-only pattern does not use it.
        phase (Any): Phase mask in rad, a numpy, cupy or mlx array.
        theta (int, optional): Angle of the grating in degrees. Defaults to 45.
        pitch (int, optional): Period of the grating in px. Defaults to 8.
        cal_value (int, optional): Pixel value corresponding to a 2pi
          dephasing on the SLM, in (0, 255]. Defaults to 255.

    Returns:
        Any: The uint8 phase mask to display on the SLM, of phase's library,
          floor(Mod(phase + 2pi grat, 2pi) / 2pi * cal_value)

    Raises:
        ValueError: If the shapes of intensity and phase differ, or cal_value
          is outside (0, 255].
    """
    if intensity.shape != phase.shape:
        raise ValueError(
            f"Shape mismatch between intensity {intensity.shape} and phase "
            f"{phase.shape}"
        )
    _check_cal_value(cal_value)
    backend = kernels.backend_of(phase)
    grat = grating(*phase.shape, theta, pitch, backend=backend)
    match backend:
        case Backend.CPU:
            phase_map = np.mod(phase + 2.0 * np.pi * grat, 2.0 * np.pi)
            return np.floor(phase_map / (2.0 * np.pi) * cal_value).astype(np.uint8)
        case _:
            return _slm_kernels().phase_only(
                kernels.kernels_of(backend), phase, grat, cal_value
            )


def mgrid(m: int, n: int, *, backend: Backend = Backend.CPU) -> tuple[Any, Any]:
    """mgrid in i,j indexing style, on a backend

    Args:
        m (int) : size along i axis
        n (int) : size along j axis
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        tuple: yy, xx, int64 (m, n) arrays like numpy's
          meshgrid(indexing="ij")
    """
    dev = kernels.kernels_of(backend)
    rows = dev.cast(dev.xp.arange(m), np.int64)
    cols = dev.cast(dev.xp.arange(n), np.int64)
    yy, xx = dev.xp.meshgrid(rows, cols, indexing="ij")
    return yy, xx


@numba.njit(fastmath=True, cache=True, parallel=True, boundscheck=False)
def _grating(m: int, n: int, theta: float, pitch: int) -> np.ndarray:
    grating = np.zeros((m, n), dtype=np.float32)
    c = math.cos(np.pi / 180 * theta)
    s = math.sin(np.pi / 180 * theta)
    for i in numba.prange(m):
        for j in numba.prange(n):
            grating[i, j] = c * i + s * j
            grating[i, j] %= pitch
            grating[i, j] /= pitch
    return grating


@lru_cache(maxsize=GRATING_CACHE_SIZE)
def grating(
    m: int,
    n: int,
    theta: float = 90,
    pitch: int = 8,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Generates a grating of size (m, n)

    The array is cached and shared between calls, so it is read-only (numpy,
    mlx) or must be treated as such (cupy): copy it before modifying it. A
    device's is numpy's, uploaded once.

    Args:
        m (int): Size along i axis
        n (int): Size along j axis
        theta (float, optional): Angle of the grating in degrees.
          Defaults to 90.
        pitch (int, optional): Pixel pitch. Defaults to 8.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: float32 array ((cos(theta) i + sin(theta) j) mod pitch) / pitch
    """
    match backend:
        case Backend.CPU:
            out = _grating(m, n, theta, pitch)
            out.setflags(write=False)
            return out
        case _:
            host = grating(m, n, theta, pitch)
            return kernels.kernels_of(backend).from_host(host)


def _dither_dtype(image: Any, backend: Backend) -> np.dtype:
    """The float dtype error_diffusion_dithering returns for an image."""
    # mlx names its dtypes "mlx.core.float32"
    name = str(image.dtype).rsplit(".", 1)[-1]
    match name:
        case "float32" | "float64":
            return np.dtype(name)
        case _:
            return DITHER_DEFAULT_DTYPE[backend]


def error_diffusion_dithering(
    image: Any, diff_map: np.ndarray = DIFFUSION_MAPS["floyd-steinberg"]
) -> Any:
    """Perform image dithering by error diffusion method.

    Reference:
        http://bisqwit.iki.fi/jutut/kuvat/ordered_dither/error_diffusion.txt

    Call the diffusion maps as SLM.DIFFUSION_MAPS["map_name"].

    Quantization error of *current* pixel is added to the pixels
    on the right and below according to the formulas below.
    This works nicely for most static pictures, but causes
    an avalanche of jittering artifacts if used in animation.

    Each pixel is rounded to the nearest integer (ties to even) and its
    error times numerator / denominator (rounded to the image's dtype) is
    added to the pixels the map names, in the order of a row-by-row scan.
    libphaseutils_cpu runs the rows in parallel, each behind those it reads,
    bit for bit the sequential scan; cupy and mlx images are dithered there
    and copied back: faster than a one-group wavefront kernel, measured at
    1200x1920 in float32 (7.7 against 10.6 ms on an RTX 3050 with a
    4-core Ryzen, 3.6 against 13.3 ms on Apple Metal).

    Floyd-Steinberg::

              *  7
           3  5  1      / 16

    Jarvis-Judice-Ninke::

              *  7  5
        3  5  7  5  3
        1  3  5  3  1   / 48

    Stucki::

              *  8  4
        2  4  8  4  2
        1  2  4  2  1   / 42

    Burkes::

              *  8  4
        2  4  8  4  2   / 32


    Sierra3::

              *  5  3
        2  4  5  4  2
           2  3  2      / 32

    Sierra2::

              *  4  3
        1  2  3  2  1   / 16

    Sierra-2-4A::

              *  2
           1  1         / 4

    Stevenson-Arce::

                      *   .  32
        12   .   26   .  30   .  16
        .   12    .  26   .  12   .
        5    .   12   .  12   .   5    / 200

    Atkinson::

              *   1   1    / 8
          1   1   1
              1

    Args:
        image (Any): The 2-D image to dither, a numpy, cupy or mlx array; it
          is not modified.
        diff_map (np.ndarray): The error diffusion map to use, rows dx, dy,
          numerator, denominator with dy > 0, or dy = 0 and dx > 0.

    Returns:
        Any: The dithered image, a new array of image's library: float32 or
          float64 as image, else float64 (float32 on mlx).

    Raises:
        ValueError: If image is not 2-D or diff_map diffuses backwards.
    """
    if len(image.shape) != 2:
        raise ValueError(
            f"error_diffusion_dithering takes a 2-D image, not {image.shape}"
        )
    backend = kernels.backend_of(image)
    dev = kernels.kernels_of(backend)
    host = np.asarray(dev.to_host(image), dtype=_dither_dtype(image, backend))
    return dev.from_host(_slm_kernels().error_diffusion(host, diff_map))


def _axes(m: int, n: int, backend: Backend) -> tuple[ModuleType, Any, Any]:
    """Return a backend's kernels module and its (m, 1) row and (1, n) column
    indices, in PATTERN_DTYPE."""
    dev = kernels.kernels_of(backend)
    dtype = PATTERN_DTYPE[backend]
    rows = dev.cast(dev.xp.arange(m), dtype).reshape(m, 1)
    cols = dev.cast(dev.xp.arange(n), dtype).reshape(1, n)
    return dev, rows, cols


def _wrap(phi: Any, xp: ModuleType) -> Any:
    """phi wrapped to (-pi, pi], as np.angle(np.exp(1j * phi))."""
    return phi - TWO_PI * xp.ceil((phi - math.pi) / TWO_PI)


def _square(A: Any) -> Any:
    """A * A: exact where MLX's A**2 (a pow) is not."""
    return A * A


def circle(
    m: int,
    n: int,
    R: int | float,
    width: int | float = 20,
    value: int = 255,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Draws a circle

    Args:
        m (int): Size in i
        n (int): Size in j
        R (int): Radius in px
        width (int, optional): Width of the circle in px. Defaults to 20.
        value (int, optional): Value inside the circle. Defaults to 255.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: uint8 array, value where R - width / 2 < r < R + width / 2 with
          r the distance to (m // 2, n // 2), 0 elsewhere
    """
    dev, ii, jj = _axes(m, n, backend)
    x, y = jj - n // 2, ii - m // 2
    r2 = x * x + y * y
    inner, outer = R - width / 2, R + width / 2
    # r > inner and r < outer, compared squared: exact for integer r**2
    lower = inner * inner if inner >= 0 else -1.0
    upper = outer * outer if outer > 0 else 0.0
    return dev.cast(dev.xp.where((r2 > lower) & (r2 < upper), value, 0), np.uint8)


def disk(
    m: int, n: int, R: int, value: int = 255, *, backend: Backend = Backend.CPU
) -> Any:
    """Draws a disk

    Args:
        m (int): Size in i
        n (int): Size in j
        R (int): Radius in px
        value (int, optional): Value inside the circle. Defaults to 255.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: uint8 array, value where the distance to (m / 2, n / 2) is
          below R, 0 elsewhere
    """
    dev, ii, jj = _axes(m, n, backend)
    x, y = jj - n / 2, ii - m / 2
    r2 = x * x + y * y
    upper = R * R if R > 0 else 0.0
    return dev.cast(dev.xp.where(r2 < upper, value, 0), np.uint8)


def hyper_gaussian(
    m: int,
    n: int,
    R: int,
    k: float,
    value: int = 255,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Draw a hypergaussian.

    Args:
        m (int): Size in i
        n (int): Size in j
        R (int): Radius in px
        k (float): Order: exp(-(r / R)**k)
        value (int, optional): Unused, kept for the signature.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: The beam profile exp(-(r / R)**k), r the distance to
          (m / 2, n / 2).
    """
    dev, ii, jj = _axes(m, n, backend)
    x, y = jj - n / 2, ii - m / 2
    radii = dev.xp.sqrt(x * x + y * y)
    return dev.xp.exp(-((radii / R) ** k))


def cross(
    m: int,
    n: int,
    i0: int | None = None,
    j0: int | None = None,
    width: int = 2,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Defines a cross pattern for alignment

    Args:
        m (int): Size in i
        n (int): Size in j
        i0 (int, optional): Row of the horizontal bar. Defaults to m // 2.
        j0 (int, optional): Column of the vertical bar. Defaults to n // 2.
        width (int, optional): Width of the cross in px. Defaults to 2.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: uint8 array, 1 on the rows i0 - width // 2 to
          i0 - width // 2 + width - 1 and on the same columns around j0,
          0 elsewhere
    """
    i0 = m // 2 if i0 is None else i0
    j0 = n // 2 if j0 is None else j0
    dev, ii, jj = _axes(m, n, backend)
    row0, col0 = i0 - width // 2, j0 - width // 2
    rows = (ii >= row0) & (ii < row0 + width)
    cols = (jj >= col0) & (jj < col0 + width)
    return dev.cast(rows | cols, np.uint8)


def snake_instability(m: int, n: int, *, backend: Backend = Backend.CPU) -> Any:
    """Defines a phase slip to observe the snake instability phenomena

    Args:
        m (int): Size in i
        n (int): Size in j
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: The phase mask to display on the SLM: pi on the rows from
          m // 2, 0 above
    """
    dev, ii, jj = _axes(m, n, backend)
    out = dev.xp.where((ii >= m // 2) & (jj >= 0), math.pi, 0.0)
    return dev.cast(out, PATTERN_DTYPE[backend])


def checkerboard(
    m: int, n: int, gridsize: int = 20, *, backend: Backend = Backend.CPU
) -> Any:
    """Defines a square checkerboard pattern for camera alignment

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        gridsize (int, optional): Size of the board squares. Defaults to 20.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: bool array, True on the squares (i // gridsize + j // gridsize)
          odd
    """
    _, ii, jj = _axes(m, n, backend)
    condx = ii % (2 * gridsize) < gridsize
    condy = jj % (2 * gridsize) < gridsize
    return condx != condy


def vortex(
    m: int,
    n: int,
    i: int | float,
    j: int | float,
    ll: int,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Defines a vortex phase pattern

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        i (int): i position of vortex
        j (int): j position of vortex
        ll (int): Charge of vortex
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: The phase mask to display on the SLM, ll * arctan2(j' - j,
          i' - i) wrapped to (-pi, pi], 0 at the core
    """
    dev, ii, jj = _axes(m, n, backend)
    return _wrap(ll * dev.xp.arctan2(jj - j, ii - i), dev.xp)


def jrs(
    m: int,
    n: int,
    y0: int | float,
    x0: int | float,
    Mach: float,
    xi: float,
    *,
    backend: Backend = Backend.CPU,
) -> tuple[Any, Any]:
    """Define a JRS phase pattern

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        y0 (float): i position of center
        x0 (float): j position of center
        Mach (float): velocity of the jrs over the speed of sound
        xi (float): healing length in px
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        tuple: The amplitude and the phase mask to display on the SLM
    """
    dev, y, x = _axes(m, n, backend)
    x = x - x0
    y = y - y0
    eps = math.sqrt(1 - Mach**2)
    y2, x2 = y * y, x * x
    denominator = 3 / 2 + eps**4 * y2 / xi**2 + eps**2 * x2 / xi**2
    amp = 1 - 4 * eps**2 * (
        (3 / 2 + eps**4 * y2 / xi**2 - eps**2 * x2 / xi**2)
        / (denominator * denominator)
    )
    amp = dev.xp.sqrt(amp)
    phi = -2 * math.sqrt(2) * eps * (eps * x / xi) / denominator
    return amp, phi


def black_hole_phase_profile(
    m: int,
    n: int,
    x_center: float,
    y_center: float,
    ll: int = 1,
    *,
    r_velocity: float,
    SLM_pitch: float = 8e-6,
    backend: Backend = Backend.CPU,
) -> Any:
    """Defines a 2D Kerr rotating black hole profile

    Phase ll * atan2(y, x) - 2pi sqrt(r / r_velocity), with x, y in m from
    the vortex at (x_center, y_center) px from the pattern centre.

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        x_center (float): x (column) offset of the vortex in px
        y_center (float): y (row) offset of the vortex in px
        ll (int): Charge of the vortex
        r_velocity (float): Length scale of the radial phase in m, > 0
        SLM_pitch (float): Pixel pitch of the SLM in m
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: The phase mask to display on the SLM, wrapped to (-pi, pi]

    Raises:
        ValueError: If r_velocity <= 0.
    """
    if r_velocity <= 0:
        raise ValueError(f"r_velocity must be > 0, got {r_velocity}")
    dev, ii, jj = _axes(m, n, backend)
    XX = (jj - n / 2) * SLM_pitch - x_center * SLM_pitch
    YY = (ii - m / 2) * SLM_pitch - y_center * SLM_pitch
    vortex_phase = dev.xp.arctan2(YY, XX)
    r = dev.xp.sqrt(XX * XX + YY * YY)
    radial_velocity = -2.0 * math.pi * dev.xp.sqrt(r / r_velocity)
    return _wrap(vortex_phase * ll + radial_velocity, dev.xp)


def bragg_density_profile(
    m: int,
    n: int,
    kp: float,
    alpha: float = 0.1,
    SLM_pitch: float = 8.0e-6,
    width: int = 250,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Generates a density modulation in cos(kp*xx)

    Args:
        m (int): Number of rows
        n (int): Number of columns
        kp (float): Wavevector in m^-1
        alpha (float, optional): Modulation depth. Defaults to 0.1.
        SLM_pitch (float, optional): SLM pixel pitch in m. Defaults to 8.0e-6
        width (int, optional): Width of the strip pattern on the SLM in pixels
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: 1 - alpha (1 + cos(2 pi kp j SLM_pitch)) / 2 on the `width` rows
          from m // 2 - width // 2 (clipped at row 0), 0 elsewhere
    """
    dev, ii, jj = _axes(m, n, backend)
    inten = 1 - alpha * (1 + dev.xp.cos(2 * math.pi * kp * jj * SLM_pitch)) / 2
    start = m // 2 - width // 2
    out = dev.xp.where((ii >= start) & (ii < start + width), inten, 0.0)
    return dev.cast(out, PATTERN_DTYPE[backend])


def codify_two_values(
    m: int,
    n: int,
    f1: float,
    f2: float,
    size: int = 16,
    max_value: float = 2.0 * np.pi,
    x_shift: int = 0,
    y_shift: int = 0,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Defines a two value codification for the extreme learning machines

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        f1 (float): first value to encode on the beam
        f2 (float): second value to encode on the beam
        size (int): Half width of the codification square zone. Default is 16
        max_value (float): Max phase value availabe for the codification.
          Default is 2pi
        x_shift (int): Shift to apply along the x coordinate to the phase mask.
                       Default is 0
        y_shift (int): Shift to apply along the y coordinate to the phase mask.
                       Default is 0
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: The phase mask to display on the SLM: f1 max_value on the left
          half of the 2 size x 2 size square about the centre (shifted), f2
          max_value on its right half, wrapped to (-pi, pi], 0 elsewhere
    """
    dev, ii, jj = _axes(m, n, backend)
    top, bottom = int(m / 2 - size - y_shift), int(m / 2 + size - y_shift)
    left, right = int(n / 2 - size - x_shift), int(n / 2 + size - x_shift)
    rows = (ii >= top) & (ii < bottom)
    first = rows & (jj >= left) & (jj < left + size)
    second = rows & (jj >= left + size) & (jj < right)
    mask = dev.xp.where(first, f1, dev.xp.where(second, f2, 0.0))
    return dev.cast(_wrap(mask * max_value, dev.xp), PATTERN_DTYPE[backend])


def hyberbolic_tangent(
    m: int,
    n: int,
    width: float,
    contrast: float = 1,
    angle: float = 0,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Generate a hyberbolic tangent profile.
    This generates a smoothed jump from 1-contrast to contrast
    using a tanh function.

    Args:
        m (int): Height of the pattern
        n (int): Width of the pattern
        width (float): Width of the transition zone
        contrast (float, optional): Height difference between the two zones.
        Defaults to 1.
        angle (float, optional): Angle of the transition zone.
        Defaults to 0 (vertical).
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.
    """
    angle = math.pi * angle / 180
    dev, y, x = _axes(m, n, backend)
    x = x - n / 2.0
    y = y - m / 2.0
    jump = dev.xp.tanh(math.cos(angle) * x / width + math.sin(angle) * y / width)
    jump = (jump + 1) / 2
    return 1 - contrast + contrast * jump


def hyberbolic_tangent_2d(
    m: int,
    n: int,
    contrast: float = 1,
    angle: float = 90,
    pos: tuple = (0, 0),
    xi: float = 1,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Generate a 2d hyberbolic tangent profile.
    This generates a smoothed jump from 1-contrast to contrast
    using a tanh function.

    Args:
        m (int): Height of the pattern
        n (int): Width of the pattern
        contrast (float, optional): Height difference between the two zones.
        Defaults to 1.
        angle (float, optional): Angle of the transition zone.
        Defaults to 90.
        pos (tuple, optional): Shift (x, y) of the centre in px.
        xi (float, optional): Width of the transition zone.
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.
    """
    angle = math.pi * angle / 180
    dev, y, x = _axes(m, n, backend)
    x = x - n / 2.0 + pos[0]
    y = y - m / 2.0 + pos[1]
    c, s = math.cos(angle), math.sin(angle)
    jump = dev.xp.tanh(
        dev.xp.sqrt(_square(c * x + s * y) + _square(c * x - s * y)) / (math.sqrt(2) * xi)
    )
    return 1 - contrast + contrast * jump


def lens(
    m: int,
    n: int,
    f: float,
    d: float = 8e-6,
    wvl: float = 780e-9,
    *,
    backend: Backend = Backend.CPU,
) -> Any:
    """Lens phase profile.

    Args:
        m (int): Rows
        n (int): Cols
        f (float): Focal length in m
        d (float): Pixel pitch of the slm in m
        wvl (float): Wavelength in m
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        Any: The lens phase profile pi r^2 / (wvl f), wrapped to (-pi, pi]
    """
    dev, ii, jj = _axes(m, n, backend)
    x = (jj - n / 2) * d
    y = (ii - m / 2) * d
    return _wrap(TWO_PI * (x * x + y * y) / (2 * f * wvl), dev.xp)


def smooth_ring(
    m: int,
    n: int,
    ell: int,
    p: float,
    r0: float,
    dr: float,
    *,
    backend: Backend = Backend.CPU,
) -> tuple[Any, Any]:
    """Ring of charge ell and radial phase p r.

    Args:
        m (int): Rows
        n (int): Cols
        ell (int): Azimuthal charge
        p (float): Radial phase gradient in rad / px
        r0 (float): Ring radius in px
        dr (float): Ring width in px
        backend (Backend, optional): Array library of the result. Defaults
          to numpy.

    Returns:
        tuple: The amplitude exp(-(r - r0)^2 / (dr / 2)^2) and the phase
          ell theta + p r wrapped to (-pi, pi], about (m / 2, n / 2)
    """
    dev, y, x = _axes(m, n, backend)
    x = x - n / 2
    y = y - m / 2
    r = dev.xp.sqrt(x * x + y * y)
    theta = dev.xp.arctan2(y, x)
    amp = dev.xp.exp(-_square(r - r0) / (dr / 2) ** 2)
    return amp, _wrap(ell * theta + p * r, dev.xp)
