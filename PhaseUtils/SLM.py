# -*- coding: utf-8 -*-
"""
Created by Tangui Aladjidi at 19/03/2021
"""

import math
from functools import lru_cache
from typing import Any

import numba
import numpy as np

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
# Number of (m, n, theta, pitch) gratings kept by grating's cache
GRATING_CACHE_SIZE = 10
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


def inv_sinc(y: np.ndarray) -> np.ndarray:
    """Inverse of sin(x)/x on x in [-pi, 0].

    Args:
        y (np.ndarray): Values in [0, 1]. Values outside are clamped: below 0
          gives -pi, above 1 gives 0.

    Returns:
        np.ndarray: x in [-pi, 0] such that sin(x)/x = y, as float64, with
          the shape of y.
    """
    y = np.asarray(y, dtype=np.float64)
    return _inv_sinc(y.ravel(), INV_SINC_X).reshape(y.shape)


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


def phase_amplitude(
    amp: np.ndarray,
    phase: np.ndarray,
    grat: np.ndarray | None = None,
    theta: int = 45,
    pitch: int = 8,
    cal_value: int = DEFAULT_CAL_VALUE,
) -> np.ndarray:
    """Function to generate SLM pattern with given amplitude and phase
    Based on Bolduc et al. Exact solution to simultaneous intensity and
    phase encryption with a single phase-only hologram
    https://opg.optica.org/ol/fulltext.cfm?uri=ol-38-18-3546&id=260924

    The first diffraction order of the pattern has amplitude
    amp / (max(amp) + AMP_NORM_EPS) and phase `phase` (up to a constant).
    The inputs are not modified; integer arrays are accepted.

    Args:
        amp (np.ndarray): Amplitude mask (not intensity), any real dtype.
        phase (np.ndarray): Phase mask in rad, same shape as amp.
        grat (np.ndarray, optional): Grating in units of its period, same
          shape as amp. Defaults to grating(*amp.shape, theta, pitch).
        theta (int, optional): Angle of the grating in degrees, used when
          grat is None. Defaults to 45.
        pitch (int, optional): Period of the grating in px, used when grat
          is None. Defaults to 8.
        cal_value (int, optional): Pixel value corresponding to a 2pi
          dephasing on the SLM, in (0, 255]. Defaults to 255.

    Returns:
        np.ndarray: The uint8 phase mask to display on the SLM

    Raises:
        ValueError: If the shapes of amp, phase and grat differ, or cal_value
          is outside (0, 255].
    """
    if amp.shape != phase.shape:
        raise ValueError(
            f"Shape mismatch between amp {amp.shape} and phase {phase.shape}"
        )
    _check_cal_value(cal_value)
    if grat is None:
        grat = grating(*amp.shape, theta, pitch)
    elif grat.shape != amp.shape:
        raise ValueError(
            f"Shape mismatch between grat {grat.shape} and amp {amp.shape}"
        )
    # normalised below 1, the domain of inv_sinc, into a new array
    x_amp = inv_sinc(amp / (np.nanmax(amp) + AMP_NORM_EPS))
    psi = _phase_amplitude(x_amp, phase, grat)
    return np.round(psi * cal_value).astype(np.uint8)


def phase_only(
    intensity: np.ndarray,
    phase: np.ndarray,
    theta: int = 45,
    pitch: int = 8,
    cal_value: int = DEFAULT_CAL_VALUE,
) -> np.ndarray:
    """Function to generate SLM pattern with only phase

    The inputs are not modified; integer arrays are accepted.

    Args:
        intensity (np.ndarray): Intensity mask, only checked against the
          shape of phase: a phase-only pattern does not use it.
        phase (np.ndarray): Phase mask in rad
        theta (int, optional): Angle of the grating in degrees. Defaults to 45.
        pitch (int, optional): Period of the grating in px. Defaults to 8.
        cal_value (int, optional): Pixel value corresponding to a 2pi
          dephasing on the SLM, in (0, 255]. Defaults to 255.

    Returns:
        np.ndarray: The uint8 phase mask to display on the SLM,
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
    grat = grating(*phase.shape, theta, pitch)
    phase_map = np.mod(phase + 2.0 * np.pi * grat, 2.0 * np.pi)
    return np.floor(phase_map / (2.0 * np.pi) * cal_value).astype(np.uint8)


@lru_cache(maxsize=10)
@numba.njit(cache=True, parallel=True, boundscheck=False)
def mgrid(m: int, n: int):
    """Numba compatible mgrid in i,j indexing style

    Args:
        m (int) : size along i axis
        n (int) : size along j axis
    Returns:
        np.ndarray: xx, yy like numpy's meshgrid
    """
    xx = np.empty((m, n), dtype=np.uint64)
    yy = np.empty((m, n), dtype=np.uint64)
    for i in numba.prange(m):
        for j in numba.prange(n):
            xx[i, j] = j
            yy[i, j] = i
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
def grating(m: int, n: int, theta: float = 90, pitch: int = 8) -> np.ndarray:
    """Generates a grating of size (m, n)

    The array is cached and shared between calls, so it is read-only: copy
    it before modifying it.

    Args:
        m (int): Size along i axis
        n (int): Size along j axis
        theta (float, optional): Angle of the grating in degrees.
          Defaults to 90.
        pitch (int, optional): Pixel pitch. Defaults to 8.

    Returns:
        np.ndarray: Read-only float32 array
          ((cos(theta) i + sin(theta) j) mod pitch) / pitch
    """
    out = _grating(m, n, theta, pitch)
    out.setflags(write=False)
    return out


@numba.njit(fastmath=True, cache=True, boundscheck=False)
def error_diffusion_dithering(ni, diff_map=DIFFUSION_MAPS["floyd-steinberg"]):
    """Perform image dithering by error diffusion method.

    Reference:
        http://bisqwit.iki.fi/jutut/kuvat/ordered_dither/error_diffusion.txt

    Call the diffusion maps as SLM.DIFFUSION_MAPS["map_name"].

    Quantization error of *current* pixel is added to the pixels
    on the right and below according to the formulas below.
    This works nicely for most static pictures, but causes
    an avalanche of jittering artifacts if used in animation.

    Floyd-Steinberg:

              *  7
           3  5  1      / 16

    Jarvis-Judice-Ninke:

              *  7  5
        3  5  7  5  3
        1  3  5  3  1   / 48

    Stucki:

              *  8  4
        2  4  8  4  2
        1  2  4  2  1   / 42

    Burkes:

              *  8  4
        2  4  8  4  2   / 32


    Sierra3:

              *  5  3
        2  4  5  4  2
           2  3  2      / 32

    Sierra2:

              *  4  3
        1  2  3  2  1   / 16

    Sierra-2-4A:

              *  2
           1  1         / 4

    Stevenson-Arce:

                      *   .  32
        12   .   26   .  30   .  16
        .   12    .  26   .  12   .
        5    .   12   .  12   .   5    / 200

    Atkinson:

              *   1   1    / 8
          1   1   1
              1

    Args:
        image (np.ndarray): The image to apply error
          diffusion dithering to.
        diff_map (np.ndarray): The error diffusion map to use.
    Returns:
        ni (np.ndarray): The error diffusion dithered array.
    """
    for y in range(ni.shape[0]):
        for x in range(ni.shape[1]):
            old_pixel = ni[y, x]
            new_pixel = np.round(old_pixel)
            quantization_error = old_pixel - new_pixel
            ni[y, x] = new_pixel
            for dx, dy, diffusion_coeff0, diffusion_coeff1 in diff_map:
                xn, yn = x + dx, y + dy
                if (0 <= xn < ni.shape[1]) and (0 <= yn < ni.shape[0]):
                    ni[yn, xn] += (
                        quantization_error * diffusion_coeff0 / diffusion_coeff1
                    )
    return ni


def circle(
    m: int, n: int, R: int | float, width: int | float = 20, value: int = 255
) -> np.ndarray:
    """Draws a circle

    Args:
        m (int): Size in i
        n (int): Size in j
        R (int): Radius in px
        width (int, optional): Width of the circle in px. Defaults to 20.
        value (int, optional): Value inside the circle. Defaults to 255.

    Returns:
        np.ndarray: _description_
    """
    Y, X = np.mgrid[0:m, 0:n]
    X -= n // 2
    Y -= m // 2
    out = np.zeros_like(X, dtype="uint8")
    Radii = np.sqrt(X**2 + Y**2)
    cond = Radii > (R - width / 2)
    cond &= Radii < (R + width / 2)
    out[cond] = value
    return out


def disk(m: int, n: int, R: int, value: int = 255) -> np.ndarray:
    """Draws a disk

    Args:
        m (int): Size in i
        n (int): Size in j
        R (int): Radius in px
        value (int, optional): Value inside the circle. Defaults to 255.

    Returns:
        np.ndarray: _description_
    """
    ii, jj = np.mgrid[0:m, 0:n]
    jj = jj - n / 2
    ii = ii - m / 2
    out = np.zeros_like(ii, dtype="uint8")
    Radii = np.sqrt(ii**2 + jj**2)
    cond = Radii < R
    out[cond] = value
    return out


def hyper_gaussian(
    m: int, n: int, R: int, k: float, value: int = 255
) -> np.ndarray:
    """Draw a hypergaussian.

    Args:
        m (int): Size in i
        n (int): Size in j
        R (int): Radius in px
        value (int, optional): Value inside the circle. Defaults to 255.

    Returns:
        np.ndarray: The beam profile.
    """
    ii, jj = np.mgrid[0:m, 0:n]
    jj = jj - n / 2
    ii = ii - m / 2
    Radii = np.sqrt(ii**2 + jj**2)
    out = np.exp(-(Radii**k) / R**k)
    return out


def _band(centre: int, width: int) -> slice:
    """Slice of the `width` indices from centre - width // 2, clipped at 0."""
    start = centre - width // 2
    return slice(max(start, 0), max(start + width, 0))


def cross(
    m: int,
    n: int,
    i0: int | None = None,
    j0: int | None = None,
    width: int = 2,
) -> np.ndarray:
    """Defines a cross pattern for alignment

    Args:
        m (int): Size in i
        n (int): Size in j
        i0 (int, optional): Row of the horizontal bar. Defaults to m // 2.
        j0 (int, optional): Column of the vertical bar. Defaults to n // 2.
        width (int, optional): Width of the cross in px. Defaults to 2.

    Returns:
        np.ndarray: uint8 array, 1 on the rows i0 - width // 2 to
          i0 - width // 2 + width - 1 and on the same columns around j0,
          0 elsewhere
    """
    i0 = m // 2 if i0 is None else i0
    j0 = n // 2 if j0 is None else j0
    out = np.zeros((m, n), dtype="uint8")
    out[_band(i0, width), :] = 1
    out[:, _band(j0, width)] = 1
    return out


def snake_instability(m: int, n: int) -> np.ndarray:
    """Defines a phase slip to observe the snake instability phenomena

    Args:
        m (int): Size in i
        n (int): Size in j

    Returns:
        np.ndarray: The phase mask to display on the SLM
    """
    out = np.ones((m, n), dtype=float)
    # out[x0-width//2:x0+width//2, :] = 1
    out[int(m / 2) :, :] = -1
    return np.angle(out)


def checkerboard(m: int, n: int, gridsize: int = 20) -> np.ndarray:
    """Defines a square checkerboard pattern for camera alignment

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        gridsize (int, optional): Size of the board squares. Defaults to 20.

    Returns:
        np.ndarray: The phase mask to display on the SLM
    """
    x = np.zeros((m, n), dtype=bool)
    X, Y = np.mgrid[0:m, 0:n]
    condx = X % (2 * gridsize) < gridsize
    condy = Y % (2 * gridsize) < gridsize
    x[np.logical_xor(condx, condy)] = True
    return x


def vortex(
    m: int, n: int, i: int | float, j: int | float, ll: int
) -> np.ndarray:
    """Defines a vortex phase pattern

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        i (int): i position of vortex
        j (int): j position of vortex
        l (int): Charge of vortex

    Returns:
        np.ndarray: The phase mask to display on the SLM
    """
    ii, jj = np.mgrid[0:m, 0:n]
    out = np.angle((ii - i + 1j * (jj - j)) ** ll)
    out[np.isnan(out)] = 0
    return out


def jrs(
    m: int, n: int, y0: int | float, x0: int | float, Mach: float, xi: float
) -> tuple[np.ndarray, np.ndarray]:
    """Define a JRS phase pattern

    Args:
        m (int): Size of the pattern in i
        n (int): Size of the pattern in j
        i (int): i position of center
        j (int): j position of center
        l (int): size of jrs
        velo (float): velocity of the jrs

    Returns:
        np.ndarray: The phase mask to display on the SLM
    """
    y, x = np.mgrid[0:m, 0:n]
    x = x - x0
    y = y - y0
    eps = np.sqrt(1 - Mach**2)
    amp = 1 - 4 * eps**2 * (
        (3 / 2 + eps**4 * y**2 / xi**2 - eps**2 * x**2 / xi**2)
        / (3 / 2 + eps**4 * y**2 / xi**2 + eps**2 * x**2 / xi**2) ** 2
    )
    amp = np.sqrt(amp)
    phi = (
        -2
        * np.sqrt(2)
        * eps
        * (eps * x / xi)
        / (3 / 2 + eps**4 * y**2 / xi**2 + eps**2 * x**2 / xi**2)
    )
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
) -> np.ndarray:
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

    Returns:
        np.ndarray: The phase mask to display on the SLM

    Raises:
        ValueError: If r_velocity <= 0.
    """
    if r_velocity <= 0:
        raise ValueError(f"r_velocity must be > 0, got {r_velocity}")
    XX, YY = np.meshgrid(
        (np.arange(n) - n / 2) * SLM_pitch,
        (np.arange(m) - m / 2) * SLM_pitch,
    )
    XX = XX - x_center * SLM_pitch
    YY = YY - y_center * SLM_pitch
    vortex_phase = np.arctan2(YY, XX)
    r = np.sqrt(XX**2.0 + YY**2.0)
    radial_velocity = -2.0 * np.pi * np.sqrt(r / r_velocity)
    phase_temp = np.exp(1j * vortex_phase * ll + 1j * radial_velocity)
    return np.angle(phase_temp)


@numba.njit(fastmath=True, cache=True, parallel=True, boundscheck=False)
def bragg_density_profile(
    m: int,
    n: int,
    kp: float,
    alpha: float = 0.1,
    SLM_pitch: float = 8.0e-6,
    width: int = 250,
):
    """Generates a density modulation in cos(kp*xx)

    Args:
        m (int): Number of rows
        n (int): Number of columns
        kp (float): Wavevector in m^-1
        alpha (float, optional): Modulation depth. Defaults to 0.1.
        SLM_pitch (float, optional): SLM pixel pitch in m. Defaults to 8.0e-6
        width (int, optional): Width of the strip pattern on the SLM in pixels
    """
    inten = np.ones((m, n))
    for i in numba.prange(m):
        for j in numba.prange(n):
            inten[i, j] -= (
                alpha * (1 + np.cos(2 * np.pi * kp * j * SLM_pitch)) / 2
            )
    # keep the `width` rows from m // 2 - width // 2, clipped at row 0
    start = m // 2 - width // 2
    inten[0 : max(start, 0), :] = 0
    inten[start + width :, :] = 0
    return inten


def codify_two_values(
    m: int,
    n: int,
    f1: float,
    f2: float,
    size: int = 16,
    max_value: float = 2.0 * np.pi,
    x_shift: int = 0,
    y_shift: int = 0,
) -> np.ndarray:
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
        alpha (float): modulation effect

    Returns:
        np.ndarray: The phase mask to display on the SLM
    """

    unit_codification = np.array([[f1, f2], [f1, f2]])
    expanded_codification = np.kron(unit_codification, np.ones((size, size)))
    mask = np.zeros((m, n))
    mask[
        int(m / 2 - size - y_shift) : int(m / 2 + size - y_shift),
        int(n / 2 - size - x_shift) : int(n / 2 + size - x_shift),
    ] = expanded_codification

    phase_temp = np.exp(1j * mask * max_value)
    return np.angle(phase_temp)


def hyberbolic_tangent(
    m: int, n: int, width: float, contrast: float = 1, angle: float = 0
) -> np.ndarray:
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
    """
    angle = np.pi * angle / 180
    y, x = mgrid(m, n)
    x = x - n / 2.0
    y = y - m / 2.0
    jump = np.tanh(np.cos(angle) * x / width + np.sin(angle) * y / width)
    jump = (jump + 1) / 2
    jump = 1 - contrast + contrast * jump
    return jump


def hyberbolic_tangent_2d(
    m: int,
    n: int,
    contrast: float = 1,
    angle: float = 90,
    pos: tuple = (0, 0),
    xi: float = 1,
) -> np.ndarray:
    """Generate a 2d hyberbolic tangent profile.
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
    """
    angle = np.pi * angle / 180
    y, x = mgrid(m, n)
    x = x - n / 2.0 + pos[0]
    y = y - m / 2.0 + pos[1]
    jump = np.tanh(
        np.sqrt(
            (np.cos(angle) * x + np.sin(angle) * y) ** 2
            + (np.cos(angle) * x - np.sin(angle) * y) ** 2
        )
        / (np.sqrt(2) * xi)
    )
    # jump = (jump + 1) / 2
    jump = np.ones((m, n)) - contrast + contrast * jump
    return jump


def lens(
    m: int, n: int, f: float, d: float = 8e-6, wvl: float = 780e-9
) -> np.ndarray:
    """Lens phase profile.

    Args:
        m (int): Rows
        n (int): Cols
        f (float): Focal length in m
        d (float): Pixel pitch of the slm in m
        wvl (float): Wavelength in m

    Returns:
        np.ndarray: The lens phase profile
    """
    x = (np.arange(n) - n / 2) * d
    y = (np.arange(m) - m / 2) * d
    X, Y = np.meshgrid(x, y)
    return np.angle(np.exp(1j * 2 * np.pi * (X**2 + Y**2) / (2 * f * wvl)))


def smooth_ring(m, n, ell, p, r0, dr) -> tuple[Any, Any]:
    y, x = mgrid(m, n)
    x = x - n / 2
    y = y - m / 2
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    t_field = np.exp(1j * (ell * theta + p * r))
    t_field = t_field * np.exp(-((r - r0) ** 2) / (dr / 2) ** 2)
    Amp = np.abs(t_field)
    Phase = np.angle(t_field)
    return Amp, Phase
