"""contrast's per-frame steps on every backend: frame, spectrum, band, field, phase.

An off-axis interferogram ``I = |E_ref exp(-i k_c.r) + E|^2`` holds the field
``conj(E_ref) E`` in a band of its rfft2 spectrum about the carrier bin
``k_c``. The steps, each taking and giving arrays of the input's backend:

* ``real_frame(frame, inverse)``: the frame as float32, times the reference
  arm's ``1 / A_ref`` if given (libphaseutils_cpu reads a uint16 frame in
  place, strides and all);
* ``rfft2``, ``ifft2``, ``irfft2``: the backend's FFT (scipy.fft on every core
  on the CPU), in complex64;
* ``demodulate(F, band)``: the band about the carrier, moved to frequency 0
  and laid out for an inverse DFT on the output grid (``Band``);
* ``moments(D)``: per plane, ``sum |D|``, ``sum |D| du``, ``sum |D| dv``;
* ``offset(D, rest)``: the band's offset from the carrier in bins, the
  centroid of ``|D|`` or, given a frame at rest's ``rest_power``, the
  rigid shift of ``|D|^2`` from it (``rigid_shift``);
* ``band_field(D, centre)``: the inverse DFT, centred if asked;
* ``centred(field)``: each plane times ``exp(-i arg)`` of its centre value;
* ``angle(field)``: the phase, float32.

``field(F, band, centre)`` composes demodulate and band_field;
PhaseUtils/contrast.py calls it, PhaseUtils/live.py the steps. The CPU
runs native/cpu/contrast.cpp; CUDA and Metal run shared_source/contrast.h
through ``launch``, and the backend's ``xp`` for the reductions and the
rotation. Nothing here imports a device library.
"""

import ctypes
import functools
import math
from types import ModuleType
from typing import NamedTuple

import numpy as np

from . import Backend, backend_of, kernels_of
from .device import Output, source

# scipy.fft worker threads on the CPU: -1 uses every core (scipy.fft docs,
# `workers`).
FFT_WORKERS = -1
# The int32 words of a band on a device (shared_source/contrast.h); eight, so
# that MLX passes it in device memory (kernels/metal.py CONSTANT_BELOW).
BAND_WORDS = 8
# The moments of a band: sum |D|, sum |D| du, sum |D| dv
# (PHASEUTILS_CPU_MOMENTS in native/cpu/include/phaseutils_cpu.h).
MOMENTS = 3
# Elements a device launch takes at most: its flat index is an int.
MOST_ELEMENTS = 2**31 - 1
# The vertex of the parabola through (-1, a), (0, b), (1, d) is
# PARABOLA_HALF (a - d) / (a - 2 b + d).
PARABOLA_HALF = 0.5
# A lag past this fraction of an axis reads negative (circular correlation).
HALF_AXIS = 0.5
# Radians in a turn: wavevector's rad per bin.
TWO_PI = 2 * np.pi


class Band(NamedTuple):
    """A band of an rfft2 spectrum and the grid its field is sampled on.

    image: (Ny, Nx) of the interferogram; carrier: its (row, column) bin in
    the rfft2 spectrum; limit: the bins kept, du^2 + dv^2 < limit about the
    carrier; out: (rows, cols) of the field.
    """

    image: tuple[int, int]
    carrier: tuple[int, int]
    limit: int
    out: tuple[int, int]

    @property
    def spectrum(self) -> tuple[int, int]:
        """(rows, cols) of the image's rfft2 spectrum."""
        return (self.image[0], self.image[1] // 2 + 1)

    def words(self) -> np.ndarray:
        """The band as shared_source/contrast.h's int32 words."""
        rows, cols = self.spectrum
        return np.array(
            [rows, cols, self.image[1], *self.carrier, self.limit, *self.out],
            dtype=np.int32,
        )


def band(image: tuple, carrier: tuple, radius: float, decimated: bool) -> Band:
    """Return the band of radius ``radius`` bins (open disk) about the carrier.

    Args:
        image (tuple): (Ny, Nx) of the interferogram.
        carrier (tuple): (row, column) of the carrier in the rfft2 spectrum.
        radius (float): The disk's radius in bins.
        decimated (bool): The field on the even pixels, (Ny // 2, Nx // 2),
            or on every pixel, (Ny, Nx).

    Returns:
        Band: The band.

    Raises:
        ValueError: If a column of the disk, cut to the field's grid, is
            outside 0 to Nx // 2: the kernels take columns modulo
            Nx // 2 + 1, so it would wrap and could pick up DC. A radius up
            to min(column, Nx // 2 - column) + 1 always fits.
    """
    ny, nx = int(image[0]), int(image[1])
    row, col = int(carrier[0]), int(carrier[1])
    out = (ny // 2, nx // 2) if decimated else (ny, nx)
    limit = int(np.ceil(radius * radius))
    # the furthest column of the open disk, and of it on the field's grid
    reach = math.isqrt(max(limit - 1, 0))
    below, above = min(reach, out[1] // 2), min(reach, (out[1] - 1) // 2)
    if below > col or above > nx // 2 - col:
        raise ValueError(
            f"the filter disk of radius {radius} about {(row, col)} crosses the edge "
            f"of the rfft2 spectrum, columns 0 to {nx // 2}: its radius must be at "
            f"most {min(col, nx // 2 - col) + 1}"
        )
    return Band((ny, nx), (row, col), limit, out)


def checked_grid(where: Band) -> Band:
    """Return where, or raise if its field's grid is not on the image's pixels.

    An n-point inverse DFT of the band samples the field at pixel i N / n of
    an N-pixel axis: on the pixels only when n divides N. A decimated band
    (n = N // 2) of an odd axis would stretch the grid by N / (N - 1).

    Raises:
        ValueError: If an axis of where.out does not divide the image's.
    """
    if any(cells == 0 or size % cells for size, cells in zip(where.image, where.out)):
        raise ValueError(
            f"a field grid {where.out} is not on the pixels of an image "
            f"{where.image}: a decimated field needs even rows and columns"
        )
    return where


def backend(A) -> tuple[Backend, ModuleType]:
    """Return A's backend and its kernels module."""
    found = backend_of(A)
    return found, kernels_of(found)


@functools.cache
def native(name: str, *argtypes):
    """Return libphaseutils_cpu's ``phaseutils_cpu_<name>``, typed: bound on first use."""
    return kernels_of(Backend.CPU).bind(f"phaseutils_cpu_{name}", *argtypes)


POINTER = ctypes.c_void_p
SIZE = ctypes.c_size_t
INT64 = ctypes.c_int64


@functools.cache
def header(dialect: str) -> str:
    """Return shared_source/contrast.h in a dialect."""
    return source("contrast", dialect)


@functools.cache
def device_words(found: Backend, words: tuple[int, ...]):
    """Return int32 words on a device, uploaded once per backend and value."""
    return kernels_of(found).from_host(np.array(words, dtype=np.int32))


def checked_size(count: int) -> int:
    """Return count, or raise if a device launch cannot index it."""
    if count > MOST_ELEMENTS:
        raise ValueError(
            f"a device launch takes {MOST_ELEMENTS} elements at most, not {count}"
        )
    else:
        return count


def real_frame(frame, inverse=None):
    """Return the frame as float32, times inverse if given, on the frame's backend.

    Args:
        frame (Any): ``(..., Ny, Nx)`` real or uint16 array; on the CPU a
            uint16 frame is read in place, whatever its strides.
        inverse (Any): ``(Ny, Nx)`` float32 ``1 / A_ref`` of the frame's
            backend, or None.

    Returns:
        Any: ``(..., Ny, Nx)`` float32, C-contiguous.
    """
    found, dev = backend(frame)
    if frame.dtype != dev.xp.uint16:
        real = dev.cast(frame, np.float32)
        return real if inverse is None else real * inverse
    match found:
        case Backend.CPU:
            return real_frame_cpu(frame, inverse)
        case _:
            return real_frame_device(dev, frame, inverse)


def real_frame_cpu(frame: np.ndarray, inverse: np.ndarray | None) -> np.ndarray:
    """real_frame on libphaseutils_cpu: a uint16 stack read in place."""
    rows, cols = frame.shape[-2:]
    stack = frame.reshape(-1, rows, cols)
    if stack.strides[-1] != stack.itemsize or min(stack.strides) < 0:
        stack = np.ascontiguousarray(stack)
    if inverse is not None:
        if inverse.shape != (rows, cols):
            raise ValueError(
                f"inverse of shape {inverse.shape} for frames {rows}x{cols}"
            )
        inverse = np.ascontiguousarray(inverse, dtype=np.float32)
    out = np.empty(frame.shape, dtype=np.float32)
    status = native("real_frame_u16", POINTER, *(SIZE,) * 5, POINTER, POINTER)(
        stack.ctypes.data,
        stack.shape[0],
        rows,
        cols,
        stack.strides[0] // stack.itemsize,
        stack.strides[1] // stack.itemsize,
        None if inverse is None else inverse.ctypes.data,
        out.ctypes.data,
    )
    kernels_of(Backend.CPU).check(status, "real_frame")
    return out


def real_frame_device(dev: ModuleType, frame, inverse):
    """real_frame on a device: shared_source/contrast.h."""
    count = checked_size(int(np.prod(frame.shape)))
    out = {"out": Output(tuple(frame.shape), np.float32)}
    if inverse is None:
        (real,) = dev.launch(
            "real_frame_one", header(dev.DIALECT), count, {"frame": frame}, out
        )
    else:
        size = device_words(
            backend_of(frame), (int(np.prod(inverse.shape)),) * BAND_WORDS
        )
        (real,) = dev.launch(
            "referenced_frame_one",
            header(dev.DIALECT),
            count,
            {"frame": frame, "inverse": inverse, "size": size},
            out,
        )
    return real


def rfft2(real):
    """Return the rfft2 of a float32 array over its last two axes, complex64."""
    found, dev = backend(real)
    match found:
        case Backend.CPU:
            return dev.fft.rfft2(real, workers=FFT_WORKERS)
        case _:
            return dev.fft.rfft2(real)


def irfft2(spectrum, shape: tuple[int, int]):
    """Return the irfft2 of a complex64 spectrum to (..., *shape), float32."""
    found, dev = backend(spectrum)
    match found:
        case Backend.CPU:
            return dev.fft.irfft2(spectrum, s=shape, workers=FFT_WORKERS)
        case _:
            return dev.fft.irfft2(spectrum, s=shape)


def ifft2(spectrum, overwrite: bool = False):
    """Return the ifft2 of a complex64 array; on the CPU in place if overwrite."""
    found, dev = backend(spectrum)
    match found:
        case Backend.CPU:
            return dev.fft.ifft2(spectrum, workers=FFT_WORKERS, overwrite_x=overwrite)
        case _:
            return dev.fft.ifft2(spectrum)


def demodulate(spectrum, where: Band):
    """Return the band of a stack's rfft2 spectrum, laid out for an inverse DFT.

    Args:
        spectrum (Any): ``(..., *where.spectrum)`` complex64 rfft2 spectrum.
        where (Band): The band and the output grid.

    Returns:
        Any: ``(..., *where.out)`` complex64: the inverse DFT over the last
            two axes is the field ``conj(E_ref) E`` on the output grid.
    """
    found, dev = backend(spectrum)
    lead = tuple(spectrum.shape[:-2])
    match found:
        case Backend.CPU:
            return demodulate_cpu(spectrum, where)
        case _:
            out_shape = (*lead, *where.out)
            (out,) = dev.launch(
                "demodulate_one",
                header(dev.DIALECT),
                checked_size(int(np.prod(out_shape))),
                {
                    "spectrum": spectrum,
                    "band": device_words(found, tuple(where.words().tolist())),
                },
                {"out": Output(out_shape, np.complex64)},
            )
            return out


def demodulate_cpu(spectrum: np.ndarray, where: Band) -> np.ndarray:
    """demodulate on libphaseutils_cpu."""
    spectrum = np.ascontiguousarray(spectrum, dtype=np.complex64)
    rows, cols = spectrum.shape[-2:]
    planes = spectrum.size // (rows * cols) if spectrum.size else 0
    out = np.empty((*spectrum.shape[:-2], *where.out), dtype=np.complex64)
    status = native(
        "demodulate_c64", POINTER, *(SIZE,) * 4, *(INT64,) * 3, SIZE, SIZE, POINTER
    )(
        spectrum.ctypes.data,
        planes,
        rows,
        cols,
        where.image[1],
        *where.carrier,
        where.limit,
        *where.out,
        out.ctypes.data,
    )
    kernels_of(Backend.CPU).check(status, "demodulate")
    return out


@functools.cache
def frequencies(found: Backend, n: int):
    """Return numpy's fftfreq(n) n as float32 on a backend, uploaded once."""
    return kernels_of(found).from_host((np.fft.fftfreq(n) * n).astype(np.float32))


def moments(band_spectrum):
    """Return each plane's sum |D|, sum |D| du, sum |D| dv, ``(..., 3)``.

    Args:
        band_spectrum (Any): ``(..., rows, cols)`` complex64 in an inverse
            DFT's order (demodulate's output); du and dv are the signed
            frequencies of its rows and columns.

    Returns:
        Any: float64 on the CPU (summed in binary64), float32 on a device.
    """
    found, dev = backend(band_spectrum)
    rows, cols = band_spectrum.shape[-2:]
    match found:
        case Backend.CPU:
            return moments_cpu(band_spectrum)
        case _:
            xp = dev.xp
            magnitude = xp.abs(band_spectrum)
            by_row = xp.sum(magnitude, axis=-1)
            by_col = xp.sum(magnitude, axis=-2)
            return xp.stack(
                [
                    xp.sum(by_row, axis=-1),
                    xp.sum(by_row * frequencies(found, rows), axis=-1),
                    xp.sum(by_col * frequencies(found, cols), axis=-1),
                ],
                axis=-1,
            )


def moments_cpu(band_spectrum: np.ndarray) -> np.ndarray:
    """moments on libphaseutils_cpu."""
    band_spectrum = np.ascontiguousarray(band_spectrum, dtype=np.complex64)
    rows, cols = band_spectrum.shape[-2:]
    planes = band_spectrum.size // (rows * cols) if band_spectrum.size else 0
    out = np.empty((*band_spectrum.shape[:-2], MOMENTS), dtype=np.float64)
    status = native("band_moments_c64", POINTER, *(SIZE,) * 3, POINTER)(
        band_spectrum.ctypes.data, planes, rows, cols, out.ctypes.data
    )
    kernels_of(Backend.CPU).check(status, "moments")
    return out


def rotate(field, rotation):
    """Return field times rotation, one unit complex a plane; in place but on MLX.

    Args:
        field (Any): ``(..., rows, cols)`` complex64.
        rotation (Any): ``(...)`` complex64 of the field's backend (numpy on
            the CPU).

    Returns:
        Any: The rotated field (field itself on the CPU and CUDA).
    """
    found, _ = backend(field)
    match found:
        case Backend.CPU:
            rows, cols = field.shape[-2:]
            planes = field.size // (rows * cols) if field.size else 0
            turn = np.ascontiguousarray(rotation, dtype=np.complex64)
            status = native("rotate_c64", POINTER, SIZE, SIZE, POINTER)(
                field.ctypes.data, planes, rows * cols, turn.ctypes.data
            )
            kernels_of(Backend.CPU).check(status, "rotate")
            return field
        case Backend.CUDA:
            field *= rotation[..., None, None]
            return field
        case _:
            return field * rotation[..., None, None]


def unit_conjugate(value):
    """Return exp(-i arg(value)) elementwise, 1 where value is 0 (np.angle(0) = 0)."""
    _, dev = backend(value)
    xp = dev.xp
    magnitude = xp.abs(value)
    zero = magnitude == 0
    return xp.where(zero, 1, xp.conj(value) / xp.where(zero, 1, magnitude)).astype(
        value.dtype
    )


def centred(field):
    """Return each plane of field rotated so that its centre value is real, >= 0.

    The centre is (rows // 2, cols // 2). In place on the CPU and CUDA.
    """
    rows, cols = field.shape[-2:]
    return rotate(field, unit_conjugate(field[..., rows // 2, cols // 2]))


def angle(field):
    """Return the argument of a complex64 field, float32, on its backend."""
    found, dev = backend(field)
    match found:
        case Backend.CPU:
            field = np.ascontiguousarray(field, dtype=np.complex64)
            out = np.empty(field.shape, dtype=np.float32)
            status = native("angle_c64", POINTER, SIZE, POINTER)(
                field.ctypes.data, field.size, out.ctypes.data
            )
            kernels_of(Backend.CPU).check(status, "angle")
            return out
        case _:
            (out,) = dev.launch(
                "angle_one",
                header(dev.DIALECT),
                checked_size(int(np.prod(field.shape))),
                {"field": field},
                {"out": Output(tuple(field.shape), np.float32)},
            )
            return out


def field(spectrum, where: Band, centre: bool):
    """Return the field of an rfft2 spectrum's band: demodulate, then band_field.

    Args:
        spectrum (Any): ``(..., *where.spectrum)`` complex64 rfft2 spectrum.
        where (Band): The band and the field's grid.
        centre (bool): Whether each plane is rotated to a real centre value.

    Returns:
        Any: The ``(..., *where.out)`` complex64 field.

    Raises:
        ValueError: If where's grid is not on the image's pixels (checked_grid).
    """
    return band_field(demodulate(spectrum, checked_grid(where)), centre)


def band_field(band_spectrum, centre: bool):
    """Return the field of a band (demodulate's output), overwriting it on the CPU.

    Args:
        band_spectrum (Any): ``(..., rows, cols)`` complex64, demodulate's output.
        centre (bool): Whether each plane is rotated to a real centre value.

    Returns:
        Any: Its inverse DFT, ``(..., rows, cols)`` complex64.
    """
    out = ifft2(band_spectrum, overwrite=True)
    return centred(out) if centre else out


def offset(band_spectrum, rest=None):
    """Return the band's offset from the carrier, ``(..., 2)`` (column, row) bins.

    Args:
        band_spectrum (Any): ``(..., rows, cols)`` complex64, demodulate's output.
        rest (Any): rest_power of the band of a frame at rest, or None.

    Returns:
        Any: With rest, rigid_shift: the shift of the band power from rest's.
            Without, centroid: the centroid of ``|D|``. float64 on the CPU,
            float32 on a device. NaN where a band power is all zero (rigid_shift).
    """
    if rest is None:
        return centroid(moments(band_spectrum))
    return rigid_shift(band_spectrum, rest)


def centroid(sums):
    """Return ``(..., 2)`` (column, row) centroids in bins from moments' sums."""
    _, dev = backend(sums)
    return dev.xp.stack(
        [sums[..., 2] / sums[..., 0], sums[..., 1] / sums[..., 0]], axis=-1
    )


def band_power(band_spectrum):
    """Return ``|D|^2`` of a complex64 band, float32."""
    found, dev = backend(band_spectrum)
    match found:
        case Backend.CPU:
            # one pass over (re, im) pairs: faster than real * real + imag * imag
            pairs = np.ascontiguousarray(band_spectrum, dtype=np.complex64)
            squares = np.square(pairs.view(np.float32))
            return squares[..., 0::2] + squares[..., 1::2]
        case _:
            real, imag = dev.xp.real(band_spectrum), dev.xp.imag(band_spectrum)
            return real * real + imag * imag


def power_spectrum(band_spectrum):
    """Return the rfft2 of band_power, complex64: what rigid_shift correlates."""
    return rfft2(band_power(band_spectrum))


def rest_power(band_spectrum):
    """Return rigid_shift's rest: a frame at rest's conj(power_spectrum) over its sum.

    Divided by ``sum |D_0|^2`` (its bin 0) so that the correlation of a
    frame's band power with it stays within float32's range; 1 where that
    sum is 0.

    Args:
        band_spectrum (Any): ``(rows, cols)`` complex64, demodulate's output
            for the frame at rest.

    Returns:
        Any: ``(rows, cols // 2 + 1)`` complex64.
    """
    _, dev = backend(band_spectrum)
    xp = dev.xp
    spectrum = power_spectrum(band_spectrum)
    total = xp.real(spectrum[..., :1, :1])
    return xp.conj(spectrum) / xp.where(total > 0, total, 1)


def rigid_shift(band_spectrum, rest):
    """Return the shift of each plane's band power from rest's, ``(..., 2)`` bins.

    The peak of the circular cross-correlation
    ``irfft2(power_spectrum(D) rest)``, refined on each axis by the parabola
    through the peak and its two neighbours (correlation_peak).

    Args:
        band_spectrum (Any): ``(..., rows, cols)`` complex64, demodulate's output.
        rest (Any): rest_power of the band of a frame at rest, of the same
            backend.

    Returns:
        Any: (column, row) shift in bins: float64 on the CPU, float32 on a device.
            NaN for a plane whose band power, or rest's, is all zero.
    """
    product = power_spectrum(band_spectrum) * rest
    return correlation_peak(irfft2(product, tuple(band_spectrum.shape[-2:])))


def correlation_peak(correlation):
    """Return each plane's maximum, ``(..., 2)`` (column, row), sub-bin and signed.

    The integer maximum plus, on each axis, the vertex of the parabola through
    it and its two neighbours (circularly); a lag past half the axis is
    negative.

    Args:
        correlation (Any): ``(..., rows, cols)`` real circular correlation.

    Returns:
        Any: float64 on the CPU, float32 on a device. NaN for a plane whose
            maximum is not positive (an all-zero band power).
    """
    found, dev = backend(correlation)
    xp = dev.xp
    rows, cols = correlation.shape[-2:]
    flat = correlation.reshape(*correlation.shape[:-2], rows * cols)
    top = xp.argmax(flat, axis=-1)
    row, col = top // cols, top % cols
    up, down = (row + rows - 1) % rows, (row + 1) % rows
    left, right = (col + cols - 1) % cols, (col + 1) % cols
    index = xp.stack(
        [
            top,
            up * cols + col,
            down * cols + col,
            row * cols + left,
            row * cols + right,
        ],
        axis=-1,
    )
    values = xp.take_along_axis(flat, index, axis=-1)
    if found is Backend.CPU:
        values = values.astype(np.float64)
    peak = values[..., 0]
    column = col.astype(peak.dtype) + vertex(values[..., 3], peak, values[..., 4])
    line = row.astype(peak.dtype) + vertex(values[..., 1], peak, values[..., 2])
    shift = xp.stack(
        [
            xp.where(column > cols * HALF_AXIS, column - cols, column),
            xp.where(line > rows * HALF_AXIS, line - rows, line),
        ],
        axis=-1,
    )
    return xp.where(peak[..., None] > 0, shift, xp.nan)


def vertex(before, peak, after):
    """Return the vertex of the parabola through (-1, before), (0, peak), (1, after).

    ``(before - after) / (2 (before - 2 peak + after))``; 0 where the three
    are on a line (no curvature).
    """
    _, dev = backend(peak)
    xp = dev.xp
    curvature = before - (peak + peak) + after
    flat = curvature == 0
    return xp.where(
        flat, 0, PARABOLA_HALF * (before - after) / xp.where(flat, 1, curvature)
    )


def wavevector(bins, image: tuple[int, int], pitch: float):
    """Return (kx, ky) in rad per unit of pitch from an offset in bins.

    kx = 2 pi d_col / (Nx pitch), ky = 2 pi d_row / (Ny pitch).

    Args:
        bins (Any): ``(..., 2)`` (column, row) offset in bins (offset).
        image (tuple): (Ny, Nx) of the interferogram.
        pitch (float): The camera's pixel pitch.

    Returns:
        Any: ``(..., 2)`` (kx, ky), of bins' backend and dtype.
    """
    _, dev = backend(bins)
    kx = TWO_PI * bins[..., 0] / (image[1] * pitch)
    ky = TWO_PI * bins[..., 1] / (image[0] * pitch)
    return dev.xp.stack([kx, ky], axis=-1)
