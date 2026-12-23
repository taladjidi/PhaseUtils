"""The kernels of PhaseUtils/velocity.py on every backend.

* ``gradient(A, dx, weighted)``: the phase gradient of a phase (real) or a
  field (complex), ``(2, rows, cols)`` float32, x then y, each link's step
  wrapped as ``np.unwrap`` does and differenced as ``np.gradient``; a field's
  times ``|A|`` if weighted.
* ``longitudinal(spectrum, cols)``: the part along k of the rfft2 spectra of
  a real vector field, ``(2, rows, cols // 2 + 1)`` complex64; 0 at k = 0.
* ``radial_sum(image, center, bins, counted)``: sums (and pixel counts) over
  rings of rounded distance to center, its offsets scaled by (sx, sy).
* ``bessel_sum(corr, d, k)``: ``sum corr J0(k d |lag|)`` over the lags of a
  correlation, a host float64 array.

numpy runs libphaseutils_cpu (native/cpu/velocity.cpp, include/phaseutils_cpu.h
has the arithmetic); cupy and MLX run shared_source/velocity.h, and the radial
sums as their array library's scatter-add. The gradient and the projection
compute in float32 everywhere; the sums in binary64 on the CPU and CUDA, in
float32 on Metal.

Nothing here imports a device library.
"""

import ctypes
import functools
import math
from types import ModuleType

import numpy as np

from . import Backend, backend_of, kernels_of
from .device import Output, source

FIELD = np.dtype(np.complex64)
REAL32 = np.dtype(np.float32)
# Folded lags a device thread of bessel_sum adds up: about 2000 threads a
# wavenumber for the 1080 x 1920 field's correlation (not tuned).
LAGS_PER_THREAD = 1024
# Points a device launch or plane takes at most: shared_source/velocity.h's
# flat indices are int32.
LIMIT = 2**31 - 1


def plane_shape(A) -> tuple[int, int]:
    """Return A's rows and columns, or raise if it is not one plane of 2 x 2 at least.

    Raises:
        ValueError: If A is not 2D, an axis is under 2 points, or A has
            more than LIMIT points.
    """
    if len(A.shape) != 2 or min(A.shape) < 2:
        raise ValueError(
            f"the velocity takes one plane of 2 x 2 at least, not {A.shape}"
        )
    elif A.shape[0] * A.shape[1] > LIMIT:
        raise ValueError(f"the velocity takes {LIMIT} points at most, not {A.shape}")
    else:
        return int(A.shape[0]), int(A.shape[1])


def device_points(count: int, what: str) -> int:
    """Return count, or raise if a device kernel cannot index that many points.

    Raises:
        ValueError: If count is over LIMIT.
    """
    if count > LIMIT:
        raise ValueError(
            f"the velocity's device kernels take {LIMIT} points at most, not "
            f"{count} ({what})"
        )
    else:
        return count


@functools.cache
def native(name: str, *argtypes):
    """Return libphaseutils_cpu's ``phaseutils_cpu_<name>``, typed once."""
    return kernels_of(Backend.CPU).bind(f"phaseutils_cpu_{name}", *argtypes)


def is_complex(A) -> bool:
    """Return whether A's dtype is complex (numpy, cupy or MLX)."""
    return "complex" in str(A.dtype)


def gradient(A, dx: float, weighted: bool):
    """Return the phase gradient of A, a phase or a field, ``(2, rows, cols)`` float32.

    Args:
        A (Any): A real phase or a complex field, ``(rows, cols)``, of any
            backend; cast to float32 (complex64) first.
        dx (float): The spacing, > 0.
        weighted (bool): For a field, multiply the gradient by ``|A|``.

    Returns:
        Any: An array of A's backend.

    Raises:
        ValueError: If A is not a plane of 2 x 2 at least or dx is not > 0.
    """
    rows, cols = plane_shape(A)
    if not (math.isfinite(dx) and dx > 0):
        raise ValueError(f"the spacing is finite and > 0, not {dx}")
    backend = backend_of(A)
    field = is_complex(A)
    match backend:
        case Backend.CPU:
            return host_gradient(A, rows, cols, dx, field, weighted)
        case Backend.CUDA | Backend.METAL:
            return device_gradient(
                kernels_of(backend), A, (rows, cols), dx, field, weighted
            )


def host_gradient(
    A: np.ndarray, rows: int, cols: int, dx: float, field: bool, weighted: bool
):
    """Return the gradient of gradient() on libphaseutils_cpu."""
    out = np.empty((2, rows, cols), dtype=REAL32)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    if field:
        A = np.ascontiguousarray(A, dtype=FIELD)
        kernel = native(
            "field_gradient_c64",
            pointer,
            size,
            size,
            ctypes.c_double,
            ctypes.c_int,
            pointer,
        )
        status = kernel(A.ctypes.data, rows, cols, dx, int(weighted), out.ctypes.data)
    else:
        A = np.ascontiguousarray(A, dtype=REAL32)
        kernel = native(
            "phase_gradient_f32", pointer, size, size, ctypes.c_double, pointer
        )
        status = kernel(A.ctypes.data, rows, cols, dx, out.ctypes.data)
    kernels_of(Backend.CPU).check(status, "gradient")
    return out


def int32s(dev: ModuleType, *values: int):
    """Return values as a device int32 array."""
    return dev.from_host(np.array(values, dtype=np.int32))


def device_gradient(
    dev: ModuleType, A, shape: tuple[int, int], dx: float, field: bool, weighted: bool
):
    """Return the gradient of gradient() on a device, one thread a point."""
    rows, cols = shape
    inputs = {
        ("field" if field else "phase"): dev.cast(A, FIELD if field else REAL32),
        "size": int32s(dev, rows, cols, int(weighted)),
        "scale": dev.from_host(np.array([1 / dx], dtype=REAL32)),
    }
    (out,) = dev.launch(
        "field_gradient_one" if field else "phase_gradient_one",
        source("velocity", dev.DIALECT),
        rows * cols,
        inputs,
        {"out": Output((2, rows, cols), REAL32)},
    )
    return out


def longitudinal(spectrum, cols: int):
    """Return the part along k of a real vector field's rfft2 spectra.

    Args:
        spectrum (Any): ``(2, rows, cols // 2 + 1)`` complex64, of any
            backend; numpy's is overwritten.
        cols (int): The columns of the field.

    Returns:
        Any: ``k (k . V) / |k|^2`` mode by mode, 0 at k = 0, of the
            spectrum's backend.

    Raises:
        ValueError: If the spectrum's shape does not fit cols, or a device's
            spectrum has more than LIMIT points a plane.
    """
    rows = int(spectrum.shape[1])
    if tuple(spectrum.shape) != (2, rows, cols // 2 + 1) or rows < 1:
        raise ValueError(
            f"spectra of {cols} columns are (2, rows, {cols // 2 + 1}), not {spectrum.shape}"
        )
    backend = backend_of(spectrum)
    match backend:
        case Backend.CPU:
            spectrum = np.ascontiguousarray(spectrum, dtype=FIELD)
            size = ctypes.c_size_t
            kernel = native("longitudinal_c64", ctypes.c_void_p, size, size)
            status = kernel(spectrum.ctypes.data, rows, cols)
            kernels_of(Backend.CPU).check(status, "longitudinal")
            return spectrum
        case Backend.CUDA | Backend.METAL:
            dev = kernels_of(backend)
            (out,) = dev.launch(
                "longitudinal_one",
                source("velocity", dev.DIALECT),
                device_points(rows * (cols // 2 + 1), "a spectrum's plane"),
                {
                    "spectrum": dev.cast(spectrum, FIELD),
                    "size": int32s(dev, rows, cols),
                },
                {"out": Output(tuple(spectrum.shape), FIELD)},
            )
            return out


def bin_count(
    shape: tuple[int, int],
    center: tuple[float, float],
    scale: tuple[float, float] = (1.0, 1.0),
) -> int:
    """Return the rings of radial_sum: one past the farthest corner's."""
    rows, cols = shape
    dy = (np.array([0, rows - 1], dtype=np.float64) - center[1]) * scale[1]
    dx = (np.array([0, cols - 1], dtype=np.float64) - center[0]) * scale[0]
    return int(np.rint(np.sqrt((dy[:, None] ** 2 + dx[None, :] ** 2).max()))) + 1


def radial_sum(
    image,
    center: tuple[float, float],
    counted: bool,
    scale: tuple[float, float] = (1.0, 1.0),
):
    """Return image summed over rings of rounded distance to center, and their counts.

    Pixel (r, c) goes to ring ``rint(sqrt(((r - cy) sy)^2 + ((c - cx) sx)^2))``.

    Args:
        image (Any): A real ``(rows, cols)`` image of any backend.
        center (tuple): ``(cx, cy)``, in pixels (column, row).
        counted (bool): Whether to count each ring's pixels.
        scale (tuple, optional): ``(sx, sy)``, rings per pixel along the
          columns and the rows. Defaults to (1, 1).

    Returns:
        tuple: The sums (float64 on the CPU and CUDA, float32 on Metal) and
            the counts (int64, int32 on Metal) or None, of the image's backend.

    Raises:
        ValueError: If the image is not 2D or the center is not finite.
        TypeError: If the image is complex.
    """
    if len(image.shape) != 2 or min(image.shape) < 1:
        raise ValueError(f"radial sums take one plane, not {image.shape}")
    elif is_complex(image):
        raise TypeError(f"radial sums take a real image, not {image.dtype}")
    elif not all(math.isfinite(v) for v in center):
        raise ValueError(f"the center is finite, not {center}")
    shape = (int(image.shape[0]), int(image.shape[1]))
    bins = bin_count(shape, center, scale)
    backend = backend_of(image)
    match backend:
        case Backend.CPU:
            return host_radial_sum(image, shape, center, bins, counted, scale)
        case Backend.CUDA | Backend.METAL:
            return device_radial_sum(
                kernels_of(backend), image, shape, center, bins, counted, scale
            )


def host_radial_sum(
    image: np.ndarray,
    shape,
    center,
    bins: int,
    counted: bool,
    scale: tuple[float, float] = (1.0, 1.0),
):
    """Return the sums of radial_sum on libphaseutils_cpu."""
    wide = image.dtype != REAL32
    image = np.ascontiguousarray(image, dtype=np.float64 if wide else REAL32)
    sums = np.empty(bins, dtype=np.float64)
    counts = np.empty(bins, dtype=np.int64) if counted else None
    pointer, size, real = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double
    kernel = native(
        f"radial_sum_{'f64' if wide else 'f32'}",
        pointer,
        size,
        size,
        real,
        real,
        real,
        real,
        size,
        pointer,
        pointer,
    )
    status = kernel(
        image.ctypes.data,
        *shape,
        float(center[0]),
        float(center[1]),
        float(scale[0]),
        float(scale[1]),
        bins,
        sums.ctypes.data,
        None if counts is None else counts.ctypes.data,
    )
    kernels_of(Backend.CPU).check(status, "radial_sum")
    return sums, counts


def device_radial_sum(
    dev: ModuleType,
    image,
    shape,
    center,
    bins: int,
    counted: bool,
    scale: tuple[float, float] = (1.0, 1.0),
):
    """Return the sums of radial_sum on a device: the rings in REAL, a scatter-add."""
    rows, cols = shape
    y2 = dev.cast(
        dev.from_host(((np.arange(rows) - center[1]) * scale[1]) ** 2), dev.REAL
    )
    x2 = dev.cast(
        dev.from_host(((np.arange(cols) - center[0]) * scale[0]) ** 2), dev.REAL
    )
    xp = dev.xp
    ring = xp.round(xp.sqrt(y2[:, None] + x2[None, :])).astype(dev.xp.int32)
    ring = xp.minimum(ring, bins - 1).reshape(-1)
    zeros = dev.cast(dev.from_host(np.zeros(bins, dtype=np.float32)), dev.REAL)
    sums = dev.add_at(zeros, ring, dev.cast(image, dev.REAL).reshape(-1))
    if counted:
        counts = dev.add_at(dev.from_host(np.zeros(bins, dtype=np.int32)), ring, 1)
        return sums, counts
    else:
        return sums, None


def bessel_sum(corr, d: float, k: np.ndarray) -> np.ndarray:
    """Return ``sum corr J0(k d |lag|)`` over the lags of corr, for each k.

    Args:
        corr (Any): A real correlation ``(rows, cols)``, zero lag at
            ``(rows // 2, cols // 2)``, of any backend.
        d (float): The lag spacing, > 0.
        k (np.ndarray): The wavenumbers, a host array.

    Returns:
        np.ndarray: One float64 sum a wavenumber, on the host.

    Raises:
        ValueError: If corr is not 2D or d is not > 0, or, on a device, corr
            or its sums (wavenumbers times chunks of lags) have more than
            LIMIT points.
    """
    if len(corr.shape) != 2 or min(corr.shape) < 1:
        raise ValueError(f"Bessel sums take one plane, not {corr.shape}")
    elif not (math.isfinite(d) and d > 0):
        raise ValueError(f"the spacing is finite and > 0, not {d}")
    k = np.ascontiguousarray(k, dtype=np.float64).reshape(-1)
    shape = (int(corr.shape[0]), int(corr.shape[1]))
    backend = backend_of(corr)
    match backend:
        case Backend.CPU:
            return host_bessel_sum(corr, shape, d, k)
        case Backend.CUDA | Backend.METAL:
            return device_bessel_sum(kernels_of(backend), corr, shape, d, k)


def host_bessel_sum(corr: np.ndarray, shape, d: float, k: np.ndarray) -> np.ndarray:
    """Return the sums of bessel_sum on libphaseutils_cpu."""
    corr = np.ascontiguousarray(corr, dtype=np.float64)
    out = np.empty(k.size, dtype=np.float64)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    kernel = native(
        "bessel_sum", pointer, size, size, ctypes.c_double, pointer, size, pointer
    )
    status = kernel(corr.ctypes.data, *shape, d, k.ctypes.data, k.size, out.ctypes.data)
    kernels_of(Backend.CPU).check(status, "bessel_sum")
    return out


def device_bessel_sum(
    dev: ModuleType, corr, shape, d: float, k: np.ndarray
) -> np.ndarray:
    """Return the sums of bessel_sum on a device: corr folded, then chunks of lags a thread."""
    rows, cols = shape
    if k.size == 0:
        return np.zeros(0, dtype=np.float64)
    device_points(rows * cols, "the correlation")
    folded_shape = (
        max(rows // 2 + 1, rows - rows // 2),
        max(cols // 2 + 1, cols - cols // 2),
    )
    lags = folded_shape[0] * folded_shape[1]
    chunks = -(-lags // LAGS_PER_THREAD)
    # before fold_one: cupy allocates its output at launch
    device_points(k.size * chunks, "wavenumbers times chunks of lags")
    header = source("velocity", dev.DIALECT)
    (folded,) = dev.launch(
        "fold_one",
        header,
        folded_shape,
        {
            "corr": dev.cast(corr, dev.REAL),
            "size": int32s(dev, rows, cols, *folded_shape),
        },
        {"folded": Output(folded_shape, dev.REAL)},
    )
    (partial,) = dev.launch(
        "bessel_one",
        header,
        (k.size, chunks),
        {
            "folded": folded,
            "kd": dev.from_host((k * d).astype(dev.REAL)),
            "size": int32s(dev, *folded_shape, chunks, LAGS_PER_THREAD),
        },
        {"partial": Output((k.size, chunks), dev.REAL)},
    )
    return dev.to_host(partial).astype(np.float64).sum(axis=1)
