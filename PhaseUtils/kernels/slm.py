"""SLM.py's kernels: libphaseutils_cpu's dithering, the device patterns.

``error_diffusion(image, diff_map)`` dithers a numpy float32 or float64 image
on libphaseutils_cpu (native/cpu/slm.cpp), the rows on its pool, bit for bit
the sequential scan. The device functions launch shared_source/slm.h, in
float32: ``inv_sinc``, ``phase_amplitude`` and ``phase_only`` take arrays of
one device backend and give back that backend's arrays. PhaseUtils/SLM.py
holds the tables and caches they read.

Nothing here imports a device library; the CPU library is loaded on first use.
"""

import ctypes
import functools
from types import ModuleType

import numpy as np

from . import Backend, kernels_of
from .device import Output, source

# The shared source of SLM.py's device functions.
HEADER = "slm"
# The C entry point of each dtype error_diffusion takes, with its C type.
DITHER_ENTRIES = {
    np.dtype(np.float32): ("phaseutils_cpu_error_diffusion_f32", ctypes.c_float),
    np.dtype(np.float64): ("phaseutils_cpu_error_diffusion_f64", ctypes.c_double),
}
# Columns of a diffusion map row: dx, dy, numerator, denominator.
MAP_COLUMNS = 4


@functools.cache
def native(dtype: np.dtype):
    """Return libphaseutils_cpu's error diffusion of a float dtype, typed."""
    name, real = DITHER_ENTRIES[np.dtype(dtype)]
    pointer = ctypes.POINTER(real)
    return kernels_of(Backend.CPU).bind(
        name,
        pointer,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        pointer,
    )


def error_diffusion(image: np.ndarray, diff_map: np.ndarray) -> np.ndarray:
    """Return a numpy image dithered by a diffusion map, in a new array.

    Args:
        image (np.ndarray): 2-D float32 or float64.
        diff_map (np.ndarray): (entries, 4) integer rows dx, dy, numerator,
            denominator (SLM.DIFFUSION_MAPS).

    Returns:
        np.ndarray: The levels, image's shape and dtype.

    Raises:
        ValueError: If the library refuses the map (an entry diffusing
            backwards or dividing by zero).
    """
    image = np.ascontiguousarray(image)
    table = np.ascontiguousarray(diff_map, dtype=np.int32).reshape(-1, MAP_COLUMNS)
    out = np.empty_like(image)
    real = DITHER_ENTRIES[image.dtype][1]
    status = native(image.dtype)(
        image.ctypes.data_as(ctypes.POINTER(real)),
        image.shape[0],
        image.shape[1],
        table.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        table.shape[0],
        out.ctypes.data_as(ctypes.POINTER(real)),
    )
    if status == -2:
        raise ValueError(
            "diffusion maps diffuse forwards (dy > 0, or dy = 0 and dx > 0) with "
            f"non-zero denominators, not {table.tolist()}"
        )
    kernels_of(Backend.CPU).check(status, "error_diffusion_dithering")
    return out


def sizes(dev: ModuleType, *values: int):
    """Return the int32 device array of a launch's sizes."""
    return dev.from_host(np.array(values, dtype=np.int32))


def reals(dev: ModuleType, *values: float):
    """Return the float32 device array of a launch's parameters."""
    return dev.from_host(np.array(values, dtype=np.float32))


def inv_sinc(dev: ModuleType, y, table):
    """Return inv_sinc of a device array as float32, y's shape (slm.h)."""
    y32 = dev.cast(y, np.float32).reshape(-1)
    (x,) = dev.launch(
        "inv_sinc",
        source(HEADER, dev.DIALECT),
        y32.size,
        {"y": y32, "table": table, "size": sizes(dev, table.size)},
        {"x": Output((y32.size,), np.float32)},
    )
    return x.reshape(y.shape)


def phase_amplitude(
    dev: ModuleType, amp, phase, grat, table, peak, eps: float, cal: float
):
    """Return the uint8 Bolduc hologram of device arrays (slm.h).

    Args:
        dev (ModuleType): The device backend's kernels module.
        amp, phase, grat: Arrays of one shape (grat in units of its period).
        table: INV_SINC_X as a float32 device array.
        peak: amp's largest value (NaN ignored), a device scalar.
        eps (float): Added to peak (SLM.AMP_NORM_EPS).
        cal (float): Pixel value of 2 pi.
    """
    count = int(np.prod(amp.shape))
    params = dev.xp.concatenate(
        [dev.cast(peak, np.float32).reshape(1), reals(dev, eps, cal)]
    )
    (out,) = dev.launch(
        "phase_amplitude",
        source(HEADER, dev.DIALECT),
        count,
        {
            "amp": dev.cast(amp, np.float32).reshape(-1),
            "phase": dev.cast(phase, np.float32).reshape(-1),
            "grat": dev.cast(grat, np.float32).reshape(-1),
            "table": table,
            "params": params,
            "size": sizes(dev, table.size),
        },
        {"out": Output((count,), np.uint8)},
    )
    return out.reshape(amp.shape)


def phase_only(dev: ModuleType, phase, grat, cal: float):
    """Return the uint8 phase-only pattern of device arrays (slm.h)."""
    count = int(np.prod(phase.shape))
    (out,) = dev.launch(
        "phase_only",
        source(HEADER, dev.DIALECT),
        count,
        {
            "phase": dev.cast(phase, np.float32).reshape(-1),
            "grat": dev.cast(grat, np.float32).reshape(-1),
            "params": reals(dev, cal),
        },
        {"out": Output((count,), np.uint8)},
    )
    return out.reshape(phase.shape)
