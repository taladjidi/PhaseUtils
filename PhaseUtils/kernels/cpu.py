"""Kernels of libphaseutils_cpu (native/cpu), typed for ctypes.

Each takes interleaved complex arrays at one width and runs on the library's
own thread pool; ctypes releases the GIL for the call.
"""

import ctypes
from collections.abc import Callable

import numpy as np

from .. import _native
from . import vortices

_LIB = _native.load_library("cpu")
_LIB.phaseutils_cpu_threads.argtypes = ()
_LIB.phaseutils_cpu_threads.restype = ctypes.c_int
_LIB.phaseutils_cpu_set_threads.argtypes = (ctypes.c_int,)
_LIB.phaseutils_cpu_set_threads.restype = ctypes.c_int

_POINTER, _SIZE = ctypes.c_void_p, ctypes.c_size_t
_NATIVE_WIDTHS = {np.dtype(np.complex64): "c64", np.dtype(np.complex128): "c128"}
# What each status of include/phaseutils_cpu.h means.
_NATIVE_STATUS = {
    -1: "the thread pool could not start",
    -2: "a null array or a bad size",
}


def _bind(name: str, *argtypes) -> Callable:
    """Return the library's function ``name``, typed for ctypes."""
    function = getattr(_LIB, name)
    function.argtypes = argtypes
    function.restype = ctypes.c_int
    return function


def _bind_widths(name: str, *argtypes) -> dict:
    """Return ``{field dtype: function}`` for the c64 and c128 forms of ``name``."""
    return {
        dtype: _bind(f"{name}_{suffix}", *argtypes)
        for dtype, suffix in _NATIVE_WIDTHS.items()
    }


# field, threshold, planes, rows, cols, half_rows, half_cols, found, corners,
# capacity, count (phaseutils_cpu.h).
_NATIVE_VORTICES = _bind_widths(
    "phaseutils_cpu_plaquette_vortices",
    _POINTER,
    _POINTER,
    *(_SIZE,) * 5,
    _POINTER,
    _POINTER,
    _SIZE,
    _POINTER,
)


def _check(status: int, name: str) -> None:
    """Raise if a native kernel did not run."""
    if status != 0:
        reason = _NATIVE_STATUS.get(status, "an unknown status")
        raise RuntimeError(f"{name}: libphaseutils_cpu returned {status}, {reason}")
    else:
        return


def threads() -> int:
    """Return the threads the kernels run on, the caller's included."""
    return int(_LIB.phaseutils_cpu_threads())


def set_threads(count: int) -> None:
    """Run the kernels on ``count`` threads, the caller's included.

    Raises:
        ValueError: If ``count`` is under 1.
    """
    if _LIB.phaseutils_cpu_set_threads(count) != 0:
        raise ValueError(f"libphaseutils_cpu runs on 1 thread at least, not {count}")
    else:
        return


def plaquette_vortices(
    A: np.ndarray, threshold: np.ndarray, half_rows: int, half_cols: int, capacity: int
) -> tuple[int, np.ndarray, np.ndarray]:
    """Return the windings of A's plaquettes its box mask keeps (kernels/vortices.py).

    One pass over the stack on the library's pool; each task takes its slots
    in the list once per few hundred windings.

    Args:
        A (np.ndarray): The field, ``(*planes, rows, cols)``, complex64 or complex128.
        threshold (np.ndarray): One box threshold per plane, float64.
        half_rows (int): Half the box's rows.
        half_cols (int): Half the box's columns.
        capacity (int): Rows of the list.

    Returns:
        tuple: The true count, and the list's first ``min(count, capacity)``
            rows, ``(n, vortices.COLUMNS)`` int32, with their corners, ``(n,
            4)`` at A's width.

    Raises:
        TypeError: If A is not complex64 or complex128.
    """
    name = "plaquette_vortices"
    kernel = _NATIVE_VORTICES.get(np.dtype(A.dtype))
    if kernel is None:
        raise TypeError(f"{name} takes a complex64 or complex128 field, not {A.dtype}")
    planes, rows, cols = vortices.stack_shape(
        A, threshold, half_rows, half_cols, capacity
    )
    A = np.ascontiguousarray(A)
    threshold = np.ascontiguousarray(threshold, dtype=np.float64)
    found = np.empty((capacity, vortices.COLUMNS), dtype=np.int32)
    corners = np.empty((capacity, vortices.CORNERS), dtype=A.dtype)
    count = ctypes.c_size_t()
    status = kernel(
        A.ctypes.data,
        threshold.ctypes.data,
        planes,
        rows,
        cols,
        half_rows,
        half_cols,
        found.ctypes.data,
        corners.ctypes.data,
        capacity,
        ctypes.byref(count),
    )
    _check(status, name)
    kept = min(count.value, capacity)
    return count.value, found[:kept], corners[:kept]
