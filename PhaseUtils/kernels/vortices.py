"""The vortex list every backend's ``plaquette_vortices`` kernel fills.

``plaquette_vortices(A, threshold, half_rows, half_cols, capacity)`` takes a
stack of planes, A of shape ``(*planes, rows, cols)``, and finds each
plaquette whose field winds about 0: one item per plaquette, a winding kept
where ``|A|^2`` summed over a box of ``2 half_rows x 2 half_cols`` points about
the plaquette reaches its plane's ``threshold``. It returns ``(count, found,
corners)``: the true number kept, the first ``min(count, capacity)`` rows of
the ``(capacity, COLUMNS)`` int32 list, and each row's ``CORNERS`` field values
at the field's width, in the plaquette's path order, in no order.
PhaseUtils/vortices.py (detect_vortices) builds the thresholds and runs again
with room for every one when the count passes the capacity
(NLSE 2c34fb64 NLSE/kernels/vortices.py). Here it runs on libphaseutils_cpu.

Nothing here imports a device library; the CPU library is loaded on first use.
"""

import ctypes
import functools
import math

import numpy as np

from . import Backend, kernels_of

# Columns of the list: the plane's flat index in the stack, the plaquette's
# first corner r cols + c within the plane, and the winding (+1 or -1 but for
# a field that turns twice round a plaquette). PHASEUTILS_CPU_VORTEX_* in
# native/cpu/include/phaseutils_cpu.h.
PLANE = 0
PLAQUETTE = 1
CHARGE = 2
COLUMNS = 3
COLUMN_INDEX = {"PLANE": PLANE, "PLAQUETTE": PLAQUETTE, "CHARGE": CHARGE}
# Field values a row carries: the plaquette's corners (r, c), (r, c + 1),
# (r + 1, c + 1), (r + 1, c), from which the host places the vortex.
CORNERS = 4
# Rows of the list a first launch has room for: 768 KiB of int32 and 2 MiB of
# complex64 corners. A 2048 x 2048 plane of white noise winds at a third of its
# plaquettes (1.4 million, 0.3334 measured at 1024^2 in NLSE), so a turbulent
# field with a low floor may need the second launch; a beam's vortices fit.
CAPACITY = 65536
# Plaquettes of a stack one launch takes at most: the plaquette, the count
# and the slots are 32-bit.
LIMIT = 2**31 - 1


def stack_shape(A, threshold, half_rows: int, half_cols: int, capacity: int) -> tuple:
    """Return A's planes, rows and columns, or raise if the kernel cannot take them.

    Args:
        A (Any): The field, ``(*planes, rows, cols)``.
        threshold (np.ndarray): One threshold per plane.
        half_rows (int): Half the box's rows, 1 to ``rows // 2``.
        half_cols (int): Half the box's columns, 1 to ``cols // 2``.
        capacity (int): Rows of the list, 1 to ``LIMIT``.

    Returns:
        tuple: ``(planes, rows, cols)``.

    Raises:
        ValueError: If any of them is out of its range.
    """
    if len(A.shape) < 2 or min(A.shape[-2:]) < 2:
        raise ValueError(
            f"plaquette_vortices takes planes of 2 x 2 at least, not {A.shape}"
        )
    rows, cols = A.shape[-2:]
    planes = math.prod(A.shape[:-2])
    if planes < 1:
        raise ValueError(f"plaquette_vortices takes one plane at least, not {A.shape}")
    elif planes * rows * cols > LIMIT:
        raise ValueError(
            f"plaquette_vortices takes {LIMIT} plaquettes a launch, not "
            f"{planes} planes of {rows} x {cols}"
        )
    elif not (1 <= half_rows <= rows // 2 and 1 <= half_cols <= cols // 2):
        raise ValueError(
            f"a box of 2 x {half_rows} by 2 x {half_cols} does not fit {rows} x {cols}"
        )
    elif len(threshold) != planes:
        raise ValueError(f"{len(threshold)} thresholds for {planes} planes")
    elif not 1 <= capacity <= LIMIT:
        raise ValueError(f"a capacity of 1 to {LIMIT}, not {capacity}")
    else:
        return planes, rows, cols


@functools.cache
def native(dtype: np.dtype):
    """Return libphaseutils_cpu's plaquette_vortices for a complex64 or complex128 field.

    Raises:
        TypeError: For another dtype.
    """
    suffix = {np.dtype(np.complex64): "c64", np.dtype(np.complex128): "c128"}.get(
        np.dtype(dtype)
    )
    if suffix is None:
        raise TypeError(
            f"plaquette_vortices takes a complex64 or complex128 field, not {dtype}"
        )
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    # field, threshold, planes, rows, cols, half_rows, half_cols, found,
    # corners, capacity, count (phaseutils_cpu.h).
    return kernels_of(Backend.CPU).bind(
        f"phaseutils_cpu_plaquette_vortices_{suffix}",
        pointer,
        pointer,
        *(size,) * 5,
        pointer,
        pointer,
        size,
        pointer,
    )


def plaquette_vortices(
    A: np.ndarray, threshold: np.ndarray, half_rows: int, half_cols: int, capacity: int
) -> tuple[int, np.ndarray, np.ndarray]:
    """Return the windings of A's plaquettes its box mask keeps, on the CPU.

    One pass over the stack on libphaseutils_cpu's pool; each task takes its
    slots in the list once per few hundred windings.

    Args:
        A (np.ndarray): The field, ``(*planes, rows, cols)``, complex64 or complex128.
        threshold (np.ndarray): One box threshold per plane, float64.
        half_rows (int): Half the box's rows.
        half_cols (int): Half the box's columns.
        capacity (int): Rows of the list.

    Returns:
        tuple: The true count, and the list's first ``min(count, capacity)``
            rows, ``(n, COLUMNS)`` int32, with their corners, ``(n, 4)`` at
            A's width.

    Raises:
        TypeError: If A is not complex64 or complex128.
    """
    kernel = native(np.dtype(A.dtype))
    planes, rows, cols = stack_shape(A, threshold, half_rows, half_cols, capacity)
    A = np.ascontiguousarray(A)
    threshold = np.ascontiguousarray(threshold, dtype=np.float64)
    found = np.empty((capacity, COLUMNS), dtype=np.int32)
    corners = np.empty((capacity, CORNERS), dtype=A.dtype)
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
    kernels_of(Backend.CPU).check(status, "plaquette_vortices")
    kept = min(count.value, capacity)
    return count.value, found[:kept], corners[:kept]
