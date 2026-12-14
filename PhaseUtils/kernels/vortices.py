"""detect_vortices on every backend: the plaquette windings, then their places.

``plaquette_vortices(A, least, half_rows, half_cols, capacity, periodic)``
takes a stack of planes, A of shape ``(*planes, rows, cols)``, and finds each
plaquette whose field winds about 0: one item per plaquette, a winding kept
where ``|A|^2`` averaged over a box of ``2 half_rows x 2 half_cols`` points
about the plaquette reaches its plane's ``least``. Off a periodic plane the
box is clipped to the plane and the plaquettes of the last row and column,
whose corners wrap to the first, are skipped. It returns ``(count, found,
corners)``: the true number kept, the first ``min(count, capacity)`` rows of
the ``(capacity, COLUMNS)`` int32 list, and each row's ``CORNERS`` field
values, in the plaquette's path order, in no order; arrays of A's backend.

``detect(A, floor, half_rows, half_cols, periodic, capacity, spacing,
origin)`` builds the planes' ``least`` from their mean intensity, runs the
list (again, with room for every one, when the count passes the capacity),
sorts it by plane and plaquette and places each vortex at the zero of its
plaquette's bilinear interpolant: positions, charges and planes, arrays of A's
backend. numpy runs libphaseutils_cpu (native/cpu/vortices.cpp) and sorts
with numpy; cupy and MLX run shared_source/vortices.h's two kernels, in
complex64, with one host sync (the count). From NLSE 2c34fb64
NLSE/kernels/vortices.py.

Nothing here imports a device library; the CPU library is loaded on first use.
"""

import ctypes
import functools
import math
from types import ModuleType

import numpy as np

from . import Backend, backend_of, kernels_of
from .device import Output, source

# Columns of the list: the plane's flat index in the stack, the plaquette's
# first corner r cols + c within the plane, and the winding (+1 or -1 but for
# a field that turns twice round a plaquette). PHASEUTILS_CPU_VORTEX_* in
# native/cpu/include/phaseutils_cpu.h, VORTEX_* in shared_source/vortices.h.
PLANE = 0
PLAQUETTE = 1
CHARGE = 2
COLUMNS = 3
COLUMN_INDEX = {"PLANE": PLANE, "PLAQUETTE": PLAQUETTE, "CHARGE": CHARGE}
# Field values a row carries: the plaquette's corners (r, c), (r, c + 1),
# (r + 1, c + 1), (r + 1, c), from which the vortex is placed.
CORNERS = 4
# Rows of the list a first launch has room for: 768 KiB of int32 and 2 MiB of
# complex64 corners. A 2048 x 2048 plane of white noise winds at a third of its
# plaquettes (1.4 million, 0.3334 measured at 1024^2 in NLSE), so a turbulent
# field with a low floor may need the second launch; a beam's vortices fit.
CAPACITY = 65536
# Plaquettes of a stack one launch takes at most: the plaquette, the count
# and the slots are 32-bit.
LIMIT = 2**31 - 1
# Where a plaquette whose interpolant has no usable zero puts its vortex: its
# centre, in cells from its first corner (VORTEX_CENTRE of vortices.h).
CENTRE = 0.5
# The dtype the devices compute the field in (shared_source/vortices.h), and
# the dtypes a field may come in, by name (numpy's, cupy's and MLX's).
DEVICE_FIELD = np.dtype(np.complex64)
FIELDS = ("complex64", "complex128")


def stack_shape(A, least, half_rows: int, half_cols: int, capacity: int) -> tuple:
    """Return A's planes, rows and columns, or raise if the kernel cannot take them.

    Args:
        A (Any): The field, ``(*planes, rows, cols)``.
        least (Any): One least mean intensity per plane.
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
    elif len(least) != planes:
        raise ValueError(f"{len(least)} least intensities for {planes} planes")
    elif not 1 <= capacity <= LIMIT:
        raise ValueError(f"a capacity of 1 to {LIMIT}, not {capacity}")
    else:
        return planes, rows, cols


def check_field(dtype) -> None:
    """Raise unless dtype (numpy's, cupy's or MLX's) is complex64 or complex128.

    Raises:
        TypeError: For another dtype.
    """
    if str(dtype).rsplit(".", 1)[-1] not in FIELDS:
        raise TypeError(
            f"plaquette_vortices takes a complex64 or complex128 field, not {dtype}"
        )
    else:
        return


@functools.cache
def native(dtype: np.dtype):
    """Return libphaseutils_cpu's plaquette_vortices for a complex64 or complex128 field.

    Raises:
        TypeError: For another dtype.
    """
    check_field(dtype)
    suffix = "c64" if np.dtype(dtype) == np.complex64 else "c128"
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    # field, least, planes, rows, cols, half_rows, half_cols, periodic, found,
    # corners, capacity, count (phaseutils_cpu.h).
    return kernels_of(Backend.CPU).bind(
        f"phaseutils_cpu_plaquette_vortices_{suffix}",
        pointer,
        pointer,
        *(size,) * 5,
        ctypes.c_int,
        pointer,
        pointer,
        size,
        pointer,
    )


@functools.cache
def native_place(dtype: np.dtype):
    """Return libphaseutils_cpu's vortex_place for complex64 or complex128 corners."""
    suffix = "c64" if np.dtype(dtype) == np.complex64 else "c128"
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    # order, found, corners, n, rows, cols, grid, positions, charges, planes.
    return kernels_of(Backend.CPU).bind(
        f"phaseutils_cpu_vortex_place_{suffix}",
        *(pointer,) * 3,
        *(size,) * 3,
        *(pointer,) * 4,
    )


def host_place(
    found: np.ndarray,
    corners: np.ndarray,
    order: np.ndarray,
    rows: int,
    cols: int,
    spacing: tuple[float, float],
    origin: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the positions, charges and planes of the list's rows, in order."""
    n = len(order)
    order = np.ascontiguousarray(order, dtype=np.int32)
    grid = np.array([*origin, *spacing], dtype=np.float64)
    positions = np.empty((n, 2), dtype=np.float64)
    charges = np.empty(n, dtype=np.int32)
    planes = np.empty(n, dtype=np.int64)
    status = native_place(np.dtype(corners.dtype))(
        order.ctypes.data,
        found.ctypes.data,
        corners.ctypes.data,
        n,
        rows,
        cols,
        grid.ctypes.data,
        positions.ctypes.data,
        charges.ctypes.data,
        planes.ctypes.data,
    )
    kernels_of(Backend.CPU).check(status, "vortex_place")
    return positions, charges, planes


def host_list(
    A: np.ndarray,
    least: np.ndarray,
    half_rows: int,
    half_cols: int,
    capacity: int,
    periodic: bool,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Return plaquette_vortices of a numpy field, run on libphaseutils_cpu's pool.

    Each task takes its slots in the list once per few hundred windings.
    """
    kernel = native(np.dtype(A.dtype))
    planes, rows, cols = stack_shape(A, least, half_rows, half_cols, capacity)
    A = np.ascontiguousarray(A)
    least = np.ascontiguousarray(least, dtype=np.float64)
    found = np.empty((capacity, COLUMNS), dtype=np.int32)
    corners = np.empty((capacity, CORNERS), dtype=A.dtype)
    count = ctypes.c_size_t()
    status = kernel(
        A.ctypes.data,
        least.ctypes.data,
        planes,
        rows,
        cols,
        half_rows,
        half_cols,
        int(periodic),
        found.ctypes.data,
        corners.ctypes.data,
        capacity,
        ctypes.byref(count),
    )
    kernels_of(Backend.CPU).check(status, "plaquette_vortices")
    kept = min(count.value, capacity)
    return count.value, found[:kept], corners[:kept]


def device_field(dev: ModuleType, A):
    """Return A as the devices' complex64, or raise for a real field.

    Raises:
        TypeError: If A is not complex64 or complex128.
    """
    check_field(A.dtype)
    if str(A.dtype).rsplit(".", 1)[-1] == DEVICE_FIELD.name:
        return A
    else:
        return dev.cast(A, DEVICE_FIELD)


def device_list(
    dev: ModuleType,
    A,
    least,
    half_rows: int,
    half_cols: int,
    capacity: int,
    periodic: bool,
) -> tuple:
    """Return plaquette_vortices of a device field, its corners as float pairs.

    One launch of vortex_plaquette, one thread a plaquette; the count comes
    back to the host (one sync).

    Returns:
        tuple: The true count, and the list's first ``min(count, capacity)``
            rows, ``(n, COLUMNS)`` int32, and their corners, ``(n, 2
            CORNERS)`` float32 (re, im) pairs, device arrays.
    """
    planes, rows, cols = stack_shape(A, least, half_rows, half_cols, capacity)
    params = np.array(
        [rows, cols, half_rows, half_cols, capacity, int(periodic)], dtype=np.int32
    )
    # Not "count": cuda.launch's wrapper takes the thread count by that name.
    total, found, corners = dev.launch(
        "vortex_plaquette",
        source("vortices", dev.DIALECT),
        planes * rows * cols,
        {
            "A": device_field(dev, A),
            "least": dev.cast(least, dev.REAL),
            "params": dev.from_host(params),
        },
        {
            "total": Output((1,), np.int32, 0, atomic=True),
            "found": Output((capacity * COLUMNS,), np.int32, atomic=True),
            "corners": Output((capacity * 2 * CORNERS,), np.float32, atomic=True),
        },
    )
    n = int(dev.to_host(total)[0])
    kept = min(n, capacity)
    return (
        n,
        found[: kept * COLUMNS].reshape(kept, COLUMNS),
        corners[: kept * 2 * CORNERS].reshape(kept, 2 * CORNERS),
    )


def plaquette_vortices(
    A,
    least,
    half_rows: int,
    half_cols: int,
    capacity: int,
    periodic: bool,
) -> tuple:
    """Return the windings of A's plaquettes its box mask keeps, on A's backend.

    Args:
        A (Any): The field, ``(*planes, rows, cols)``, complex64 or complex128
            (complex64 on a device, which casts complex128).
        least (Any): One least mean intensity per plane, of A's backend.
        half_rows (int): Half the box's rows.
        half_cols (int): Half the box's columns.
        capacity (int): Rows of the list.
        periodic (bool): Whether the box wraps and the last row and column's
            plaquettes are kept.

    Returns:
        tuple: The true count, and the list's first ``min(count, capacity)``
            rows, ``(n, COLUMNS)`` int32, with their corners, ``(n, CORNERS)``
            at A's width (complex64 on a device).

    Raises:
        TypeError: If A is not complex64 or complex128.
    """
    backend = backend_of(A)
    if backend is Backend.CPU:
        return host_list(A, least, half_rows, half_cols, capacity, periodic)
    dev = kernels_of(backend)
    n, found, corners = device_list(
        dev, A, least, half_rows, half_cols, capacity, periodic
    )
    return n, found, corners.view(dev.xp.complex64)


def plane_power(stack: np.ndarray) -> np.ndarray:
    """Return each plane's sum of |A|^2, float64: its rows' dots summed in float64.

    A row's dot is at the field's width: inf where a square or a row's sum
    passes its range.
    """
    # BLAS's dot, at the field's width: 0.77 ms against np.mean(A.real**2 +
    # A.imag**2)'s 4.3 at 1080 x 1920 complex64 (Ryzen 3 4100, 2026-12-12).
    # One dot a row, the rows summed in float64: 1.66 ms against 2.11 for one
    # np.vdot of the plane, relative error 1e-10 against its float32 sum's
    # 2e-3, at 2160 x 3840 complex64, |A| uniform in [0, 255] (Apple M3 Max,
    # numpy 2.2.6, 2026-12-13).
    # shortcut: the row dot is at the field's width, so precision drops for
    # rows of more than ~1e5 cells; split rows into blocks if such widths appear.
    planes = np.ascontiguousarray(stack)
    pairs = planes.view(planes.real.dtype)
    return np.vecdot(pairs, pairs).sum(axis=-1, dtype=np.float64)


def host_least(stack: np.ndarray, floor: float) -> np.ndarray:
    """Return each plane's least mean intensity: floor x its mean |A|^2, float64.

    NaN for a plane holding a NaN, which masks all its windings (not summed
    again). A plane whose complex64 squares or row sums overflow, or whose
    mean |A|^2 is below the component dtype's tiny / eps (its squares
    underflow), is summed again in complex128.
    """
    power = plane_power(stack)
    finfo = np.finfo(stack.dtype)
    cells = stack.shape[-2] * stack.shape[-1]
    # Below a mean of tiny / eps (~1e-31 for float32) the subnormal quantum
    # per cell is no longer negligible against it; above, cells lost to
    # underflow cost at most smallest_subnormal / (tiny / eps) (~1.4e-14).
    redo = np.isinf(power) | (power < cells * finfo.tiny / finfo.eps)
    if redo.any():
        power[redo] = plane_power(stack[redo].astype(np.complex128))
    return floor * power / cells


def device_least(dev: ModuleType, stack, floor: float):
    """Return each plane's least mean intensity, floor x its mean |A|^2, in REAL.

    Summed on the device in float32; NaN for a plane holding a NaN.
    """
    xp = dev.xp
    power = (xp.real(stack) ** 2 + xp.imag(stack) ** 2).sum(axis=(-2, -1))
    return dev.cast(power, dev.REAL) * (floor / (stack.shape[-2] * stack.shape[-1]))


def host_detect(
    stack: np.ndarray,
    floor: float,
    half_rows: int,
    half_cols: int,
    periodic: bool,
    capacity: int,
    spacing: tuple[float, float],
    origin: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the positions, charges and planes of a numpy stack's vortices."""
    rows, cols = stack.shape[-2:]
    least = host_least(stack, floor)
    count, found, corners = host_list(
        stack, least, half_rows, half_cols, capacity, periodic
    )
    if count > capacity:
        _, found, corners = host_list(
            stack, least, half_rows, half_cols, count, periodic
        )
    order = np.argsort(found[:, PLANE] * (rows * cols) + found[:, PLAQUETTE])
    return host_place(found, corners, order, rows, cols, spacing, origin)


def device_place(
    dev: ModuleType,
    found,
    corners,
    order,
    rows: int,
    cols: int,
    spacing: tuple[float, float],
    origin: tuple[float, float],
) -> tuple:
    """Return the positions (REAL), charges and planes of the list's rows, in order.

    vortex_place, one thread a vortex; corners as (n, 2 CORNERS) float32 pairs.
    """
    n = len(order)
    if n == 0:
        return (
            dev.from_host(np.empty((0, 2), dtype=dev.REAL)),
            dev.from_host(np.empty(0, dtype=np.int32)),
            dev.from_host(np.empty(0, dtype=np.int64)),
        )
    positions, charges, planes = dev.launch(
        "vortex_place",
        source("vortices", dev.DIALECT),
        n,
        {
            "order": dev.cast(order, np.int32),
            "found": found,
            "corners": corners,
            "grid": dev.from_host(np.array([*origin, *spacing], dtype=dev.REAL)),
            "size": dev.from_host(np.array([rows, cols], dtype=np.int32)),
        },
        {
            "positions": Output((2 * n,), dev.REAL),
            "charges": Output((n,), np.int32),
            "planes": Output((n,), np.int64),
        },
    )
    return positions.reshape(n, 2), charges, planes


def place(
    found,
    corners,
    order,
    rows: int,
    cols: int,
    spacing: tuple[float, float],
    origin: tuple[float, float],
) -> tuple:
    """Return the vortices of the list's rows ``order`` picks, on found's backend.

    Each is placed at the zero of its plaquette's bilinear interpolant: with
    the corners z0 at (0, 0), z1 at (1, 0), z2 at (1, 1) and z3 at (0, 1) in
    (u, v) = (column, row), ``z0 + B u + C v + D u v`` is 0 where ``P = z0 +
    B u`` and ``Q = C + D u`` are parallel, a quadratic in u, and then at ``v
    = -Re(P Q*) / |Q|^2``. Of its two roots, the one nearest the plaquette,
    clipped to it; with neither finite, its centre. A far half wraps to the
    first row or column. In binary64 on the CPU and CUDA, binary32 on Metal.

    Args:
        found (Any): ``(m, COLUMNS)`` int32, rows of plaquette_vortices.
        corners (Any): ``(m, CORNERS)`` complex, their corners.
        order (Any): ``(n,)`` integer, the rows to place, in their order.
        rows (int): The planes' rows.
        cols (int): The planes' columns.
        spacing (tuple): (dx, dy), the step between columns and between rows.
        origin (tuple): (x, y) of the point (row 0, column 0).

    Returns:
        tuple: ``(n, 2)`` positions (float64; MLX float32), ``(n,)`` int32
            charges and ``(n,)`` int64 planes.
    """
    backend = backend_of(found)
    if backend is Backend.CPU:
        return host_place(found, corners, order, rows, cols, spacing, origin)
    dev = kernels_of(backend)
    pairs = dev.cast(corners, DEVICE_FIELD).view(dev.xp.float32)
    return device_place(dev, found, pairs, order, rows, cols, spacing, origin)


def device_detect(
    dev: ModuleType,
    stack,
    floor: float,
    half_rows: int,
    half_cols: int,
    periodic: bool,
    capacity: int,
    spacing: tuple[float, float],
    origin: tuple[float, float],
) -> tuple:
    """Return the positions (REAL), charges and planes of a device stack's vortices.

    The list (vortex_plaquette, one host sync for its count), sorted on the
    device by plane then plaquette, then vortex_place.
    """
    rows, cols = stack.shape[-2:]
    least = device_least(dev, stack, floor)
    count, found, corners = device_list(
        dev, stack, least, half_rows, half_cols, capacity, periodic
    )
    if count > capacity:
        _, found, corners = device_list(
            dev, stack, least, half_rows, half_cols, count, periodic
        )
    order = dev.xp.argsort(found[:, PLANE] * (rows * cols) + found[:, PLAQUETTE])
    return device_place(dev, found, corners, order, rows, cols, spacing, origin)


def detect(
    A,
    floor: float,
    half_rows: int,
    half_cols: int,
    periodic: bool,
    capacity: int,
    spacing: tuple[float, float],
    origin: tuple[float, float],
) -> tuple:
    """Return the positions, charges and planes of A's vortices, on A's backend.

    Args:
        A (Any): The field, ``(*planes, rows, cols)``, numpy, cupy or MLX.
        floor (float): The box's least mean intensity, over the plane's mean.
        half_rows (int): Half the mask box's rows.
        half_cols (int): Half the mask box's columns.
        periodic (bool): Whether the plane wraps (plaquette_vortices).
        capacity (int): Rows of the list of a first launch.
        spacing (tuple): (dx, dy), the step between columns and between rows.
        origin (tuple): (x, y) of the point (row 0, column 0).

    Returns:
        tuple: ``(n, 2)`` positions (float64; MLX float32), ``(n,)`` int32
            charges and ``(n,)`` int64 planes, sorted by plane, then
            plaquette.

    Raises:
        TypeError: If A is not complex64 or complex128.
        ValueError: If the planes or the box do not fit the kernel.
    """
    rows, cols = A.shape[-2:]
    stack = A.reshape(-1, rows, cols)
    backend = backend_of(A)
    if backend is Backend.CPU:
        check_field(A.dtype)
        return host_detect(
            stack, floor, half_rows, half_cols, periodic, capacity, spacing, origin
        )
    dev = kernels_of(backend)
    return device_detect(
        dev,
        device_field(dev, stack),
        floor,
        half_rows,
        half_cols,
        periodic,
        capacity,
        spacing,
        origin,
    )
