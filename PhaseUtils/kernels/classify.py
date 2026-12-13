"""classify_vortices on every backend: libphaseutils_cpu, after a device's rounds.

``classify_vortices(positions, charges)`` takes ``(n, 2)`` positions and
``(n,)`` charges of one backend and returns three ``(n,)`` int32 host arrays:
each vortex's dipole partner, the round of rule 1 that paired it (-1 and -1
for none), and its cluster's least index (-1 in a dipole).
PhaseUtils/vortices.py builds the VortexClusters from them. The rules and
arithmetic are those of native/cpu/include/phaseutils_cpu.h.

numpy runs libphaseutils_cpu alone, on k-d trees. On a device, rule 1's
rounds run as the kernels of shared_source/classify.h, on a uniform grid
(which only sets how far its searches look, never what they find), for
MOST_PASSES pairing passes, queued with no host sync between them: the
device keeps rule 1's state (ctl), and passes after it is settled do
nothing. Once rule 1 is done, libphaseutils_cpu runs rule 2 alone; else (the
passes ran out, or one left more vortices waiting on ties than it paired)
the round left unsettled is undone and libphaseutils_cpu goes on from it,
then runs rule 2. A grid with a cell over MOST_PER_CELL leaves rule 1 to the
CPU from round 0. CUDA's distances are the CPU's bit for bit, so its answer
is too; Metal's rounds are float32.

Nothing here imports a device library.
"""

import ctypes
import functools
import math
from types import ModuleType

import numpy as np

from . import Backend, backend_of, kernels_of
from .device import Output, source

# Vortices per cell on average (a cell grid's usual choice; not tuned).
CELL_OCCUPANCY = 2.0
# Cells along an axis at most: Metal's float32 cell indices then err by under
# 4096 x 2^-22 = 1e-3 cells, within RING_SLACK.
MAX_CELLS_PER_AXIS = 4096
# A device's search stops before ring k once every vortex left is farther
# than the radius sought: ring k's are at least k - 1 cells away, less
# RING_SLACK cells for the rounding of the float32 cell indices (7e-4 cells at
# most, 3 float32 ulps of 4096), and SLACK_EPSILONS machine epsilons of the
# distance type for the rounding of dx dx + dy dy (4 at most: dx, dy, the
# squares, the sum, half an epsilon each) and of the bound itself. Slack only
# widens a search.
RING_SLACK = 0.01
SLACK_EPSILONS = 8
# Most vortices one call takes: indices are int32.
MOST_VORTICES = 2**31 - 1
# Pairing passes a device runs, all queued at once, before the CPU takes
# over: a pass pairs at least the least index waiting, so a chain of ties
# takes one a dipole. Uniform random frames take one a round, seven in all
# for the live frame (bench/live.py, 21736 vortices); the 08301817 defect
# frames (5k-10k vortices) seven.
MOST_PASSES = 8
# ctl's entries and rule 1's phases (classify.h CLASSIFY_ROUND ...).
ROUND, PHASE = 0, 1
CTL = 3
DONE = 2  # classify.h CLASSIFY_DONE
# Arrays read back from the device ahead of ctl: partner, round, sign.
READBACK = 3
# Vortices in a grid cell at most before the CPU takes rule 1 from round 0:
# a crowded cell (a dense core in a wide box) makes each of its vortices
# scan it all; uniform frames hold at most about 12 (CELL_OCCUPANCY 2).
MOST_PER_CELL = 64
# nearest_one's outputs: each vortex's least distance^2, the least index at
# it and whether several are.
NEAR_NAMES = ("near", "witness", "tied")


def counts(positions, charges) -> int:
    """Return the number of vortices, or raise if the shapes do not fit.

    Raises:
        ValueError: If positions is not ``(n, 2)``, charges not ``(n,)``, or n
            is over MOST_VORTICES.
    """
    if len(positions.shape) != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions are (n, 2), not {tuple(positions.shape)}")
    elif tuple(charges.shape) != (positions.shape[0],):
        raise ValueError(
            f"{tuple(charges.shape)} charges for {positions.shape[0]} positions"
        )
    elif positions.shape[0] > MOST_VORTICES:
        raise ValueError(f"at most {MOST_VORTICES} vortices, not {positions.shape[0]}")
    else:
        return int(positions.shape[0])


def check_box(lower: np.ndarray, upper: np.ndarray, finite: bool = True) -> None:
    """Raise unless every position, and so the box's extent, is finite.

    Args:
        lower (np.ndarray): The least x and y, float64.
        upper (np.ndarray): The greatest x and y.
        finite (bool): Whether every position is finite, where a device's
            least and greatest may skip a NaN.

    Raises:
        ValueError: If a position or the extent (the grid's) is not finite.
    """
    with np.errstate(over="ignore"):
        extent = upper - lower
    if not (finite and np.all(np.isfinite(np.concatenate((lower, upper, extent))))):
        raise ValueError(
            "classify_vortices takes finite positions in a box of finite extent, "
            f"not a box from {lower.tolist()} to {upper.tolist()}"
        )
    else:
        return


def grid(lower: np.ndarray, upper: np.ndarray, n: int) -> tuple[float, int, int]:
    """Return the search grid's cell side, columns and rows.

    About CELL_OCCUPANCY vortices a cell over the box from lower to upper; a
    box flat along an axis is taken as a strip of n / CELL_OCCUPANCY cells.

    Args:
        lower (np.ndarray): The least x and y.
        upper (np.ndarray): The greatest x and y.
        n (int): The vortices.

    Returns:
        tuple: (cell, cols, rows), cell > 0 and every vortex within the grid.
    """
    width, height = (float(u - v) for u, v in zip(upper, lower, strict=True))
    extent = max(width, height)
    if n == 0 or extent == 0:
        return 1.0, 1, 1
    # The area over extent^2, so that nothing underflows for a small box.
    shape = max(width / extent * (height / extent), 1 / n)
    cell = max(
        extent * math.sqrt(shape * CELL_OCCUPANCY / n), extent / MAX_CELLS_PER_AXIS
    )
    cols, rows = (
        min(int(side / cell) + 1, MAX_CELLS_PER_AXIS) for side in (width, height)
    )
    return cell, cols, rows


def scale(cell: float) -> tuple[int, float]:
    """Return shift and inv, cell = 2^shift / inv with inv in (1, 2]: float32 safe."""
    fraction, shift = math.frexp(cell)
    return shift, 1 / fraction


def ring_bounds(cell: float, count: int, dtype: np.dtype) -> np.ndarray:
    """Return, for k < count, the least distance^2 to ring k, shrunk.

    Args:
        cell (float): The cell side.
        count (int): The rings, the grid's longer side and 1.
        dtype (np.dtype): The device's distance type.

    Returns:
        np.ndarray: ``(count,)`` of dtype; infinite where the square
            overflows, as dx dx + dy dy then does.
    """
    gap = np.maximum(np.arange(count) - 1 - RING_SLACK, 0) * cell
    shrink = 1 - SLACK_EPSILONS * float(np.finfo(dtype).eps)
    with np.errstate(over="ignore"):
        return (gap * gap * shrink).astype(dtype)


def scalar(dev: ModuleType, value: int):
    """Return a one-int32 device array."""
    return dev.from_host(np.array([value], dtype=np.int32))


def build_grid(dev: ModuleType, run: dict) -> dict:
    """Return the grid of the vortices.

    Args:
        dev (ModuleType): The backend (kernels/cuda.py, metal.py).
        run (dict): The call's arrays: pos, corner; n and the box, lower and
            upper.

    Returns:
        dict: home, order, spos, first, last, ring and size, in classify.h's
            argument order.
    """
    n, header = run["n"], run["header"]
    cell, cols, rows = grid(run["lower"], run["upper"], n)
    shift, inv = scale(cell)
    size = dev.from_host(np.array([n, cols, rows, shift], dtype=np.int32))
    inputs = {
        "pos": run["pos"],
        "corner": run["corner"],
        "inv": dev.from_host(np.array([inv], dtype=np.float32)),
        "size": size,
    }
    (home,) = dev.launch(
        "cells_one", header, n, inputs, {"home": Output((n,), np.int32)}
    )
    order = dev.xp.argsort(home).astype(home.dtype)
    first, last = dev.launch(
        "bounds_one",
        header,
        n,
        {"home": home, "order": order, "size": size},
        {name: Output((cols * rows,), np.int32, 0) for name in ("first", "last")},
    )
    return {
        "home": home,
        "order": order,
        "spos": run["pos"].reshape(-1, 2)[order].reshape(-1),
        "first": first,
        "last": last,
        "ring": dev.from_host(ring_bounds(cell, max(cols, rows) + 1, dev.REAL)),
        "size": size,
    }


def search_inputs(run: dict, grid: dict, rest: dict) -> dict:
    """Return the inputs of the searches (nearest_one ... best_one): the grid's, then rest."""
    return {
        "pos": run["pos"],
        "sign": run["sign"],
        "partner": run["partner"],
        **grid,
        **rest,
    }


def nearest(dev: ModuleType, run: dict, grid: dict, last: tuple) -> tuple:
    """Queue a pass's searches: nearest_one in state ctl if counts is None (the first
    pass), else nearest_settle_one, which settles the last pass (counts, ctl) first.

    Args:
        dev (ModuleType): The backend.
        run (dict): The call's arrays.
        grid (dict): The grid (build_grid).
        last (tuple): near, ctl and counts, the state the previous pass left.

    Returns:
        tuple: near, witness and tied, and the pass's state.
    """
    n, header = run["n"], run["header"]
    near, ctl, counts = last
    near_in = dict(zip([f"{name}_in" for name in NEAR_NAMES], near, strict=True))
    outputs = {
        name: Output((n,), dtype)
        for name, dtype in zip(NEAR_NAMES, (dev.REAL, np.int32, np.int32), strict=True)
    }
    if counts is None:
        inputs = search_inputs(run, grid, {"ctl": ctl, **near_in})
        return dev.launch("nearest_one", header, n, inputs, outputs), ctl
    else:
        inputs = search_inputs(run, grid, {"counts": counts, "ctl_in": ctl, **near_in})
        *near, ctl = dev.launch(
            "nearest_settle_one",
            header,
            n,
            inputs,
            {**outputs, "ctl": Output((CTL,), np.int32)},
        )
        return near, ctl


def one_pass(dev: ModuleType, run: dict, grid: dict, last: tuple) -> tuple:
    """Queue rule 1's pass that ctl, as the last pass's counts settle it, says: a
    round's searches if it starts one, then a pairing.

    Args:
        dev (ModuleType): The backend.
        run (dict): The call's arrays, partner and round updated.
        grid (dict): The grid (build_grid).
        last (tuple): near (witness and tied, as nearest_one left them), ctl (rule 1's
            state before the last pass) and counts (the last pass's, None before the
            first), the state the previous pass left.

    Returns:
        tuple: near, as nearest_one leaves it; the state the pass ran in; its counts.
    """
    n, header = run["n"], run["header"]
    near, ctl = nearest(dev, run, grid, last)
    (best,) = dev.launch(
        "best_one",
        header,
        n,
        search_inputs(
            run, grid, {"ctl": ctl, **dict(zip(NEAR_NAMES, near, strict=True))}
        ),
        {"best": Output((n,), np.int32)},
    )
    run["partner"], run["round"], state = dev.launch(
        "accept_one",
        header,
        n,
        {
            "best": best,
            "partner_in": run["partner"],
            "round_in": run["round"],
            "size": grid["size"],
            "ctl": ctl,
        },
        {name: Output((n,), np.int32) for name in ("partner", "round", "state")},
    )
    (counts,) = dev.launch(
        "count_one",
        header,
        n,
        {"state": state, "size": grid["size"]},
        {"counts": Output((2,), np.int32, 0, atomic=True)},
    )
    return near, ctl, counts


def dipoles(dev: ModuleType, run: dict):
    """Queue rule 1 on the device, MOST_PASSES passes, into run's partner and round.

    Returns:
        The state after the last pass, on the device: its round and phase
        say whether rule 1 is done or the CPU goes on from that round.
    """
    n, header = run["n"], run["header"]
    grid = build_grid(dev, run)
    crowd = (grid["last"] - grid["first"]).max()[None].astype(dev.xp.int32)
    dtypes = (np.int32, np.int32, dev.REAL, np.int32, np.int32)
    names = ("partner", "round", *NEAR_NAMES)
    ctl, run["partner"], run["round"], *near = dev.launch(
        "begin_one",
        header,
        n,
        {"crowd": crowd, "limit": scalar(dev, MOST_PER_CELL), "size": grid["size"]},
        {
            "ctl": Output((CTL,), np.int32),
            **{
                name: Output((n,), dtype)
                for name, dtype in zip(names, dtypes, strict=True)
            },
        },
    )
    last = (near, ctl, None)
    for _ in range(MOST_PASSES):
        last = one_pass(dev, run, grid, last)
    _, ctl, counts = last
    (ctl,) = dev.launch(
        "settle_one",
        header,
        1,
        {"counts": counts, "ctl_in": ctl},
        {"ctl": Output((CTL,), np.int32)},
    )
    return ctl


@functools.cache
def native():
    """Return libphaseutils_cpu's classify_vortices, typed: loaded on first use."""
    pointer = ctypes.c_void_p
    # positions, sign, n, first_round, partner, round, root, work (phaseutils_cpu.h).
    return kernels_of(Backend.CPU).bind(
        "phaseutils_cpu_classify_vortices",
        pointer,
        pointer,
        ctypes.c_size_t,
        ctypes.c_int32,
        *(pointer,) * 4,
    )


@functools.cache
def native_clusters():
    """Return libphaseutils_cpu's classify_clusters, typed: loaded on first use."""
    pointer = ctypes.c_void_p
    # positions, sign, n, partner, root, work (phaseutils_cpu.h).
    return kernels_of(Backend.CPU).bind(
        "phaseutils_cpu_classify_clusters",
        pointer,
        pointer,
        ctypes.c_size_t,
        *(pointer,) * 3,
    )


def on_host(
    positions: np.ndarray,
    sign: np.ndarray,
    first_round: int = 0,
    partner: np.ndarray | None = None,
    rounds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return each vortex's partner, round and root, run on libphaseutils_cpu.

    Args:
        positions (np.ndarray): ``(n, 2)`` float64, finite.
        sign (np.ndarray): ``(n,)`` int8 signs.
        first_round (int): The round rule 1 goes on from.
        partner (np.ndarray | None): The dipoles of the rounds before, as
            int32 partners, or none for -1 each.
        rounds (np.ndarray | None): Their rounds, likewise.

    Returns:
        tuple: Three ``(n,)`` int32 arrays and the work (nodes opened and
            distances computed: phaseutils_cpu.h).
    """
    n = len(sign)
    p = np.ascontiguousarray(positions, dtype=np.float64)
    sign = np.ascontiguousarray(sign, dtype=np.int8)
    partner, rounds = (
        np.full(n, -1, dtype=np.int32)
        if given is None
        else np.array(given, dtype=np.int32, order="C")
        for given in (partner, rounds)
    )
    root = np.empty(n, dtype=np.int32)
    work = ctypes.c_uint64()
    status = native()(
        p.ctypes.data,
        sign.ctypes.data,
        n,
        first_round,
        partner.ctypes.data,
        rounds.ctypes.data,
        root.ctypes.data,
        ctypes.byref(work),
    )
    kernels_of(Backend.CPU).check(status, "classify_vortices")
    return partner, rounds, root, work.value


def clusters_on_host(
    positions: np.ndarray, sign: np.ndarray, partner: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return each vortex's cluster root by rule 2 alone, run on libphaseutils_cpu.

    Args:
        positions (np.ndarray): ``(n, 2)`` float64, finite.
        sign (np.ndarray): ``(n,)`` int8 signs.
        partner (np.ndarray): ``(n,)`` int32 partners of rule 1's dipoles, all
            of them, or -1.

    Returns:
        tuple: The ``(n,)`` int32 roots and the work (phaseutils_cpu.h).
    """
    p = np.ascontiguousarray(positions, dtype=np.float64)
    sign = np.ascontiguousarray(sign, dtype=np.int8)
    partner = np.ascontiguousarray(partner, dtype=np.int32)
    if p.shape != (len(sign), 2) or partner.shape != (len(sign),):
        raise ValueError(
            f"positions {p.shape}, signs {sign.shape} and partners {partner.shape} do not fit"
        )
    root = np.empty(len(sign), dtype=np.int32)
    work = ctypes.c_uint64()
    status = native_clusters()(
        p.ctypes.data,
        sign.ctypes.data,
        len(sign),
        partner.ctypes.data,
        root.ctypes.data,
        ctypes.byref(work),
    )
    kernels_of(Backend.CPU).check(status, "classify_clusters")
    return root, work.value


def signs(charges, dtype):
    """Return the charges' signs as dtype, 0 for a zero or NaN charge."""
    return (charges > 0).astype(dtype) - (charges < 0).astype(dtype)


def on_device(dev: ModuleType, positions, charges) -> tuple[np.ndarray, ...]:
    """Return each vortex's partner, round and cluster root: rule 1 on a device first.

    Args:
        dev (ModuleType): The backend: kernels/cuda.py or metal.py.
        positions: ``(n, 2)`` positions on its device.
        charges: ``(n,)`` charges on its device.

    Returns:
        tuple: Three ``(n,)`` int32 host arrays.

    Raises:
        ValueError: If a position, or the positions' extent, is not finite
            in REAL.
    """
    n, xp = len(charges), dev.xp
    if n == 0:
        return tuple(np.empty(0, dtype=np.int32) for _ in range(3))
    # One copy, which rule 2 needs anyway, gives the box: no sync on device reductions.
    host = dev.to_host(dev.cast(positions, np.float64))
    # x and y in rows: numpy reduces an (n, 2) array's axis 0 some 30 times slower.
    xy = np.ascontiguousarray(host.T).astype(dev.REAL)
    lower, upper = xy.min(axis=1).astype(np.float64), xy.max(axis=1).astype(np.float64)
    check_box(lower, upper, finite=bool(np.isfinite(xy).all()))
    p = dev.cast(positions, dev.REAL)
    sign = signs(charges, xp.int32)
    run = {
        "n": n,
        "header": source("classify", dev.DIALECT),
        "pos": p.reshape(-1),
        "lower": lower,
        "upper": upper,
        "corner": dev.from_host(lower.astype(dev.REAL)),
        "sign": sign,
    }
    ctl = dipoles(dev, run)
    found = dev.to_host(xp.concatenate([run["partner"], run["round"], sign, ctl]))
    partner, rounds, sign = found[: READBACK * n].reshape(READBACK, n)
    round_no, phase = found[READBACK * n + ROUND], found[READBACK * n + PHASE]
    # The round left unsettled (none if rule 1 is done) goes back to the CPU.
    undone = rounds == round_no
    partner, rounds = (np.where(undone, -1, a) for a in (partner, rounds))
    if phase == DONE:
        return partner, rounds, clusters_on_host(host, sign.astype(np.int8), partner)[0]
    else:
        return on_host(host, sign.astype(np.int8), int(round_no), partner, rounds)[:3]


def classify_vortices(positions, charges) -> tuple[np.ndarray, ...]:
    """Return each vortex's partner, round and cluster root, as three int32 host arrays.

    Args:
        positions: ``(n, 2)`` positions, numpy, cupy or MLX.
        charges: ``(n,)`` charges of the same backend; only their signs count.

    Raises:
        ValueError: If the shapes do not fit, or a position or the
            positions' extent is not finite.
    """
    n = counts(positions, charges)
    backend = backend_of(positions)
    if backend is not Backend.CPU:
        return on_device(kernels_of(backend), positions, charges)
    p = np.ascontiguousarray(positions, dtype=np.float64)
    xy = np.ascontiguousarray(p.T)
    lower, upper = (xy.min(axis=1), xy.max(axis=1)) if n else (np.zeros(2),) * 2
    check_box(lower, upper)
    return on_host(p, signs(charges, np.int8))[:3]
