"""classify_vortices on every backend: libphaseutils_cpu, after a device's rounds.

``classify_vortices(positions, charges)`` takes ``(n, 2)`` positions and
``(n,)`` charges of one backend and returns three ``(n,)`` int32 host arrays:
each vortex's dipole partner, the round of rule 1 that paired it (-1 and -1
for none), and its cluster's least index (-1 in a dipole).
PhaseUtils/vortices.py builds the VortexClusters from them. The rules and
arithmetic are those of native/cpu/include/phaseutils_cpu.h.

numpy runs libphaseutils_cpu alone, on k-d trees. On a device, rule 1's
rounds run as the kernels of shared_source/classify.h, on a uniform grid
(which only sets how far its searches look, never what they find), for at
most MOST_PASSES pairing passes in all, each a host sync, and none that
leaves more vortices waiting on ties than it pairs; the round left
unsettled is undone and libphaseutils_cpu goes on from it, then runs rule 2.
A grid with a cell over MOST_PER_CELL leaves rule 1 to the CPU from round 0.
CUDA's distances are the CPU's bit for bit, so its answer is too; Metal's
rounds are float32.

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
# Which vortices a grid holds (cells_one of classify.h): every one, or those
# in no dipole.
KEEP_EVERY, KEEP_LEFT = 0, 1
# Rule 1 rebuilds its grid over the vortices left once they are at most this
# fraction of those it holds, so that searches skip the paired ones (the
# 76k-vortex frame: 74% pair in the first round).
REBUILD_BELOW = 0.5
# Pairing passes a device runs in all before the CPU takes over: a pass
# pairs at least the least index waiting, so a chain of ties takes one a
# dipole, each a host sync. Uniform random frames take one a round, five in
# all; the 08301817 defect frames (5k-10k vortices) seven.
MOST_PASSES = 8
# Vortices in a grid cell at most before the CPU takes rule 1 from round 0:
# a crowded cell (a dense core in a wide box) makes each of its vortices
# scan it all; uniform frames hold at most about 12 (CELL_OCCUPANCY 2).
MOST_PER_CELL = 64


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


def build_grid(dev: ModuleType, run: dict, keep: int, count: int) -> dict:
    """Return a grid of the vortices keep selects, sized for count of them.

    Args:
        dev (ModuleType): The backend (kernels/cuda.py, metal.py).
        run (dict): The call's arrays: pos, corner, partner, sign; n and the
            box, lower and upper.
        keep (int): KEEP_EVERY or KEEP_LEFT (cells_one of
            classify.h).
        count (int): How many it keeps, at most.

    Returns:
        dict: home, order, spos, first, last, ring and size, in classify.h's
            argument order.
    """
    n, header = run["n"], run["header"]
    cell, cols, rows = grid(run["lower"], run["upper"], count)
    shift, inv = scale(cell)
    size = dev.from_host(np.array([n, cols, rows, shift], dtype=np.int32))
    inputs = {
        "pos": run["pos"],
        "corner": run["corner"],
        "inv": dev.from_host(np.array([inv], dtype=np.float32)),
        "size": size,
        "keep": scalar(dev, keep),
        "partner": run["partner"],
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


def grid_inputs(run: dict, grid: dict) -> dict:
    """Return the inputs of a search kernel: pos, sign, partner, then the grid."""
    return {"pos": run["pos"], "sign": run["sign"], "partner": run["partner"], **grid}


def pair_round(dev: ModuleType, run: dict, grid: dict, near: list, round_no: int):
    """Pair one round's dipoles into run's partner and round, within run's passes.

    Args:
        dev (ModuleType): The backend.
        run (dict): The call's arrays, partner and round updated; passes, the
            passes left, lowered.
        grid (dict): The round's grid (build_grid).
        near (list): near, witness and tied, as nearest_one left them.
        round_no (int): The round.

    Returns:
        int | None: The vortices it paired, two a dipole, or None if the
            passes ran out first or a pass left more waiting than it paired.
    """
    n, header, taken = run["n"], run["header"], 0
    step = scalar(dev, round_no)
    while run["passes"] > 0:
        run["passes"] -= 1
        inputs = grid_inputs(run, grid)
        inputs.update(near=near[0], witness=near[1], tied=near[2])
        (best,) = dev.launch(
            "best_one", header, n, inputs, {"best": Output((n,), np.int32)}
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
                "step": step,
            },
            {name: Output((n,), np.int32) for name in ("partner", "round", "state")},
        )
        paired, waiting = dev.to_host(
            dev.xp.stack([(state == 1).sum(), (state == 2).sum()])
        )
        taken += int(paired)
        if waiting == 0:
            return taken
        elif waiting > paired:
            # Ties chain most of those waiting (a lattice): one pair a pass.
            return None
    return None


def dipoles(dev: ModuleType, run: dict) -> int:
    """Rule 1 on the device, round after round, into run's partner and round.

    Returns:
        int: The first round it did not finish, undone: the CPU's to run.
    """
    n, header, xp = run["n"], run["header"], dev.xp
    grid, held, left = build_grid(dev, run, KEEP_EVERY, n), n, n
    if int(dev.to_host((grid["last"] - grid["first"]).max()[None])[0]) > MOST_PER_CELL:
        return 0
    names = ("near", "witness", "tied")
    dtypes = (dev.REAL, np.int32, np.int32)
    near = [dev.from_host(np.zeros(n, dtype=dtype)) for dtype in dtypes]
    for round_no in range(n + 1):
        if left <= held * REBUILD_BELOW:
            grid, held = build_grid(dev, run, KEEP_LEFT, left), left
        inputs = grid_inputs(run, grid)
        inputs.update(
            again=scalar(dev, int(round_no > 0)),
            near_in=near[0],
            witness_in=near[1],
            tied_in=near[2],
        )
        outputs = {
            name: Output((n,), dtype) for name, dtype in zip(names, dtypes, strict=True)
        }
        near = dev.launch("nearest_one", header, n, inputs, outputs)
        taken = pair_round(dev, run, grid, near, round_no)
        if taken is None:
            undone = run["round"] == round_no
            run["partner"] = xp.where(undone, -1, run["partner"])
            run["round"] = xp.where(undone, -1, run["round"])
            return round_no
        elif taken == 0:
            return round_no
        left -= taken
    return n + 1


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
    p = dev.cast(positions, dev.REAL)
    bad = (~xp.isfinite(p)).sum()[None].astype(p.dtype)
    box = dev.to_host(xp.concatenate([p.min(axis=0), p.max(axis=0), bad]))
    lower, upper = box[:2].astype(np.float64), box[2:4].astype(np.float64)
    check_box(lower, upper, finite=box[4] == 0)
    sign = signs(charges, xp.int32)
    run = {
        "n": n,
        "header": source("classify", dev.DIALECT),
        "pos": p.reshape(-1),
        "lower": lower,
        "upper": upper,
        "corner": dev.from_host(lower.astype(dev.REAL)),
        "sign": sign,
        "partner": dev.from_host(np.full(n, -1, dtype=np.int32)),
        "round": dev.from_host(np.full(n, -1, dtype=np.int32)),
        "passes": MOST_PASSES,
    }
    first_round = dipoles(dev, run)
    partner, rounds, sign = dev.to_host(xp.stack([run["partner"], run["round"], sign]))
    return on_host(
        dev.to_host(dev.cast(positions, np.float64)),
        sign.astype(np.int8),
        first_round,
        partner,
        rounds,
    )[:3]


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
    lower, upper = (p.min(axis=0), p.max(axis=0)) if n else (np.zeros(2),) * 2
    check_box(lower, upper)
    return on_host(p, signs(charges, np.int8))[:3]
