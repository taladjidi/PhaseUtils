"""Time the live chain per backend: ring slot -> field -> phase -> later stages.

    uv run python bench/live.py [--backends cpu metal cuda] [--repeats 21]

A 2160 x 3840 uint16 speckle interferogram (bench/frames.py, about 22k
vortices in its 1080 x 1920 field) fills each slot of a numpy ring with
padded rows. Each stage is timed warm and synchronised (cupy stream sync,
mx.eval), median of --repeats runs, and the total is compared with a 60 Hz
camera's 16.7 ms. A stage whose function takes host arrays only on this
commit runs on host copies, timed with the copies, and is labelled so.
"""

import argparse
import functools
import os
import platform
import time
from typing import Any

import frames
import numpy as np

from PhaseUtils.kernels import Backend, find_backend, kernels_of
from PhaseUtils.live import Live, Ring, Stage
from PhaseUtils.velocity import velocity
from PhaseUtils.vortices import classify_vortices, detect_vortices

# A 60 Hz camera's frame period (ms): the whole chain's budget
BUDGET_MS = 1000 / 60
# The slot -> decimated phase target (ms): a quarter of the 16.7 ms budget
PHASE_TARGET_MS = 4.0
SLOTS = 4
# padding pixels at each row's end, as a driver's aligned row stride
ROW_PADDING = 64
# runs before timing: kernel compilation, FFT plans, page faults
WARMUP = 3
# the camera's pixel pitch (m) and the vortex mask's half side (m)
PITCH = 3.45e-6
SMOOTHING = 4 * 2 * PITCH
FLOOR = 0.0


def ring_buffer() -> np.ndarray:
    """A (SLOTS, Ny, Nx) uint16 ring with padded rows, the frame in each slot."""
    frame = frames.interferogram()
    rows, cols = frame.shape
    memory = np.zeros((SLOTS, rows, cols + ROW_PADDING), dtype=np.uint16)
    buffer = memory[..., :cols]
    buffer[:] = frame
    return buffer


def arrays(value) -> list:
    """The arrays in a result: an array, or a tuple of them, nested."""
    if isinstance(value, tuple):
        return [a for item in value for a in arrays(item)]
    elif find_backend(value) is not None:
        return [value]
    else:
        return []


def sync(backend: Backend, *values) -> None:
    """Wait until every array of values is computed."""
    match backend:
        case Backend.METAL:
            import mlx.core as mx

            mx.eval(*[a for v in values for a in arrays(v)])
        case Backend.CUDA:
            import cupy as cp

            cp.cuda.Device().synchronize()
        case _:
            pass


def median_ms(backend: Backend, run, repeats: int) -> tuple[float, Any]:
    """Median wall time (ms) of run(), synchronised, after WARMUP runs."""
    for _ in range(WARMUP):
        out = run()
        sync(backend, out)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = run()
        sync(backend, out)
        times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times)), out


def where(values, backend: Backend) -> str:
    """'' if every array of values is on backend, else where they are."""
    found = {find_backend(a) for a in arrays(values)}
    return "" if found <= {backend} else "host"


def timed_later(backend: Backend, function, inputs: tuple, repeats: int):
    """Time function(*inputs): (ms, output, where the output is)."""
    ms, out = median_ms(backend, functools.partial(function, *inputs), repeats)
    return ms, out, where(out, backend)


def load(live: Live, slot: int):
    """live.load(slot); on CUDA, then release the buffer as process would."""
    frame = live.load(slot)
    if live.uploads is not None:
        live.uploads.wait(frame)
        live.uploads.consumed(frame)
    return frame


def process(live: Live, stage: Stage, wavevector: bool = False):
    """Slot 1 through live up to stage."""
    return live.process(live.load(1), stage, wavevector)


def rest_offset_ms(
    backend: Backend, buffer: np.ndarray, options: dict, repeats: int
) -> float:
    """Time slot -> field and offset from the rest frame in slot 1.

    Its own Live: call it with no other one open on the ring (CUDA would
    page-lock it twice).
    """
    live = Live(Ring.of(buffer), backend, rest=buffer[1], **options)
    try:
        run = functools.partial(process, live, Stage.FIELD, True)
        ms, _ = median_ms(backend, run, repeats)
    finally:
        live.close()
    return ms


def bench(backend: Backend, buffer: np.ndarray, repeats: int) -> list[tuple]:
    """Return (stage, ms, note) rows of one backend."""
    rows, cols = buffer.shape[1:]
    options = {
        "center": (rows // 4, cols // 4),
        "radius": min(rows, cols // 2 + 1) // 2,
        "pitch": PITCH,
        "smoothing": SMOOTHING,
        "floor": FLOOR,
    }
    live = Live(Ring.of(buffer), backend, **options)
    table = []
    try:
        load_ms, _ = median_ms(backend, functools.partial(load, live, 1), repeats)
        cumulative = {}
        for stage in (Stage.FRAME, Stage.FIELD, Stage.PHASE):
            run = functools.partial(process, live, stage)
            cumulative[stage], out = median_ms(backend, run, repeats)
        wave_ms, _ = median_ms(
            backend, functools.partial(process, live, Stage.FIELD, True), repeats
        )
        clusters_ms, _ = median_ms(
            backend, functools.partial(process, live, Stage.CLUSTERS), repeats
        )
        table += [
            ("load slot", load_ms, ""),
            ("frame u16 -> f32", cumulative[Stage.FRAME] - load_ms, ""),
            (
                "field (rfft2, band, ifft2)",
                cumulative[Stage.FIELD] - cumulative[Stage.FRAME],
                "",
            ),
            ("phase", cumulative[Stage.PHASE] - cumulative[Stage.FIELD], ""),
            ("(+ carrier offset)", wave_ms - cumulative[Stage.FIELD], "not in total"),
        ]
        if backend is Backend.CUDA:
            table.append(
                (
                    "slot -> phase, pipelined",
                    pipelined_ms(live, repeats),
                    "not in total",
                )
            )
        step = 2 * PITCH
        later = [
            timed_later(
                backend, functools.partial(velocity, dx=step), (out.phase,), repeats
            )
        ]
        detect = functools.partial(
            detect_vortices, smoothing=SMOOTHING, floor=FLOOR, spacing=(step, step)
        )
        later.append(timed_later(backend, detect, (out.field,), repeats))
        found = later[-1][1]
        later.append(
            timed_later(
                backend, classify_vortices, (found.positions, found.charges), repeats
            )
        )
    finally:
        live.close()
    rest_ms = rest_offset_ms(backend, buffer, options, repeats)
    table += [
        ("(+ offset from rest)", rest_ms - cumulative[Stage.FIELD], "not in total"),
        ("slot -> clusters, one call", clusters_ms, "not in total"),
    ]
    names = ["velocity", f"vortices ({len(found.charges)})", "clusters"]
    table += [
        (name, ms, note) for name, (ms, _, note) in zip(names, later, strict=True)
    ]
    table.append(
        ("slot -> phase", cumulative[Stage.PHASE], f"target {PHASE_TARGET_MS} ms")
    )
    total = cumulative[Stage.PHASE] + sum(ms for ms, _, _ in later)
    table.append(("total", total, f"budget {BUDGET_MS:.1f} ms"))
    return table


def pipelined_ms(live: Live, repeats: int) -> float:
    """Per-frame time of slot -> phase with the next slot's upload overlapped."""
    import cupy as cp

    loaded = live.load(0)
    times = []
    for i in range(WARMUP + repeats):
        start = time.perf_counter()
        following = live.load((i + 1) % SLOTS)
        live.process(loaded, Stage.PHASE)
        cp.cuda.get_current_stream().synchronize()
        times.append(time.perf_counter() - start)
        loaded = following
    cp.cuda.Device().synchronize()
    return 1e3 * float(np.median(times[WARMUP:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backends", nargs="+", default=["cpu", "metal", "cuda"])
    parser.add_argument("--repeats", type=int, default=21)
    options = parser.parse_args()
    buffer = ring_buffer()
    print(
        f"{platform.node()} {platform.machine()} {os.cpu_count()} threads, "
        f"{buffer.shape[1]} x {buffer.shape[2]} uint16 -> "
        f"{buffer.shape[1] // 2} x {buffer.shape[2] // 2} complex64, "
        f"median of {options.repeats}"
    )
    for name in options.backends:
        backend = Backend(name)
        try:
            kernels_of(backend)
        except ImportError as error:
            print(f"\n{name}: skipped ({error})")
            continue
        print(f"\n{name}")
        for stage, ms, note in bench(backend, buffer, options.repeats):
            print(f"  {stage:<30} {ms:8.2f} ms  {note}")


if __name__ == "__main__":
    main()
