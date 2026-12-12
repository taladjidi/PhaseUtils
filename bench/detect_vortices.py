"""Time detect_vortices, and detect + classify, on a synthetic live frame.

python bench/detect_vortices.py [numpy|mlx|cupy ...]: warm medians of REPEATS
synchronised runs after WARMUP s of untimed ones, in ms. The frame is a uint16
interferogram |1 + E e^{i k.r}|^2 of a speckle E (complex noise low-passed by
exp(-(k SPECKLE)^2), seed 0) on a carrier at the rfft2 spectrum's (Ny // 4, Nx
// 4); the live path's field is im_osc_fast_t's, decimated to (1080, 1920)
complex64, the full one im_osc_fast's, (2160, 3840).
"""

import functools
import platform
import statistics
import sys
import time

import numpy as np

from PhaseUtils import contrast
from PhaseUtils.kernels import PACKAGES, kernels_of
from PhaseUtils.vortices import classify_vortices, detect_vortices

REPEATS = 21
# Seconds of untimed runs first: a GPU idle a moment runs its clock down.
WARMUP = 1.0
FRAME = (2160, 3840)
SPECKLE = 24  # px, a speckle grain: tens of thousands of vortices a frame
FULL_SCALE = 65535  # uint16
FLOORS = (0.0, 0.1)


def frame(shape):
    """Return the uint16 interferogram."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.fftfreq(shape[1])[None, :]
    E = np.fft.ifft2(np.fft.fft2(noise) * np.exp(-((ky**2 + kx**2) * SPECKLE**2)))
    E /= np.sqrt(np.mean(np.abs(E) ** 2))
    y, x = np.indices(shape)
    intensity = np.abs(1 + 0.5 * E * np.exp(2j * np.pi * (y / 4 + x / 4))) ** 2
    return np.round(intensity / intensity.max() * FULL_SCALE).astype(np.uint16)


def synchronise(backend):
    """Return a function that waits for the backend's queued work."""
    match backend:
        case "mlx":
            import mlx.core as mx

            return lambda result: mx.eval(*result)
        case "cupy":
            import cupy as cp

            return lambda result: cp.cuda.Device().synchronize()
        case _:
            return lambda result: None


def detect_and_classify(A, floor):
    """Return the classes of A's vortices."""
    found = detect_vortices(A, floor=floor)
    return classify_vortices(found.positions, found.charges)


def median_ms(f, wait):
    """Return f's warm median time, in ms, its work waited for."""
    stop = time.perf_counter() + WARMUP
    while time.perf_counter() < stop:
        wait(f())
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        wait(f())
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def main(backends):
    image = frame(FRAME)
    fields = {
        "decimated": contrast.im_osc_fast_t(image),
        "full": contrast.im_osc_fast(image),
    }
    print(f"# {platform.machine()} {platform.processor()}, REPEATS {REPEATS}")
    for backend in backends:
        dev = kernels_of(PACKAGES[backend])
        wait = synchronise(backend)
        if backend == "numpy":
            print(f"# numpy: libphaseutils_cpu, {dev.threads()} threads")
        for name, field in fields.items():
            A = dev.from_host(np.ascontiguousarray(field, dtype=np.complex64))
            for floor in FLOORS:
                n = len(detect_vortices(A, floor=floor).charges)
                detect = median_ms(
                    functools.partial(detect_vortices, A, floor=floor), wait
                )
                total = median_ms(
                    functools.partial(detect_and_classify, A, floor), wait
                )
                print(
                    f"{backend:5s} {name:9s} {A.shape[0]}x{A.shape[1]} complex64 "
                    f"floor {floor}: {n} vortices, detect {detect:.2f} ms, "
                    f"detect + classify {total:.2f} ms"
                )


if __name__ == "__main__":
    main(sys.argv[1:] or ["numpy"])
