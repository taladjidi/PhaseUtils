"""Time SLM.py's live functions at SLM resolution on numpy and one device.

    uv run python bench/slm.py [numpy|cupy|mlx] [threads]

phase_amplitude and phase_only (the kernels of shared_source/slm.h against
the same arithmetic in the backend's xp), and error_diffusion_dithering
(libphaseutils_cpu's rows in parallel, on one thread, numba's sequential scan
of before, and on a device with the copies to the host and back). Warm, synchronised, median of REPEATS, in ms.
"""

import math
import statistics
import sys
import time

import numba
import numpy as np

from PhaseUtils import SLM, kernels
from PhaseUtils.kernels import Backend, kernels_of

# SLM resolution: no SLM size in the repository, 1920 x 1200 (WUXGA) assumed
ROWS, COLS = 1200, 1920
REPEATS = 21
WARMUP = 3
SEED = 0
THETA, PITCH = 45, 8
DITHER_MAP = "floyd-steinberg"


def sync(backend: Backend, result) -> None:
    """Wait for a result of a backend's to be computed."""
    match backend:
        case Backend.CPU:
            return
        case Backend.CUDA:
            import cupy

            cupy.cuda.get_current_stream().synchronize()
        case Backend.METAL:
            import mlx.core as mx

            mx.eval(result)


def median_ms(backend: Backend, run, *args) -> float:
    """Median wall time of run(*args) in ms, warm and synchronised."""
    for _ in range(WARMUP):
        sync(backend, run(*args))
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        sync(backend, run(*args))
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


def phase_amplitude_xp(dev, amp, phase, grat, table, cal):
    """SLM.phase_amplitude's arithmetic in the backend's xp, op by op."""
    xp = dev.xp
    peak = xp.max(xp.where(xp.isnan(amp), -math.inf, amp))
    last = table.size - 1
    pos = xp.sqrt(1 - xp.clip(amp / (peak + SLM.AMP_NORM_EPS), 0, 1)) * last
    node = xp.minimum(dev.cast(pos, np.int32), last - 1)
    frac = pos - dev.cast(node, np.float32)
    x = table[node] + frac * (table[node + 1] - table[node])
    depth = 1 + x / math.pi
    arg = phase - math.pi * depth + SLM.TWO_PI * grat
    psi = depth * xp.remainder(arg, SLM.TWO_PI) / SLM.TWO_PI
    return dev.cast(xp.round(psi * cal), np.uint8)


def phase_only_xp(dev, phase, grat, cal):
    """SLM.phase_only's arithmetic in the backend's xp, op by op."""
    xp = dev.xp
    shown = xp.remainder(phase + SLM.TWO_PI * grat, SLM.TWO_PI) / SLM.TWO_PI
    return dev.cast(xp.floor(shown * cal), np.uint8)


@numba.njit(fastmath=True, cache=True, boundscheck=False)
def dithering_before(ni, diff_map):
    """error_diffusion_dithering of ee6429f: numba, sequential, in place."""
    for y in range(ni.shape[0]):
        for x in range(ni.shape[1]):
            old_pixel = ni[y, x]
            new_pixel = np.round(old_pixel)
            quantization_error = old_pixel - new_pixel
            ni[y, x] = new_pixel
            for dx, dy, diffusion_coeff0, diffusion_coeff1 in diff_map:
                xn, yn = x + dx, y + dy
                if (0 <= xn < ni.shape[1]) and (0 <= yn < ni.shape[0]):
                    ni[yn, xn] += (
                        quantization_error * diffusion_coeff0 / diffusion_coeff1
                    )
    return ni


def host_timings(amp, phase, image, threads: int) -> dict:
    """numpy's timings, libphaseutils_cpu on `threads` threads."""
    cpu = kernels_of(Backend.CPU)
    cpu.set_threads(threads)
    diff_map = SLM.DIFFUSION_MAPS[DITHER_MAP]
    found = {
        "phase_amplitude f64": median_ms(
            Backend.CPU, SLM.phase_amplitude, amp, phase, None, THETA, PITCH
        ),
        "phase_only f64": median_ms(
            Backend.CPU, SLM.phase_only, amp, phase, THETA, PITCH
        ),
        "dithering numba before f64": median_ms(
            Backend.CPU, lambda a: dithering_before(a.copy(), diff_map), image
        ),
    }
    for dtype in (np.float64, np.float32):
        name = np.dtype(dtype).name
        typed = image.astype(dtype)
        found[f"dithering C++ {threads} threads {name}"] = median_ms(
            Backend.CPU, SLM.error_diffusion_dithering, typed, diff_map
        )
        cpu.set_threads(1)
        found[f"dithering C++ 1 thread {name}"] = median_ms(
            Backend.CPU, SLM.error_diffusion_dithering, typed, diff_map
        )
        cpu.set_threads(threads)
    return found


def device_timings(backend: Backend, amp, phase, image) -> dict:
    """A device's timings on float32 inputs."""
    dev = kernels_of(backend)
    amp32, phase32 = (dev.from_host(a.astype(np.float32)) for a in (amp, phase))
    image32 = dev.from_host(image.astype(np.float32))
    grat = SLM.grating(ROWS, COLS, THETA, PITCH, backend=backend)
    table = SLM._inv_sinc_table(backend)
    cal = SLM.DEFAULT_CAL_VALUE
    diff_map = SLM.DIFFUSION_MAPS[DITHER_MAP]
    found = {
        "phase_amplitude kernel": median_ms(
            backend, SLM.phase_amplitude, amp32, phase32, None, THETA, PITCH
        ),
        "phase_amplitude xp": median_ms(
            backend, phase_amplitude_xp, dev, amp32, phase32, grat, table, cal
        ),
        "phase_only kernel": median_ms(
            backend, SLM.phase_only, amp32, phase32, THETA, PITCH
        ),
        "phase_only xp": median_ms(backend, phase_only_xp, dev, phase32, grat, cal),
        "dithering host C++ + copies f32": median_ms(
            backend, SLM.error_diffusion_dithering, image32, diff_map
        ),
    }
    if backend == Backend.METAL:
        import mlx.core as mx

        fused = mx.compile(lambda a, p, g: phase_amplitude_xp(dev, a, p, g, table, cal))
        found["phase_amplitude xp mx.compile"] = median_ms(
            backend, fused, amp32, phase32, grat
        )
    return found


def main() -> None:
    library = sys.argv[1] if len(sys.argv) > 1 else "numpy"
    backend = kernels.PACKAGES[library]
    rng = np.random.default_rng(SEED)
    amp = rng.random((ROWS, COLS))
    phase = 2 * np.pi * rng.random((ROWS, COLS))
    image = rng.random((ROWS, COLS))
    match backend:
        case Backend.CPU:
            threads = (
                int(sys.argv[2])
                if len(sys.argv) > 2
                else kernels_of(Backend.CPU).threads()
            )
            found = host_timings(amp, phase, image, threads)
        case _:
            found = device_timings(backend, amp, phase, image)
    print(f"{library} {ROWS}x{COLS}, median of {REPEATS} (ms)")
    for name, ms in found.items():
        print(f"  {name}: {ms:.3f}")


if __name__ == "__main__":
    main()
