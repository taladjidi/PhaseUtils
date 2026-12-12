"""Time PhaseUtils.velocity's functions on the live path's decimated field.

The field is a 1080 x 1920 complex64 speckle (im_osc_fast_t of a 2160 x 3840
frame halves each axis) whose spectrum fills a disk of SPECKLE_K rad per
pixel: about 22k vortices. Each function runs warm (WARMUP calls first),
synchronised (cupy's device, mx.eval), and the median of REPEATS is printed
in ms.

    uv run python bench/velocity.py numpy|cupy|mlx [--module path] [--threads n]

--module loads another velocity.py (e.g. the numpy-only one of an earlier
commit) in place of PhaseUtils.velocity; numpy only. --threads sets
libphaseutils_cpu's and scipy.fft's threads.
"""

import argparse
import importlib.util
import statistics
import sys
import time

import numpy as np

SHAPE = (1080, 1920)  # points, the decimated field of a 2160 x 3840 frame
SPECKLE_K = 0.52  # rad per pixel: a disk spectrum of <k^2> / (4 pi) ~ 22k vortices
SEED = 0
WARMUP = 2
REPEATS = 11
# Bessel sums: this many wavenumbers (the reduction's cost is linear in them)
BESSEL_K = 16
# The Bessel sums of the numpy-only module take seconds a call: fewer repeats
SLOW_REPEATS = 3
SLOW_MS = 1000.0
VORTICES_K = 4  # neighbours of ck


def speckle(shape: tuple, k_max: float, seed: int) -> np.ndarray:
    """Return a complex64 speckle whose spectrum is uniform in |k| < k_max (rad/px)."""
    rng = np.random.default_rng(seed)
    ky = 2 * np.pi * np.fft.fftfreq(shape[0])[:, None]
    kx = 2 * np.pi * np.fft.fftfreq(shape[1])[None, :]
    spectrum = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    spectrum[kx**2 + ky**2 > k_max**2] = 0
    field = np.fft.ifft2(spectrum)
    return (field / np.sqrt(np.mean(np.abs(field) ** 2))).astype(np.complex64)


def windings(field: np.ndarray) -> np.ndarray:
    """Return the (x, y, charge) of each plaquette the field winds about 0 on."""
    phase = np.angle(field)
    steps = [
        np.angle(np.exp(1j * (b - a)))
        for a, b in (
            (phase[:-1, :-1], phase[:-1, 1:]),
            (phase[:-1, 1:], phase[1:, 1:]),
            (phase[1:, 1:], phase[1:, :-1]),
            (phase[1:, :-1], phase[:-1, :-1]),
        )
    ]
    charge = np.rint(sum(steps) / (2 * np.pi))
    y, x = np.nonzero(charge)
    return np.stack([x + 0.5, y + 0.5, charge[y, x]], axis=1)


def load(path: str | None):
    """Return PhaseUtils.velocity, or the velocity.py at path."""
    if path is None:
        from PhaseUtils import velocity

        return velocity
    spec = importlib.util.spec_from_file_location("velocity_under_test", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{path} is not a python module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def backend(name: str):
    """Return (upload, synchronise) for an array library."""
    match name:
        case "numpy":
            return (lambda a: a), (lambda out: None)
        case "cupy":
            import cupy as cp

            return cp.asarray, (lambda out: cp.cuda.Device().synchronize())
        case "mlx":
            import mlx.core as mx

            return mx.array, (lambda out: mx.eval(out))
        case _:
            raise SystemExit(f"no backend {name}")


def timed(call, sync, repeats: int) -> float:
    """Return the median wall time of call() in ms, warm and synchronised."""
    for _ in range(WARMUP):
        sync(call())
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        sync(call())
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times)


def cases(V, field, vortices, upload) -> dict:
    """Return each timed call, its inputs uploaded once."""
    f = upload(field)
    phase = upload(np.angle(field))
    _, v_inc, v_comp = V.helmholtz_decomp(f)
    density = upload((np.abs(field) ** 2).astype(np.float32))
    y, x = np.indices(SHAPE)
    obstacle = upload(
        np.exp(-((x - SHAPE[1] / 2) ** 2 + (y - SHAPE[0] / 2) ** 2) / 50.0**2).astype(
            np.float32
        )
    )
    corr = V.auto_correlate(v_inc[0])
    k = np.linspace(0.05, 3.0, BESSEL_K)
    return {
        "velocity(field)": lambda: V.velocity(f),
        "velocity(phase)": lambda: V.velocity(phase),
        "helmholtz_decomp": lambda: V.helmholtz_decomp(f),
        "velocity + helmholtz_decomp": lambda: (V.velocity(f), V.helmholtz_decomp(f)),
        "energy": lambda: V.energy(v_comp, v_inc),
        "energy_spectrum": lambda: V.energy_spectrum(v_comp, v_inc),
        "az_avg": lambda: V.az_avg(density, (SHAPE[1] / 2, SHAPE[0] / 2)),
        "drag_force": lambda: V.drag_force(density, obstacle),
        "auto_correlate": lambda: V.auto_correlate(v_inc[0]),
        "cross_correlate": lambda: V.cross_correlate(v_inc[0], v_inc[1]),
        f"bessel_reduce ({BESSEL_K} k)": lambda: V.bessel_reduce(k, corr, 1.0),
        f"ck ({len(vortices)} vortices, k={VORTICES_K})": lambda: V.ck(
            vortices, VORTICES_K
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["numpy", "cupy", "mlx"])
    parser.add_argument("--module")
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    V = load(args.module)
    if args.threads is not None:
        from PhaseUtils.kernels import cpu

        cpu.set_threads(args.threads)
        V.FFT_WORKERS = args.threads
    upload, sync = backend(args.backend)
    field = speckle(SHAPE, SPECKLE_K, SEED)
    vortices = windings(field).astype(np.float32)
    print(f"# {args.backend}, {SHAPE} complex64 speckle, {len(vortices)} vortices")
    print(f"# python {sys.version.split()[0]}, numpy {np.__version__}")
    for name, call in cases(V, field, vortices, upload).items():
        try:
            first = timed(call, sync, 1)
        except TypeError as error:  # the numpy-only module takes no field
            print(f"{name:40s} raises TypeError: {str(error)[:40]}")
            continue
        repeats = SLOW_REPEATS if first > SLOW_MS else REPEATS
        print(
            f"{name:40s} {timed(call, sync, repeats):10.3f} ms  (median of {repeats})",
            flush=True,
        )


if __name__ == "__main__":
    main()
