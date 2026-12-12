"""Moving test arrays between numpy and the backend under test."""

import numpy as np

# relative error of a float32 sum (MLX accumulates in float32), per backend:
# float64 sums on numpy and cupy
SUM_TOLERANCE = {"numpy": 1e-12, "cupy": 1e-12, "mlx": 1e-5}


def on(a, backend: str):
    """Return a numpy array on the backend (float32 / complex64 on MLX)."""
    a = np.asarray(a)
    match backend:
        case "numpy":
            return a
        case "mlx":
            import mlx.core as mx

            narrow = {"f": np.float32, "c": np.complex64}.get(a.dtype.kind, a.dtype)
            return mx.array(a.astype(narrow))
        case _:
            import cupy as cp

            return cp.asarray(a)


def host(a) -> np.ndarray:
    """Return an array of any backend as a numpy array."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def library(a) -> str:
    """Return the top module of an array's type: numpy, cupy or mlx."""
    return type(a).__module__.split(".")[0]
