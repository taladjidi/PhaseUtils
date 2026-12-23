"""Shared fixtures."""

import numpy as np
import pytest

BACKENDS = ["numpy", "mlx", "cupy"]


def cupy_has_device() -> bool:
    cp = pytest.importorskip("cupy")
    return cp.cuda.runtime.getDeviceCount() > 0


@pytest.fixture(params=BACKENDS)
def backend(request):
    """The array library under test, skipped where it is not installed."""
    match request.param:
        case "numpy":
            pass
        case "mlx":
            pytest.importorskip("mlx.core")
        case _:
            if not cupy_has_device():
                pytest.skip("no CUDA device")
    return request.param


# The backend fixture's names, as kernels.Backend.
BACKEND_OF = {"numpy": "cpu", "mlx": "metal", "cupy": "cuda"}


def on_backend(name: str, a):
    """Return the numpy array a on the backend fixture's library `name`."""
    from PhaseUtils.kernels import Backend, kernels_of

    return kernels_of(Backend(BACKEND_OF[name])).from_host(np.ascontiguousarray(a))


def host(A):
    """Return a numpy, cupy or MLX array as numpy."""
    from PhaseUtils.kernels import find_backend, kernels_of

    backend = find_backend(A)
    assert backend is not None, f"not an array of a known library: {type(A)}"
    return kernels_of(backend).to_host(A)
