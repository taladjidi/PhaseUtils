"""Shared fixtures."""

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
