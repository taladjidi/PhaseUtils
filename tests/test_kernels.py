"""The kernels scaffold, PhaseUtils/kernels: backends by array type, lazy imports."""

import subprocess
import sys

import numpy as np
import pytest

from PhaseUtils.kernels import Backend, backend_of, device, kernels_of

# Device libraries nothing may import before a device array comes.
DEVICE_LIBRARIES = ("cupy", "mlx")


class Sub(np.ndarray):
    """An ndarray subclass from outside numpy."""


def test_backend_of_names_the_array_s_library():
    """numpy and its subclasses are the CPU's; other types raise TypeError."""
    assert backend_of(np.zeros(2)) is Backend.CPU
    assert backend_of(np.zeros(2).view(Sub)) is Backend.CPU
    assert backend_of(np.ma.zeros(2)) is Backend.CPU
    with pytest.raises(TypeError, match="numpy, cupy or mlx"):
        backend_of([0.0, 1.0])


def test_backend_of_device_arrays():
    """MLX arrays are Metal's, cupy's CUDA's, where installed."""
    for library, backend in (("mlx.core", Backend.METAL), ("cupy", Backend.CUDA)):
        try:
            xp = __import__(library, fromlist=["array"])
        except ImportError:
            continue
        assert backend_of(xp.zeros(2)) is backend


def test_kernels_of_imports_the_backend_s_module():
    """kernels_of(CPU) is kernels/cpu.py, with the generic API."""
    cpu = kernels_of(Backend.CPU)
    assert cpu.__name__ == "PhaseUtils.kernels.cpu"
    assert cpu.xp is np
    for name in ("fft", "to_host", "from_host", "cast", "add_at", "bind", "check"):
        assert hasattr(cpu, name)
    np.testing.assert_array_equal(
        cpu.add_at(np.zeros(3), np.array([0, 2, 0]), 1.0), [2.0, 0.0, 1.0]
    )


def test_loading_imports_no_device_library():
    """Importing PhaseUtils and its vortex code loads neither cupy nor MLX."""
    code = (
        "import sys, PhaseUtils, PhaseUtils.vortices, PhaseUtils.kernels.classify\n"
        f"print(sorted(set({DEVICE_LIBRARIES!r}) & {{m.split('.')[0] for m in sys.modules}}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_sources_are_cached_per_dialect():
    """device.source gives one string per header and dialect, its words defined."""
    assert device.source("classify", "Metal") is device.source("classify", "Metal")
    assert "#define PHASEUTILS_CUDA 1" in device.source("classify", "CUDA")


def test_metal_launch_refuses_float64_and_mixed_inits():
    """Metal has no float64 inputs, and one init for all outputs that have one."""
    mx = pytest.importorskip("mlx.core")
    metal = kernels_of(Backend.METAL)
    header = device.source("classify", metal.DIALECT)
    with pytest.raises(TypeError, match="float64"):
        metal.launch(
            "cells_one",
            header,
            1,
            {"pos": mx.zeros(2, dtype=mx.float64, stream=mx.cpu)},
            {},
        )
    outputs = {
        "first": device.Output((1,), np.int32, 0),
        "last": device.Output((1,), np.int32, 1),
    }
    with pytest.raises(ValueError):
        metal.launch("bounds_one", header, 1, {}, outputs)


COPY_HEADER = "{define}DEVICE void copy_one(int i, GLOBAL const int *src, GLOBAL int *dst) {{ dst[i] = src[i]; }}\n"


def device_arrays(backend: Backend):
    """Return the strided int32 input of a backend, or skip."""
    if backend is Backend.CUDA:
        cp = pytest.importorskip("cupy")
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError:
            count = 0
        if count == 0:
            pytest.skip("no CUDA device")
        return cp.arange(40, dtype=cp.int32).reshape(5, 8)[:, ::2]
    mx = pytest.importorskip("mlx.core")
    return mx.arange(40, dtype=mx.int32).reshape(5, 8)[:, ::2]


@pytest.mark.parametrize("backend", [Backend.CUDA, Backend.METAL])
def test_launch_reads_strided_inputs_in_logical_order(backend):
    """A slice is read as its logical array, not as its memory."""
    strided = device_arrays(backend)
    module = kernels_of(backend)
    words = device.DIALECTS[module.DIALECT]
    define = "".join(f"#define {word} {value}\n" for word, value in words.items())
    header = COPY_HEADER.format(define=define)
    (out,) = module.launch(
        "copy_one",
        header,
        20,
        {"src": strided},
        {"dst": device.Output((20,), np.int32)},
    )
    expected = np.arange(40, dtype=np.int32).reshape(5, 8)[:, ::2]
    np.testing.assert_array_equal(module.to_host(out).reshape(5, 4), expected)
