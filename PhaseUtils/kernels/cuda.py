"""The cupy backend: kernels compiled at run time with ``cupy.RawKernel``.

Imported only when a cupy array comes in (kernels/__init__.py has the API).
"""

import functools

import cupy as cp
import cupyx
import cupyx.scipy.fft
import numpy as np

from . import device

xp = cp
fft = cupyx.scipy.fft
DIALECT = "CUDA"
# Positions and distances on the device.
REAL = np.dtype(np.float64)
# Threads of a block.
GROUP = 256
# The C type of each dtype a kernel takes: complex as CUDA's float2 and
# double2, of the same layout (cupy's arrays are 256-byte aligned).
DTYPES = {
    np.dtype(np.bool_): "bool",
    np.dtype(np.int8): "signed char",
    np.dtype(np.uint8): "unsigned char",
    np.dtype(np.int16): "short",
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.int32): "int",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int64): "long long",
    np.dtype(np.float32): "float",
    np.dtype(np.float64): "double",
    np.dtype(np.complex64): "float2",
    np.dtype(np.complex128): "double2",
}


def to_host(A: cp.ndarray) -> np.ndarray:
    """Return A copied to the host."""
    return cp.asnumpy(A)


def from_host(a: np.ndarray) -> cp.ndarray:
    """Return a copied to the current device."""
    return cp.asarray(a)


def cast(A: cp.ndarray, dtype) -> cp.ndarray:
    """Return A as dtype, A itself if it is already."""
    return A.astype(dtype, copy=False)


def add_at(A: cp.ndarray, index: cp.ndarray, values) -> cp.ndarray:
    """Return A with values added in at index, repeated indices summed."""
    cp.add.at(A, index, values)
    return A


def c_type(dtype) -> str:
    """Return the C type of a dtype a kernel takes.

    Raises:
        TypeError: For a dtype not in DTYPES.
    """
    name = DTYPES.get(np.dtype(dtype))
    if name is None:
        raise TypeError(f"CUDA kernels take {sorted(map(str, DTYPES))}, not {dtype}")
    else:
        return name


@functools.cache
def wrapper(function: str, header: str, params: tuple[str, ...]) -> str:
    """Return the source of the ``__global__`` kernel that calls function.

    Args:
        function (str): The device function, ``function(i, args...)``.
        header (str): The source defining it.
        params (tuple): The arguments' declarations, ``"const int *pos"`` ...

    Returns:
        str: The header and ``<function>_kernel(params..., count)``, which
            calls function for each index i < count.
    """
    call = ", ".join(param.rsplit("*", 1)[1] for param in params)
    return (
        f'{header}\nextern "C" __global__ void {function}_kernel('
        f"{', '.join(params)}, long long count) {{ long long i = "
        f"(long long)blockIdx.x * blockDim.x + threadIdx.x; "
        f"if (i < count) {{ {function}((int)i, {call}); }} }}\n"
    )


@functools.cache
def kernel(name: str, source: str, device_id: int) -> cp.RawKernel:
    """Return the kernel ``name`` of source, compiled once per source and device."""
    return cp.RawKernel(source, name)


def launch(
    function: str,
    header: str,
    shape: int | tuple[int, ...],
    inputs: dict,
    outputs: dict[str, device.Output],
) -> list[cp.ndarray]:
    """Run ``function(i, inputs..., outputs...)`` of header for each flat index i.

    Args:
        function (str): A device function of the header.
        header (str): The source defining it (device.source).
        shape (int | tuple): The launch's shape; i runs over its C-order
            flat indices, fewer than 2^31.
        inputs (dict): Name to cupy array of a dtype of DTYPES; made
            C-contiguous (a copy only if it is not).
        outputs (dict): Name to device.Output: each its own init; atomic
            changes nothing, CUDA's atomics taking plain pointers.

    Returns:
        list: The outputs.
    """
    inputs = {name: cp.ascontiguousarray(A) for name, A in inputs.items()}
    params = tuple(
        [f"const {c_type(A.dtype)} *{name}" for name, A in inputs.items()]
        + [f"{c_type(out.dtype)} *{name}" for name, out in outputs.items()]
    )
    source = wrapper(function, header, params)
    compiled = kernel(f"{function}_kernel", source, cp.cuda.Device().id)
    made = [
        cp.empty(out.shape, out.dtype)
        if out.init is None
        else cp.full(out.shape, out.init, out.dtype)
        for out in outputs.values()
    ]
    count = device.threads(shape)
    if count > 0:
        blocks = ((count + GROUP - 1) // GROUP,)
        compiled(blocks, (GROUP,), (*inputs.values(), *made, np.int64(count)))
    return made
