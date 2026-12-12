"""The MLX backend: kernels compiled at run time with ``mx.fast.metal_kernel``.

Metal has no float64: kernels compute in float32 (REAL), and ``launch``
refuses float64 and complex128 arrays, which MLX holds on its CPU only; cast
them first. Imported only when an MLX array comes in (kernels/__init__.py has
the API).
"""

import functools

import mlx.core as mx
import numpy as np

from . import device

xp = mx
fft = mx.fft
DIALECT = "Metal"
# Positions and distances on the device.
REAL = np.dtype(np.float32)
# Threads of a threadgroup.
GROUP = 256
# The MLX dtype of each dtype a kernel takes.
DTYPES: dict[np.dtype, mx.Dtype] = {
    np.dtype(np.bool_): mx.bool_,
    np.dtype(np.int8): mx.int8,
    np.dtype(np.uint8): mx.uint8,
    np.dtype(np.int16): mx.int16,
    np.dtype(np.uint16): mx.uint16,
    np.dtype(np.int32): mx.int32,
    np.dtype(np.uint32): mx.uint32,
    np.dtype(np.int64): mx.int64,
    np.dtype(np.float32): mx.float32,
    np.dtype(np.complex64): mx.complex64,
}
# The dtypes MLX's GPU scatter does not take (measured, mlx 0.32.5).
WIDE = {mx.int64, mx.uint64, mx.float64}
# MLX passes an input of fewer elements as ``constant``, not ``device``,
# memory (measured, mlx 0.32.5): launch pads such inputs to this many, so that
# the shared device functions take device pointers only.
CONSTANT_BELOW = 8


def to_host(A: mx.array) -> np.ndarray:
    """Return A as a numpy array (on Apple silicon the memory is shared)."""
    return np.asarray(A)


def from_host(a: np.ndarray) -> mx.array:
    """Return a as an MLX array; float64 stays float64 (MLX computes it on the CPU)."""
    return mx.array(a)


def cast(A: mx.array, dtype) -> mx.array:
    """Return A as dtype (float32, float64 ...), on the CPU stream if either is float64."""
    target = mx.float64 if np.dtype(dtype) == np.float64 else DTYPES[np.dtype(dtype)]
    stream = mx.cpu if mx.float64 in (A.dtype, target) else mx.gpu
    return A.astype(target, stream=stream)


def add_at(A: mx.array, index: mx.array, values) -> mx.array:
    """Return A with values added in at index, repeated indices summed.

    64-bit sums run on the CPU stream: MLX's GPU scatter has no 64-bit types.
    """
    wide = {A.dtype, getattr(values, "dtype", A.dtype)} & WIDE
    with mx.stream(mx.cpu if wide else mx.gpu):
        return A.at[index].add(values)


def mlx_dtype(dtype) -> mx.Dtype:
    """Return the MLX dtype of a dtype a kernel takes.

    Raises:
        TypeError: For a dtype not in DTYPES: float64 and complex128 among them.
    """
    found = DTYPES.get(np.dtype(dtype))
    if found is None:
        raise TypeError(
            f"Metal kernels take {sorted(map(str, DTYPES))}, not {dtype}: Metal "
            "has no float64, cast to float32 (complex64) first"
        )
    else:
        return found


def padded(A: mx.array) -> mx.array:
    """Return A, flat and padded with zeros to CONSTANT_BELOW elements if shorter."""
    if A.size < CONSTANT_BELOW:
        return mx.concatenate(
            [A.reshape(-1), mx.zeros(CONSTANT_BELOW - A.size, A.dtype)]
        )
    else:
        return A


@functools.cache
def kernel(
    name: str,
    inputs: tuple[str, ...],
    outputs: tuple[str, ...],
    body: str,
    header: str,
    atomic: bool,
):
    """Return the compiled kernel, once per name, arguments, source and atomicity.

    MLX instantiates it per argument dtype and device itself.
    """
    return mx.fast.metal_kernel(
        name=name,
        input_names=list(inputs),
        output_names=list(outputs),
        source=body,
        header=header,
        atomic_outputs=atomic,
    )


def launch(
    function: str,
    header: str,
    shape: int | tuple[int, ...],
    inputs: dict,
    outputs: dict[str, device.Output],
) -> list[mx.array]:
    """Run ``function(i, inputs..., outputs...)`` of header for each flat index i.

    Args:
        function (str): A device function of the header.
        header (str): The source defining it (device.source).
        shape (int | tuple): The launch's shape; i runs over its C-order
            flat indices, fewer than 2^32.
        inputs (dict): Name to MLX array, of a dtype of DTYPES.
        outputs (dict): Name to device.Output. MLX takes one initial value
            and one atomicity a launch: outputs with no init get the others'.

    Returns:
        list: The outputs.

    Raises:
        ValueError: If outputs have different inits or atomicities.
        TypeError: If an array's dtype is not in DTYPES.
    """
    inits = {out.init for out in outputs.values() if out.init is not None}
    atomic = {out.atomic for out in outputs.values()}
    if len(inits) > 1 or len(atomic) > 1:
        raise ValueError(
            f"MLX takes one init and one atomicity a launch, not {inits} and {atomic}"
        )
    for name, A in inputs.items():
        if A.dtype not in DTYPES.values():
            raise TypeError(f"Metal kernels take no {A.dtype} input ({name}): cast it")
    count = device.threads(shape)
    dtypes = [mlx_dtype(out.dtype) for out in outputs.values()]
    init = next(iter(inits), None)
    if count == 0:
        return [
            mx.full(out.shape, init or 0, dtype)
            for out, dtype in zip(outputs.values(), dtypes, strict=True)
        ]
    body = f"{function}(thread_position_in_grid.x, {', '.join([*inputs, *outputs])});"
    compiled = kernel(
        function, tuple(inputs), tuple(outputs), body, header, atomic == {True}
    )
    return compiled(
        inputs=[padded(A) for A in inputs.values()],
        output_shapes=[out.shape for out in outputs.values()],
        output_dtypes=dtypes,
        grid=(count, 1, 1),
        threadgroup=(GROUP, 1, 1),
        init_value=init,
    )
