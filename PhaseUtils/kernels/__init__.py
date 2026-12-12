"""Kernels of PhaseUtils, one module per backend, chosen by the array's type.

The scaffold a feature builds on:

* ``backend_of(A)`` names where an array lives (``Backend``), a subclass's
  by its base; ``kernels_of(backend)`` imports that backend's module on
  first use. Nothing else here, nor in ``device.py``, imports a device
  library.
* Every backend module (``cpu``: numpy and libphaseutils_cpu; ``cuda``:
  cupy, kernels compiled by NVRTC; ``metal``: MLX, kernels compiled by
  ``mx.fast.metal_kernel``) has ``xp`` (its array namespace), ``fft``,
  ``to_host(A)``, ``from_host(a)``, ``cast(A, dtype)`` (MLX casts float64 on
  its CPU stream) and ``add_at(A, index, values)`` (A with values summed in
  at index, repeats summed; numpy and cupy update A in place, so pass an
  array of the caller's own).
* The device ones (``cuda``, ``metal``) also have ``DIALECT``, ``REAL`` (the
  float type their shared sources compute in: float64 on CUDA, float32 on
  Metal), ``DTYPES`` (the dtypes ``launch`` takes, with their device type
  names) and ``launch(function, header, shape, inputs, outputs)``: it runs
  the shared device function ``function(i, inputs..., outputs...)`` of
  header once per flat C-order index i of shape, outputs being
  ``device.Output`` (shape, dtype, init, atomic). ``device.source(name,
  dialect)`` gives a header of ``shared_source/`` in a dialect.
* ``cpu.bind(name, *argtypes)`` types a function of libphaseutils_cpu and
  ``cpu.check(status, name)`` raises on its statuses.

A feature is a module of its own here (``classify.py``, ``vortices.py``): it
takes the caller's arrays, runs ``kernels_of(backend_of(A))``'s functions and
gives back arrays of the same backend, so that adding one edits no backend
module.
"""

import enum
import importlib
from types import ModuleType


class Backend(enum.Enum):
    """Where an array lives, named as its kernels' module."""

    CPU = "cpu"
    CUDA = "cuda"
    METAL = "metal"


# Each array library's backend, by the top-level package of its array type.
PACKAGES = {"numpy": Backend.CPU, "cupy": Backend.CUDA, "mlx": Backend.METAL}


def find_backend(A) -> Backend | None:
    """Return the backend of A's type, or of its nearest base that has one, or None."""
    for base in type(A).__mro__:
        backend = PACKAGES.get(base.__module__.split(".")[0])
        if backend is not None:
            return backend
    return None


def backend_of(A) -> Backend:
    """Return the backend of an array.

    Args:
        A (Any): A numpy, cupy or MLX array, or an instance of a subclass.

    Returns:
        Backend: CPU for numpy, CUDA for cupy, METAL for MLX.

    Raises:
        TypeError: For any other type.
    """
    backend = find_backend(A)
    if backend is None:
        raise TypeError(
            f"PhaseUtils takes numpy, cupy or mlx arrays, not {type(A).__module__}."
            f"{type(A).__name__}"
        )
    else:
        return backend


def kernels_of(backend: Backend) -> ModuleType:
    """Return a backend's kernels module, imported on first use."""
    return importlib.import_module(f"{__name__}.{backend.value}")
