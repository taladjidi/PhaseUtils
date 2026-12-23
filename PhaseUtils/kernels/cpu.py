"""The numpy backend: libphaseutils_cpu (native/cpu), typed for ctypes.

Its kernels run on the library's own thread pool; ctypes releases the GIL for
the call. A feature binds its functions with ``bind`` and checks their
statuses with ``check`` (kernels/__init__.py has the API). The library is
loaded on first use, not on import.
"""

import ctypes
import functools
from collections.abc import Callable

import numpy as np
import scipy.fft

from .. import _native

xp = np
fft = scipy.fft


@functools.cache
def library() -> ctypes.CDLL:
    """Return libphaseutils_cpu, loaded (and its ABI checked) on the first call."""
    lib = _native.load_library("cpu")
    lib.phaseutils_cpu_threads.argtypes = ()
    lib.phaseutils_cpu_threads.restype = ctypes.c_int
    lib.phaseutils_cpu_set_threads.argtypes = (ctypes.c_int,)
    lib.phaseutils_cpu_set_threads.restype = ctypes.c_int
    return lib


# What each status of include/phaseutils_cpu.h means.
_NATIVE_STATUS = {
    -1: "the thread pool could not start",
    -2: "a null array or a bad size",
    -3: "an allocation failed",
}


def bind(name: str, *argtypes) -> Callable:
    """Return the library's function ``name``, typed for ctypes, returning a status."""
    # indexing gives each caller its own function object: getattr's is shared, and
    # retyping it while another thread converts its arguments crashes
    function = library()[name]
    function.argtypes = argtypes
    function.restype = ctypes.c_int
    return function


def to_host(A: np.ndarray) -> np.ndarray:
    """Return A: numpy arrays are on the host."""
    return A


def from_host(a: np.ndarray) -> np.ndarray:
    """Return a: numpy arrays are on the host."""
    return a


def cast(A: np.ndarray, dtype) -> np.ndarray:
    """Return A as dtype, A itself if it is already."""
    return A.astype(dtype, copy=False)


def add_at(A: np.ndarray, index: np.ndarray, values) -> np.ndarray:
    """Return A with values added in at index, repeated indices summed."""
    np.add.at(A, index, values)
    return A


def check(status: int, name: str) -> None:
    """Raise if a native kernel did not run."""
    if status != 0:
        reason = _NATIVE_STATUS.get(status, "an unknown status")
        raise RuntimeError(f"{name}: libphaseutils_cpu returned {status}, {reason}")
    else:
        return


def threads() -> int:
    """Return the threads the kernels run on, the caller's included."""
    return int(library().phaseutils_cpu_threads())


def set_threads(count: int) -> None:
    """Run the kernels on ``count`` threads, the caller's included.

    Raises:
        ValueError: If ``count`` is under 1.
    """
    if library().phaseutils_cpu_set_threads(count) != 0:
        raise ValueError(f"libphaseutils_cpu runs on 1 thread at least, not {count}")
    else:
        return
