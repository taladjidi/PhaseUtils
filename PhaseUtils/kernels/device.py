"""What the device backends share: the dialects of the shared sources, outputs.

A header of ``shared_source/`` is written once for CUDA and Metal against the
words of DIALECTS, defined before it by ``source``: DEVICE (a device
function's qualifiers), GLOBAL (a pointer to device memory), PRIVATE (a
pointer to a thread's memory), REAL (the backend's REAL as a type), REAL_INF
(its infinity) and PHASEUTILS_CUDA or PHASEUTILS_METAL. A feature's own words
go in its header. Nothing here imports a device library.
"""

import functools
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import DTypeLike

SOURCES = Path(__file__).parent / "shared_source"
DIALECTS = {
    "CUDA": {
        "PHASEUTILS_CUDA": "1",
        "DEVICE": "__device__ static inline",
        "GLOBAL": "",
        "PRIVATE": "",
        "REAL": "double",
        # NVRTC has no INFINITY.
        "REAL_INF": "__longlong_as_double(0x7FF0000000000000LL)",
    },
    "Metal": {
        "PHASEUTILS_METAL": "1",
        "DEVICE": "static inline",
        "GLOBAL": "device",
        "PRIVATE": "thread",
        "REAL": "float",
        "REAL_INF": "INFINITY",
    },
}


class Output(NamedTuple):
    """An output of ``launch``: its shape and numpy dtype, every element's
    initial value (None: uninitialised), and whether the device function takes
    it as atomic (Metal's ``device atomic<T> *``; CUDA's atomics take plain
    pointers)."""

    shape: tuple[int, ...]
    dtype: DTypeLike
    init: int | float | None = None
    atomic: bool = False


@functools.cache
def source(name: str, dialect: str) -> str:
    """Return ``shared_source/<name>.h`` in a dialect, read once.

    Args:
        name (str): The header's name, ``"classify"`` ...
        dialect (str): ``"CUDA"`` or ``"Metal"``, a key of DIALECTS.

    Returns:
        str: The source to compile.
    """
    words = DIALECTS[dialect]
    defines = "".join(f"#define {word} {value}\n" for word, value in words.items())
    return defines + (SOURCES / f"{name}.h").read_text()


def threads(shape: int | tuple[int, ...]) -> int:
    """Return the flat index count of a launch's shape."""
    return int(np.prod(shape, dtype=np.int64))
