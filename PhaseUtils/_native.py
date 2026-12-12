"""Load the native libraries built from ``native/``, through ctypes.

Each library exports a plain C ABI and ``int phaseutils_<name>_abi_version(void)``,
which is checked against :data:`ABI_VERSIONS` on load, so that a library left
over from an older build is refused rather than called with the wrong
arguments (NLSE 2c34fb64 NLSE/_native.py).
"""

import ctypes
import functools
import importlib
import os
import sys
from pathlib import Path

# The ABI each library must report, as #define PHASEUTILS_<NAME>_ABI_VERSION in
# native/<name>/include/phaseutils_<name>.h. Raised together with the header.
ABI_VERSIONS = {"cpu": 4}
# Searched instead of the package when set: a build of one's own.
LIB_DIR_ENV = "PHASEUTILS_NATIVE_LIB_DIR"
# Where CMake installs the libraries in the package (PHASEUTILS_LIB_INSTALL_DIR
# in native/CMakeLists.txt).
LIB_SUBDIR = "_lib"
# The package whose __path__ is searched: wheel.packages in pyproject.toml.
PACKAGE = "PhaseUtils"
# CMake's CMAKE_SHARED_LIBRARY_SUFFIX on the two supported systems.
LIB_SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
# How to build the libraries.
BUILD_HINT = (
    "Build it from the source tree with `uv sync` (or `pip install .`), "
    "which needs a C++20 compiler and CMake; or build it alone with "
    "`cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release && "
    "cmake --build build/native && cmake --install build/native --prefix .` "
    f"and point {LIB_DIR_ENV} at the PhaseUtils/_lib it writes."
)


def library_filename(name: str) -> str:
    """Return the file name CMake gives the library of backend ``name``.

    Args:
        name (str): Backend, a key of :data:`ABI_VERSIONS`.

    Returns:
        str: For example ``libphaseutils_cpu.dylib`` on macOS.
    """
    return f"libphaseutils_{name}{LIB_SUFFIX}"


def _override_dir() -> str:
    """Return ``$PHASEUTILS_NATIVE_LIB_DIR``, or ``""`` when unset or empty."""
    return os.environ.get(LIB_DIR_ENV, "")


def search_dirs() -> list[Path]:
    """Return the directories searched for a library, in order.

    Returns:
        list of Path: ``$PHASEUTILS_NATIVE_LIB_DIR`` alone when it is set and
            not empty. Otherwise ``_lib`` under every directory the package is
            imported from: an editable install has two, the source tree and
            the tree CMake installed into.
    """
    override = _override_dir()
    if override:
        return [Path(override)]
    package = importlib.import_module(PACKAGE)
    return [Path(entry) / LIB_SUBDIR for entry in package.__path__]


def _missing_hint() -> str:
    """Return what to do about a library that is not where it was looked for."""
    override = _override_dir()
    if override:
        return (
            f"{LIB_DIR_ENV} is set to {override!r}, the only directory searched: "
            "unset it to use the package's own library, or point it at a "
            "directory that holds the library."
        )
    return BUILD_HINT


def find_library(filename: str, dirs: list[Path]) -> Path:
    """Return the first ``dirs / filename`` that exists.

    Args:
        filename (str): File name of the library.
        dirs (list of Path): Directories to look in, in order.

    Returns:
        Path: The library found.

    Raises:
        FileNotFoundError: If no directory has it; the message says what to do.
    """
    for directory in dirs:
        path = directory / filename
        if path.is_file():
            return path
    searched = ", ".join(str(directory) for directory in dirs)
    raise FileNotFoundError(
        f"PhaseUtils' native library {filename} is not in {searched}. {_missing_hint()}"
    )


def _open_library(path: Path) -> ctypes.CDLL:
    """Load the shared library at ``path``.

    Raises:
        ImportError: If the system loader refuses it: not a library, another
            architecture, or a dependency missing.
    """
    try:
        return ctypes.CDLL(str(path))
    except OSError as error:
        raise ImportError(f"{path} cannot be loaded: {error}. {BUILD_HINT}") from error


def check_abi(library: ctypes.CDLL, name: str, path: Path) -> None:
    """Refuse a library whose ABI is not the one this package calls.

    Args:
        library (ctypes.CDLL): The library loaded.
        name (str): Its backend, a key of :data:`ABI_VERSIONS`.
        path (Path): Where it was loaded from, for the message.

    Raises:
        ImportError: If it does not export ``phaseutils_<name>_abi_version`` or
            reports another version than :data:`ABI_VERSIONS` holds.
    """
    symbol = f"phaseutils_{name}_abi_version"
    try:
        abi_version = getattr(library, symbol)
    except AttributeError:
        raise ImportError(
            f"{path} does not export {symbol}: it is not a PhaseUtils library. "
            f"{BUILD_HINT}"
        ) from None
    abi_version.argtypes = []
    abi_version.restype = ctypes.c_int
    found = abi_version()
    if found != ABI_VERSIONS[name]:
        raise ImportError(
            f"{path} has ABI version {found} and this PhaseUtils calls version "
            f"{ABI_VERSIONS[name]}: it is a stale build, rebuild it. {BUILD_HINT}"
        )


@functools.cache
def load_library(name: str) -> ctypes.CDLL:
    """Load the native library of backend ``name``, once per process.

    Args:
        name (str): ``"cpu"``.

    Returns:
        ctypes.CDLL: The library, its ABI version checked.

    Raises:
        ValueError: If ``name`` is not a backend with a native library.
        FileNotFoundError: If the library is not built (see :func:`search_dirs`).
        ImportError: If it cannot be loaded or is a build of another ABI version.
    """
    if name not in ABI_VERSIONS:
        raise ValueError(
            f"no native library is called {name!r}; there are {sorted(ABI_VERSIONS)}"
        )
    path = find_library(library_filename(name), search_dirs())
    library = _open_library(path)
    check_abi(library, name, path)
    return library
