"""The loader of the native libraries, PhaseUtils/_native.py.

From NLSE 2c34fb64 tests/test_native.py, for libphaseutils_cpu.
"""

import ctypes
import re
from pathlib import Path

import pytest

from PhaseUtils import _native
from PhaseUtils.kernels import cpu, vortices

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# The header that fixes the C ABI the CPU library exports.
CPU_HEADER = PROJECT_ROOT / "native" / "cpu" / "include" / "phaseutils_cpu.h"
ABI_DEFINE = r"^#define PHASEUTILS_CPU_ABI_VERSION (\d+)$"
VORTEX_DEFINE = r"^#define PHASEUTILS_CPU_VORTEX_(\w+) (\d+)"


@pytest.fixture(autouse=True)
def fresh_loader():
    """Load again in every test: each sets its own environment."""
    _native.load_library.cache_clear()
    yield
    _native.load_library.cache_clear()


def header_abi_version() -> int:
    """Return the ABI version ``native/cpu/include/phaseutils_cpu.h`` defines."""
    found = re.findall(ABI_DEFINE, CPU_HEADER.read_text(encoding="utf-8"), re.MULTILINE)
    assert len(found) == 1, f"expected one PHASEUTILS_CPU_ABI_VERSION, found {found}"
    return int(found[0])


def test_the_cpu_library_reports_the_header_s_abi_version():
    """The library loads, and the header, the build and the loader agree."""
    library = _native.load_library("cpu")
    assert library.phaseutils_cpu_abi_version() == header_abi_version()
    assert _native.ABI_VERSIONS["cpu"] == header_abi_version()


def test_each_bind_types_its_own_function():
    """Two threads may bind and call one function at the same time."""
    first = cpu.bind("phaseutils_cpu_abi_version", ctypes.c_int)
    second = cpu.bind("phaseutils_cpu_abi_version")
    assert tuple(first.argtypes) == (ctypes.c_int,)
    assert tuple(second.argtypes) == ()


def test_the_header_s_vortex_columns_are_the_package_s():
    """libphaseutils_cpu writes each vortex column where kernels.vortices reads it."""
    header = CPU_HEADER.read_text(encoding="utf-8")
    columns = {
        name: int(i) for name, i in re.findall(VORTEX_DEFINE, header, re.MULTILINE)
    }
    assert columns == {**vortices.COLUMN_INDEX, "COLUMNS": vortices.COLUMNS}


def test_the_package_s_own_library_is_found(monkeypatch):
    """Without the override, the package finds the library it was built with.

    Under ``uv sync`` the package is an editable install, whose library is in
    site-packages and not next to ``PhaseUtils/__init__.py``.
    """
    monkeypatch.delenv(_native.LIB_DIR_ENV, raising=False)
    library = _native.load_library("cpu")
    assert library.phaseutils_cpu_abi_version() == header_abi_version()


def test_a_missing_library_says_how_to_build_it(monkeypatch, tmp_path):
    """The error names where it looked and the command that builds it."""
    monkeypatch.delenv(_native.LIB_DIR_ENV, raising=False)
    monkeypatch.setattr(_native, "search_dirs", lambda: [tmp_path])
    with pytest.raises(FileNotFoundError, match="uv sync") as error:
        _native.load_library("cpu")
    assert str(tmp_path) in str(error.value)


def test_a_missing_library_under_the_override_names_the_override(monkeypatch, tmp_path):
    """When the variable decided the search, the error points at it, not a build."""
    monkeypatch.setenv(_native.LIB_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match=_native.LIB_DIR_ENV) as error:
        _native.load_library("cpu")
    assert str(tmp_path) in str(error.value)
    assert "unset it" in str(error.value)
    assert "uv sync" not in str(error.value)


def test_a_file_that_is_not_a_library_is_refused(monkeypatch, tmp_path):
    """The system loader's error becomes an ImportError naming the file."""
    fake = tmp_path / _native.library_filename("cpu")
    fake.write_text("not a shared library\n", encoding="utf-8")
    monkeypatch.setenv(_native.LIB_DIR_ENV, str(tmp_path))
    with pytest.raises(ImportError, match="cannot be loaded") as error:
        _native.load_library("cpu")
    assert str(fake) in str(error.value)


def test_a_stale_library_is_refused(monkeypatch):
    """A build of another ABI version raises rather than being called."""
    monkeypatch.setitem(_native.ABI_VERSIONS, "cpu", header_abi_version() + 1)
    with pytest.raises(ImportError, match="stale build"):
        _native.load_library("cpu")


def test_an_unknown_library_is_refused():
    """Only the libraries the build makes can be loaded."""
    with pytest.raises(ValueError, match="no native library"):
        _native.load_library("cuda")
