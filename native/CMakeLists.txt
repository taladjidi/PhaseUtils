# The native core: one shared library per backend, each a plain C ABI loaded
# by PhaseUtils/_native.py through ctypes (NLSE 2c34fb64 native/'s layout).
# Built by scikit-build-core into the wheel's PhaseUtils/_lib/.
cmake_minimum_required(VERSION 3.21)
project(phaseutils_native LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Only what a header marks PHASEUTILS_<BACKEND>_API is exported.
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Where every backend installs its library, relative to the install prefix
# (the wheel's platlib); PhaseUtils/_native.py LIB_SUBDIR.
set(PHASEUTILS_LIB_INSTALL_DIR "PhaseUtils/_lib")

add_subdirectory(cpu)
