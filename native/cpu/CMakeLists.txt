# libphaseutils_cpu: the CPU kernels and the thread pool they run on.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|arm64|aarch64)$")
  message(FATAL_ERROR "libphaseutils_cpu targets x86-64 and arm64, not ${CMAKE_SYSTEM_PROCESSOR}")
endif()

# No contraction, so the bits follow from the source alone; no errno.
set(PHASEUTILS_CPU_FP_FLAGS -ffp-contract=off -fno-math-errno)
set(PHASEUTILS_CPU_WARNINGS -Wall -Wextra -Wpedantic)

add_library(phaseutils_cpu SHARED abi.cpp classify.cpp contrast.cpp pool.cpp slm.cpp velocity.cpp vortices.cpp)
find_package(Threads REQUIRED)
target_include_directories(phaseutils_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(phaseutils_cpu PRIVATE ${PHASEUTILS_CPU_FP_FLAGS} ${PHASEUTILS_CPU_WARNINGS})
target_link_libraries(phaseutils_cpu PRIVATE Threads::Threads)
install(TARGETS phaseutils_cpu LIBRARY DESTINATION "${PHASEUTILS_LIB_INSTALL_DIR}")
