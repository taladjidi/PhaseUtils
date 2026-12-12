/* Public C ABI of libphaseutils_cpu, loaded by PhaseUtils/_native.py through
   ctypes. */
#ifndef PHASEUTILS_CPU_H
#define PHASEUTILS_CPU_H

#include <stddef.h>
#include <stdint.h>

/* Raised with any change to the exports, a function added included;
   PhaseUtils/_native.py's ABI_VERSIONS["cpu"] holds the same number and
   refuses any other. */
#define PHASEUTILS_CPU_ABI_VERSION 1

#if defined(__GNUC__)
#define PHASEUTILS_CPU_API __attribute__((visibility("default")))
#else
#error "libphaseutils_cpu builds with GCC or Clang only"
#endif

/* What every kernel returns. */
#define PHASEUTILS_CPU_OK 0
#define PHASEUTILS_CPU_NO_THREADS (-1)   /* the pool could not start: nothing ran */
#define PHASEUTILS_CPU_BAD_ARGUMENT (-2) /* a null array or a bad size */

#ifdef __cplusplus
extern "C" {
#endif

/* PHASEUTILS_CPU_ABI_VERSION, as this build of the library was compiled. */
PHASEUTILS_CPU_API int phaseutils_cpu_abi_version(void);

/* Threads the parallel kernels run on, the caller's included; setting it
   (>= 1) returns 0, or -1 for less than 1. */
PHASEUTILS_CPU_API int phaseutils_cpu_threads(void);
PHASEUTILS_CPU_API int phaseutils_cpu_set_threads(int threads);

/* The columns of plaquette_vortices' list (PhaseUtils/kernels/vortices.py
   holds the same; tests/test_native.py checks it). */
#define PHASEUTILS_CPU_VORTEX_PLANE 0     /* the plane's index in the stack */
#define PHASEUTILS_CPU_VORTEX_PLAQUETTE 1 /* its first corner, r cols + c */
#define PHASEUTILS_CPU_VORTEX_CHARGE 2    /* the winding */
#define PHASEUTILS_CPU_VORTEX_COLUMNS 3

/* The plaquettes of `planes` rows x cols planes of field whose field winds
   about 0 along (r, c) -> (r, c + 1) -> (r + 1, c + 1) -> (r + 1, c), periodic,
   kept where |field|^2 summed at the field's width over the 2 half_rows x
   2 half_cols box about the plaquette (rows r - half_rows + 1 to r + half_rows,
   periodic) reaches threshold[plane]; a threshold <= 0 keeps every one
   (native/cpu/vortices.cpp). Each kept one takes a slot and is written as
   PHASEUTILS_CPU_VORTEX_COLUMNS int32 at found[PHASEUTILS_CPU_VORTEX_COLUMNS
   slot ...], and its corners in path order as 8 reals at corners[8 slot ...],
   if the slot is under capacity, in no order; *count is set to the true
   number. The winding is a crossing count whose products are compared, never
   subtracted: any contraction finds the same. rows, cols >= 2,
   1 <= half_rows <= rows / 2, 1 <= half_cols <= cols / 2, and
   planes rows cols <= INT32_MAX. */
PHASEUTILS_CPU_API int phaseutils_cpu_plaquette_vortices_c64(
    const float *field, const double *threshold, size_t planes, size_t rows,
    size_t cols, size_t half_rows, size_t half_cols, int32_t *found,
    float *corners, size_t capacity, size_t *count);
PHASEUTILS_CPU_API int phaseutils_cpu_plaquette_vortices_c128(
    const double *field, const double *threshold, size_t planes, size_t rows,
    size_t cols, size_t half_rows, size_t half_cols, int32_t *found,
    double *corners, size_t capacity, size_t *count);

#ifdef __cplusplus
}
#endif

#endif /* PHASEUTILS_CPU_H */
