/* Public C ABI of libphaseutils_cpu, loaded by PhaseUtils/_native.py through
   ctypes. */
#ifndef PHASEUTILS_CPU_H
#define PHASEUTILS_CPU_H

#include <stddef.h>
#include <stdint.h>

/* Raised with any change to the exports, a function added included;
   PhaseUtils/_native.py's ABI_VERSIONS["cpu"] holds the same number and
   refuses any other. */
#define PHASEUTILS_CPU_ABI_VERSION 6

#if defined(__GNUC__)
#define PHASEUTILS_CPU_API __attribute__((visibility("default")))
#else
#error "libphaseutils_cpu builds with GCC or Clang only"
#endif

/* What every kernel returns. */
#define PHASEUTILS_CPU_OK 0
#define PHASEUTILS_CPU_NO_THREADS (-1)   /* the pool could not start: nothing ran */
#define PHASEUTILS_CPU_BAD_ARGUMENT (-2) /* a null array or a bad size */
#define PHASEUTILS_CPU_NO_MEMORY (-3)    /* an allocation failed: nothing was written */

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
   about 0 along (r, c) -> (r, c + 1) -> (r + 1, c + 1) -> (r + 1, c), the last
   row and column wrapping to the first; unless periodic, the plaquettes of
   the last row and column are skipped. A winding is kept where |field|^2
   averaged over the box about the plaquette reaches least[plane]: rows
   r - half_rows + 1 to r + half_rows and columns likewise, wrapped if
   periodic, else clipped to the plane; summed at the field's width row by row
   against least x the box's points rounded to that width; least <= 0 keeps
   every one, NaN none (native/cpu/vortices.cpp,
   PhaseUtils/kernels/shared_source/vortices.h). Each kept one takes a slot and
   is written as PHASEUTILS_CPU_VORTEX_COLUMNS int32 at
   found[PHASEUTILS_CPU_VORTEX_COLUMNS slot ...], and its corners in path
   order as 8 reals at corners[8 slot ...], if the slot is under capacity, in
   no order; *count is set to the true number. The winding is a crossing count
   whose products are compared, never subtracted: any contraction finds the
   same. rows, cols >= 2, 1 <= half_rows <= rows / 2,
   1 <= half_cols <= cols / 2, and planes rows cols <= INT32_MAX. */
PHASEUTILS_CPU_API int phaseutils_cpu_plaquette_vortices_c64(
    const float *field, const double *least, size_t planes, size_t rows,
    size_t cols, size_t half_rows, size_t half_cols, int periodic,
    int32_t *found, float *corners, size_t capacity, size_t *count);
PHASEUTILS_CPU_API int phaseutils_cpu_plaquette_vortices_c128(
    const double *field, const double *least, size_t planes, size_t rows,
    size_t cols, size_t half_rows, size_t half_cols, int periodic,
    int32_t *found, double *corners, size_t capacity, size_t *count);

/* The n vortices order picks from plaquette_vortices' found and corners
   (order[i] a row of them), placed: positions[2 i ...] = (x, y) = grid[0 ..
   1] + (c + u, r + v) grid[2 .. 3] for the plaquette's first corner (r, c),
   (u, v) the zero of its corners' bilinear interpolant in binary64 (the
   root nearest the plaquette, clipped to it, else its centre), a far half
   wrapping to the first row or column; charges[i] and planes[i] the row's
   (native/cpu/vortices.cpp, vortex_place of
   PhaseUtils/kernels/shared_source/vortices.h). rows, cols >= 2. */
PHASEUTILS_CPU_API int phaseutils_cpu_vortex_place_c64(
    const int32_t *order, const int32_t *found, const float *corners, size_t n,
    size_t rows, size_t cols, const double *grid, double *positions,
    int32_t *charges, int64_t *planes);
PHASEUTILS_CPU_API int phaseutils_cpu_vortex_place_c128(
    const int32_t *order, const int32_t *found, const double *corners, size_t n,
    size_t rows, size_t cols, const double *grid, double *positions,
    int32_t *charges, int64_t *planes);

/* classify_vortices (PhaseUtils/vortices.py): Reeves et al.'s rules
   (arXiv:1209.5824) on n vortices, positions (x, y) interleaved binary64,
   finite, sign each -1, 0 or +1. Distances are compared as dx dx + dy dy in
   binary64, rounded at each operation (no fused multiply-add). Rule 1, round
   after round until one pairs none: vortices of opposite signs, each at the
   other's least distance to a vortex left, pair, those of the round in
   (i, j) order, each vortex once. Rule 2, over those left: two of one sign
   closer than either is to one of the other are linked. partner and round
   come in with the dipoles of rounds 0 to first_round - 1 (a device's,
   kernels/classify.py), each vortex's partner and the round that paired it,
   or -1 and -1; rule 1 goes on from round first_round and writes its
   dipoles there too. root gets the least index of each vortex's cluster
   (its connected set of links), or -1 in a dipole. The searches run on k-d
   trees: their time follows from n and the positions, not from the box.
   *work, unless work is null, gets the tree nodes opened and the distances
   computed (tests/test_classify_vortices.py bounds it). n <= INT32_MAX;
   first_round >= 0. */
PHASEUTILS_CPU_API int phaseutils_cpu_classify_vortices(
    const double *positions, const int8_t *sign, size_t n, int32_t first_round,
    int32_t *partner, int32_t *round, int32_t *root, uint64_t *work);

/* Rule 2 of classify_vortices alone, rule 1 done: partner holds all its
   dipoles (a device's, kernels/classify.py), each vortex's partner or -1,
   each of a + and a - vortex, both ways. root and *work as there. */
PHASEUTILS_CPU_API int phaseutils_cpu_classify_clusters(
    const double *positions, const int8_t *sign, size_t n,
    const int32_t *partner, int32_t *root, uint64_t *work);

/* contrast (PhaseUtils/kernels/contrast.py, native/cpu/contrast.cpp): an
   off-axis interferogram's per-frame steps. Complex arrays are complex64,
   (re, im) interleaved floats, C order. */

/* out[p, r, c] = frame[p plane_stride + r row_stride + c] as a float, times
   inverse[r, c] if inverse is not null (the reference arm's 1 / amplitude).
   Strides in elements: a camera ring's slot read in place. row_stride >=
   cols; plane_stride >= rows row_stride when planes > 1. */
PHASEUTILS_CPU_API int phaseutils_cpu_real_frame_u16(
    const uint16_t *frame, size_t planes, size_t rows, size_t cols,
    size_t plane_stride, size_t row_stride, const float *inverse, float *out);

/* The band of a stack's rfft2 spectrum (planes x rows x cols, cols =
   image_cols / 2 + 1) about the carrier, in an inverse DFT's order:
   out[p, u, v] = scale spectrum[p, (carrier_row + du) mod rows,
   (carrier_col + dv) mod cols] where du du + dv dv < limit, else 0, with du,
   dv the signed frequencies of u, v (numpy's fftfreq(out_rows) out_rows ...)
   and scale = out_rows out_cols / (rows image_cols), so that the inverse DFT
   over out's size is the field on out's grid. */
PHASEUTILS_CPU_API int phaseutils_cpu_demodulate_c64(
    const float *spectrum, size_t planes, size_t rows, size_t cols,
    size_t image_cols, int64_t carrier_row, int64_t carrier_col, int64_t limit,
    size_t out_rows, size_t out_cols, float *out);

/* The moments of a band in an inverse DFT's order (planes x rows x cols), per
   plane: sum |S|, sum |S| du, sum |S| dv, du and dv as above, summed in
   binary64 (moments: planes x PHASEUTILS_CPU_MOMENTS). */
#define PHASEUTILS_CPU_MOMENTS 3
PHASEUTILS_CPU_API int phaseutils_cpu_band_moments_c64(
    const float *spectrum, size_t planes, size_t rows, size_t cols, double *moments);

/* field[p, k] *= rotation[p], in place, for k < count. */
PHASEUTILS_CPU_API int phaseutils_cpu_rotate_c64(
    float *field, size_t planes, size_t count, const float *rotation);

/* out[k] = atan2(im, re) of field[k] in float32, for k < count. */
PHASEUTILS_CPU_API int phaseutils_cpu_angle_c64(const float *field, size_t count,
                                                float *out);
/* velocity (PhaseUtils/velocity.py, native/cpu/velocity.cpp). Planes are
   rows x cols, C order; a vector field is 2 planes, x (along the columns)
   then y (along the rows). */

/* The phase gradient: out[0] = d phase / dx, out[1] = d phase / dy, at
   spacing dx > 0. The step along each link is wrapped as np.unwrap does (less
   the nearest multiple of 2 pi once over pi in size); a point's derivative is
   the mean of its two links' steps over dx, one link's at an edge, as
   np.gradient's. The field version takes the phase as atan2(im, re) of the
   interleaved field and, if weighted is not 0, multiplies the gradient by
   |field|. rows, cols >= 2 and rows cols <= INT32_MAX. */
PHASEUTILS_CPU_API int phaseutils_cpu_phase_gradient_f32(
    const float *phase, size_t rows, size_t cols, double dx, float *out);
PHASEUTILS_CPU_API int phaseutils_cpu_field_gradient_c64(
    const float *field, size_t rows, size_t cols, double dx, int weighted, float *out);

/* In place on the rfft2 spectra of a real vector field (2 planes of rows x
   (cols / 2 + 1) interleaved complex): each mode V becomes its part along k,
   k (k . V) / |k|^2, and the mode k = 0 becomes 0; k is numpy's fftfreq
   (rows) along y and rfftfreq(cols) along x, whose scale cancels. */
PHASEUTILS_CPU_API int phaseutils_cpu_longitudinal_c64(float *spectrum, size_t rows,
                                                       size_t cols);

/* Radial sums about (cx, cy) (column, row): pixel (r, c) goes to bin
   nearbyint(sqrt(((r - cy) sy)^2 + ((c - cx) sx)^2)) in binary64; sums[bin] gets its
   values summed in binary64 and counts[bin], unless counts is null, its
   pixels. bins must be above every corner's bin. */
PHASEUTILS_CPU_API int phaseutils_cpu_radial_sum_f32(
    const float *image, size_t rows, size_t cols, double cx, double cy, double sx,
    double sy, size_t bins, double *sums, int64_t *counts);
PHASEUTILS_CPU_API int phaseutils_cpu_radial_sum_f64(
    const double *image, size_t rows, size_t cols, double cx, double cy, double sx,
    double sy, size_t bins, double *sums, int64_t *counts);

/* out[i] = sum over the lags of corr (rows x cols, zero lag at (rows / 2,
   cols / 2)) of corr J0(k[i] d |lag|), |lag| in points, in binary64; the
   lags of one |lag| are folded first. d > 0. */
PHASEUTILS_CPU_API int phaseutils_cpu_bessel_sum(const double *corr, size_t rows,
                                                 size_t cols, double d, const double *k,
                                                 size_t nk, double *out);
/* error_diffusion_dithering (PhaseUtils/SLM.py): rows x cols C-order image,
   each pixel rounded to the nearest integer, ties to even, and its error
   value - level diffused by the `entries` rows of diffusion_map, int32
   (dx, dy, numerator, denominator) each, to pixel (y + dy, x + dx) times
   numerator / denominator rounded to the image's type. A pixel's value is its
   image value plus the errors it receives in the order a row-by-row scan
   makes them, each added as error * weight, rounded at each operation: the
   sequential scan's result, bit for bit, on any number of threads (the rows
   run on the pool, each behind the rows it reads). Every entry has dy > 0, or
   dy = 0 and dx > 0, and a non-zero denominator. out (rows x cols, not the
   image) gets the levels. */
PHASEUTILS_CPU_API int phaseutils_cpu_error_diffusion_f32(const float *image, size_t rows,
                                                          size_t cols,
                                                          const int32_t *diffusion_map,
                                                          size_t entries, float *out);
PHASEUTILS_CPU_API int phaseutils_cpu_error_diffusion_f64(const double *image, size_t rows,
                                                          size_t cols,
                                                          const int32_t *diffusion_map,
                                                          size_t entries, double *out);

/* SLM.py's pattern kernels. The arrays are C-order, of `count` elements each,
   and trusted to be; the blocks run on the pool. table holds x(t) at
   t = k / (nodes - 1), nodes >= 2 (SLM.INV_SINC_X).

   inv_sinc: out[i] = x in [-pi, 0] with sin(x)/x = y[i], interpolated linearly
   on table in t = sqrt(1 - y); y is clamped to [0, 1], NaN gives NaN. */
PHASEUTILS_CPU_API int phaseutils_cpu_inv_sinc(const double *y, size_t count,
                                               const double *table, size_t nodes,
                                               double *out);
/* Bolduc et al. (2013) eq. 4 and 9: M = 1 + inv_sinc(amp / peak) / pi,
   psi = M ((phase - pi M + 2 pi grat) mod 2 pi) / 2 pi,
   out = rint(psi cal), ties to even, 0 if psi is NaN. 0 < cal <= 255. */
PHASEUTILS_CPU_API int phaseutils_cpu_phase_amplitude(
    const double *amp, const double *phase, const float *grat, size_t count,
    const double *table, size_t nodes, double peak, double cal, uint8_t *out);
/* out = trunc(((phase + 2 pi grat) mod 2 pi) / 2 pi cal), the product 2 pi grat
   rounded to float32; 0 for a non-finite value. 0 < cal <= 255. */
PHASEUTILS_CPU_API int phaseutils_cpu_phase_only(const double *phase, const float *grat,
                                                 size_t count, double cal, uint8_t *out);
/* out[i, j] = ((cos(theta) i + sin(theta) j) mod pitch) / pitch, rows x cols,
   theta in degrees, in binary64, stored as float32. */
PHASEUTILS_CPU_API int phaseutils_cpu_grating(size_t rows, size_t cols, double theta,
                                              double pitch, float *out);
#ifdef __cplusplus
}
#endif

#endif /* PHASEUTILS_CPU_H */
