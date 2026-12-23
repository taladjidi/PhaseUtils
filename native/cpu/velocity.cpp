// The velocity kernels of include/phaseutils_cpu.h, on the library's pool
// (PhaseUtils/kernels/velocity.py): the phase gradient of a phase or a
// field, the longitudinal part of a vector field's spectrum, radial sums and
// the Bessel sums of a correlation. Sums are per task, then added in task
// order: the bits do not depend on the thread count.
#include <math.h>  // j0 (POSIX), which <cmath> does not declare

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#include "phaseutils_cpu.h"
#include "pool.h"

namespace {

constexpr float PI_F = 3.14159265358979323846f;
constexpr float TWO_PI_F = 6.28318530717958647692f;
// Rows a task of the gradient, the projection and the radial sums takes:
// 8 rows of a 1920-point plane are 60 KiB of float32 (not tuned further).
constexpr std::size_t ROWS_PER_TASK = 8;
// Folded rows a task of the Bessel sums takes, for one wavenumber.
constexpr std::size_t BESSEL_ROWS_PER_TASK = 16;

// The step from phase a to phase b as np.unwrap takes it: b - a, less the
// nearest multiple of 2 pi once it is over pi in size.
float wrapped(float step) {
    return std::fabs(step) > PI_F ? step - TWO_PI_F * std::nearbyint(step / TWO_PI_F)
                                  : step;
}

// np.gradient's derivative (edge_order 1) of the unwrapped phase at point j of
// a line of n >= 2 points, p[j * stride] its phase: the mean of the two links'
// steps, one link's at an edge, times scale = 1 / dx.
float derivative(const float *p, std::size_t j, std::size_t n, std::size_t stride,
                 float scale) {
    const float *at = p + j * stride;
    if (j == 0) {
        return wrapped(at[stride] - at[0]) * scale;
    } else if (j == n - 1) {
        return wrapped(at[0] - *(at - stride)) * scale;
    } else {
        return 0.5f * (wrapped(at[0] - *(at - stride)) + wrapped(at[stride] - at[0])) *
               scale;
    }
}

struct Gradient {
    const float *phase;  // rows x cols
    const float *field;  // interleaved (re, im), or null: no weight
    std::size_t rows, cols;
    float scale;  // 1 / dx
    float *out;   // 2 x rows x cols: d/dx, then d/dy
};

void gradient_rows(void *context, std::size_t task) {
    const Gradient &g = *static_cast<const Gradient *>(context);
    const std::size_t plane = g.rows * g.cols;
    const std::size_t last = std::min(g.rows, (task + 1) * ROWS_PER_TASK);
    for (std::size_t r = task * ROWS_PER_TASK; r < last; ++r) {
        const float *row = g.phase + r * g.cols;
        for (std::size_t c = 0; c < g.cols; ++c) {
            const std::size_t i = r * g.cols + c;
            float vx = derivative(row, c, g.cols, 1, g.scale);
            float vy = derivative(g.phase + c, r, g.rows, g.cols, g.scale);
            if (g.field != nullptr) {
                const float re = g.field[2 * i], im = g.field[2 * i + 1];
                const float amplitude = std::sqrt(re * re + im * im);
                vx *= amplitude;
                vy *= amplitude;
            }
            g.out[i] = vx;
            g.out[plane + i] = vy;
        }
    }
}

struct Angle {
    const float *field;
    std::size_t rows, cols;
    float *phase;
};

void angle_rows(void *context, std::size_t task) {
    const Angle &a = *static_cast<const Angle *>(context);
    const std::size_t first = task * ROWS_PER_TASK * a.cols;
    const std::size_t last = std::min(a.rows, (task + 1) * ROWS_PER_TASK) * a.cols;
    for (std::size_t i = first; i < last; ++i) {
        const float re = a.field[2 * i], im = a.field[2 * i + 1];
        // 0 at a node, signed zeros included, as velocity_angle on the devices
        a.phase[i] = re == 0.0f && im == 0.0f ? 0.0f : std::atan2(im, re);
    }
}

std::size_t tasks(std::size_t rows, std::size_t per_task) {
    return (rows + per_task - 1) / per_task;
}

bool bad_plane(const void *in, const void *out, std::size_t rows, std::size_t cols) {
    return in == nullptr || out == nullptr || rows < 2 || cols < 2 ||
           rows > INT32_MAX / cols;
}

bool bad_spacing(double dx) { return !(std::isfinite(dx) && dx > 0); }

struct Longitudinal {
    float *spectrum;  // 2 x rows x half_cols, interleaved
    std::size_t rows, cols, half_cols;
};

// The spectrum's frequency along an axis of n points at index j, in cycles a
// point: numpy's fftfreq(n)[j].
float frequency(std::size_t j, std::size_t n) {
    const float index = j <= (n - 1) / 2 ? float(j) : float(j) - float(n);
    return index / float(n);
}

void longitudinal_rows(void *context, std::size_t task) {
    const Longitudinal &l = *static_cast<const Longitudinal *>(context);
    const std::size_t plane = 2 * l.rows * l.half_cols;
    const std::size_t last = std::min(l.rows, (task + 1) * ROWS_PER_TASK);
    for (std::size_t r = task * ROWS_PER_TASK; r < last; ++r) {
        const float ky = frequency(r, l.rows);
        for (std::size_t c = 0; c < l.half_cols; ++c) {
            float *x = l.spectrum + 2 * (r * l.half_cols + c);
            float *y = x + plane;
            const float kx = float(c) / float(l.cols);
            const float k2 = kx * kx + ky * ky;
            if (k2 == 0.0f) {
                x[0] = x[1] = y[0] = y[1] = 0.0f;
                continue;
            }
            const float re = (kx * x[0] + ky * y[0]) / k2;
            const float im = (kx * x[1] + ky * y[1]) / k2;
            x[0] = kx * re;
            x[1] = kx * im;
            y[0] = ky * re;
            y[1] = ky * im;
        }
    }
}

template <class T>
struct Radial {
    const T *image;
    std::size_t rows, cols, bins;
    double cx, cy, sx, sy;
    double *sums;     // tasks x bins
    int64_t *counts;  // tasks x bins, or null
};

// np.rint of the distance of pixel (r, c) to (cx, cy), its offsets scaled by
// (sx, sy): the squares summed in binary64, rounded half to even.
std::size_t radial_bin(std::size_t r, std::size_t c, double cx, double cy, double sx,
                       double sy) {
    const double dy = (double(r) - cy) * sy, dx = (double(c) - cx) * sx;
    return std::size_t(std::nearbyint(std::sqrt(dy * dy + dx * dx)));
}

template <class T>
void radial_rows(void *context, std::size_t task) {
    const Radial<T> &a = *static_cast<const Radial<T> *>(context);
    double *sums = a.sums + task * a.bins;
    int64_t *counts = a.counts == nullptr ? nullptr : a.counts + task * a.bins;
    const std::size_t last = std::min(a.rows, (task + 1) * ROWS_PER_TASK);
    for (std::size_t r = task * ROWS_PER_TASK; r < last; ++r) {
        for (std::size_t c = 0; c < a.cols; ++c) {
            const std::size_t bin = radial_bin(r, c, a.cx, a.cy, a.sx, a.sy);
            sums[bin] += double(a.image[r * a.cols + c]);
            if (counts != nullptr) {
                counts[bin] += 1;
            }
        }
    }
}

template <class T>
int radial_sum(const T *image, std::size_t rows, std::size_t cols, double cx, double cy,
               double sx, double sy, std::size_t bins, double *sums, int64_t *counts) {
    if (image == nullptr || sums == nullptr || rows == 0 || cols == 0 ||
        !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(sx) ||
        !std::isfinite(sy)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    // The farthest pixel is a corner: every bin is below the corners' greatest.
    for (std::size_t r : {std::size_t(0), rows - 1}) {
        for (std::size_t c : {std::size_t(0), cols - 1}) {
            if (radial_bin(r, c, cx, cy, sx, sy) >= bins) {
                return PHASEUTILS_CPU_BAD_ARGUMENT;
            }
        }
    }
    const std::size_t count = tasks(rows, ROWS_PER_TASK);
    std::vector<double> partial;
    std::vector<int64_t> partial_counts;
    try {
        partial.assign(count * bins, 0.0);
        partial_counts.assign(counts == nullptr ? 0 : count * bins, 0);
    } catch (const std::bad_alloc &) {
        return PHASEUTILS_CPU_NO_MEMORY;
    }
    Radial<T> a{image, rows, cols, bins, cx, cy, sx, sy, partial.data(),
                counts == nullptr ? nullptr : partial_counts.data()};
    if (phaseutils::pool::parallel_for(count, radial_rows<T>, &a) != 0) {
        return PHASEUTILS_CPU_NO_THREADS;
    }
    for (std::size_t b = 0; b < bins; ++b) {
        double sum = 0.0;
        int64_t n = 0;
        for (std::size_t t = 0; t < count; ++t) {
            sum += partial[t * bins + b];
            n += counts == nullptr ? 0 : partial_counts[t * bins + b];
        }
        sums[b] = sum;
        if (counts != nullptr) {
            counts[b] = n;
        }
    }
    return PHASEUTILS_CPU_OK;
}

struct Fold {
    const double *corr;  // rows x cols, zero lag at (rows / 2, cols / 2)
    std::size_t rows, cols, folded_rows, folded_cols;
    double *folded;  // folded_rows x folded_cols
};

// The sum of corr over the lags (+-a, +-b) inside it, each once.
void fold_rows(void *context, std::size_t a) {
    const Fold &f = *static_cast<const Fold *>(context);
    const std::size_t cy = f.rows / 2, cx = f.cols / 2;
    for (std::size_t b = 0; b < f.folded_cols; ++b) {
        double sum = 0.0;
        for (int sa : {1, -1}) {
            if ((sa < 0 && a == 0) || (sa > 0 ? cy + a >= f.rows : a > cy)) {
                continue;
            }
            const std::size_t r = sa > 0 ? cy + a : cy - a;
            for (int sb : {1, -1}) {
                if ((sb < 0 && b == 0) || (sb > 0 ? cx + b >= f.cols : b > cx)) {
                    continue;
                }
                sum += f.corr[r * f.cols + (sb > 0 ? cx + b : cx - b)];
            }
        }
        f.folded[a * f.folded_cols + b] = sum;
    }
}

struct Bessel {
    const double *folded;
    std::size_t folded_rows, folded_cols, row_tasks;
    double d;
    const double *k;
    double *partial;  // nk x row_tasks
};

void bessel_rows(void *context, std::size_t task) {
    const Bessel &s = *static_cast<const Bessel *>(context);
    const std::size_t which = task / s.row_tasks, block = task % s.row_tasks;
    const double k = s.k[which];
    const std::size_t last = std::min(s.folded_rows, (block + 1) * BESSEL_ROWS_PER_TASK);
    double sum = 0.0;
    for (std::size_t a = block * BESSEL_ROWS_PER_TASK; a < last; ++a) {
        const double *row = s.folded + a * s.folded_cols;
        for (std::size_t b = 0; b < s.folded_cols; ++b) {
            const double r = s.d * std::sqrt(double(a * a + b * b));
            sum += row[b] * ::j0(k * r);
        }
    }
    s.partial[task] = sum;
}

}  // namespace

extern "C" {

int phaseutils_cpu_phase_gradient_f32(const float *phase, size_t rows, size_t cols,
                                      double dx, float *out) {
    if (bad_plane(phase, out, rows, cols) || bad_spacing(dx)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    Gradient g{phase, nullptr, rows, cols, float(1.0 / dx), out};
    return phaseutils::pool::parallel_for(tasks(rows, ROWS_PER_TASK), gradient_rows, &g);
}

int phaseutils_cpu_field_gradient_c64(const float *field, size_t rows, size_t cols,
                                      double dx, int weighted, float *out) {
    if (bad_plane(field, out, rows, cols) || bad_spacing(dx)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    std::vector<float> phase;
    try {
        phase.resize(rows * cols);
    } catch (const std::bad_alloc &) {
        return PHASEUTILS_CPU_NO_MEMORY;
    }
    Angle a{field, rows, cols, phase.data()};
    if (phaseutils::pool::parallel_for(tasks(rows, ROWS_PER_TASK), angle_rows, &a) != 0) {
        return PHASEUTILS_CPU_NO_THREADS;
    }
    Gradient g{phase.data(), weighted ? field : nullptr, rows, cols, float(1.0 / dx), out};
    return phaseutils::pool::parallel_for(tasks(rows, ROWS_PER_TASK), gradient_rows, &g);
}

int phaseutils_cpu_longitudinal_c64(float *spectrum, size_t rows, size_t cols) {
    if (spectrum == nullptr || rows == 0 || cols == 0) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    Longitudinal l{spectrum, rows, cols, cols / 2 + 1};
    return phaseutils::pool::parallel_for(tasks(rows, ROWS_PER_TASK), longitudinal_rows,
                                          &l);
}

int phaseutils_cpu_radial_sum_f32(const float *image, size_t rows, size_t cols,
                                  double cx, double cy, double sx,
                                  double sy, size_t bins, double *sums,
                                  int64_t *counts) {
    return radial_sum(image, rows, cols, cx, cy, sx, sy, bins, sums, counts);
}

int phaseutils_cpu_radial_sum_f64(const double *image, size_t rows, size_t cols,
                                  double cx, double cy, double sx,
                                  double sy, size_t bins, double *sums,
                                  int64_t *counts) {
    return radial_sum(image, rows, cols, cx, cy, sx, sy, bins, sums, counts);
}

int phaseutils_cpu_bessel_sum(const double *corr, size_t rows, size_t cols, double d,
                              const double *k, size_t nk, double *out) {
    if (corr == nullptr || k == nullptr || out == nullptr || rows == 0 || cols == 0 ||
        !(std::isfinite(d) && d > 0)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    const std::size_t cy = rows / 2, cx = cols / 2;
    const std::size_t folded_rows = std::max(cy + 1, rows - cy);
    const std::size_t folded_cols = std::max(cx + 1, cols - cx);
    const std::size_t row_tasks = tasks(folded_rows, BESSEL_ROWS_PER_TASK);
    std::vector<double> folded, partial;
    try {
        folded.resize(folded_rows * folded_cols);
        partial.resize(nk * row_tasks);
    } catch (const std::bad_alloc &) {
        return PHASEUTILS_CPU_NO_MEMORY;
    }
    Fold f{corr, rows, cols, folded_rows, folded_cols, folded.data()};
    if (phaseutils::pool::parallel_for(folded_rows, fold_rows, &f) != 0) {
        return PHASEUTILS_CPU_NO_THREADS;
    }
    Bessel s{folded.data(), folded_rows, folded_cols, row_tasks, d, k, partial.data()};
    if (phaseutils::pool::parallel_for(nk * row_tasks, bessel_rows, &s) != 0) {
        return PHASEUTILS_CPU_NO_THREADS;
    }
    for (std::size_t i = 0; i < nk; ++i) {
        double sum = 0.0;
        for (std::size_t t = 0; t < row_tasks; ++t) {
            sum += partial[i * row_tasks + t];
        }
        out[i] = sum;
    }
    return PHASEUTILS_CPU_OK;
}

}  // extern "C"
