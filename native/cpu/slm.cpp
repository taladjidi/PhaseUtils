// SLM.py's kernels on libphaseutils_cpu, each on its pool
// (include/phaseutils_cpu.h has the contracts). error_diffusion_dithering's rows
// run each behind the rows it takes error from; the pattern kernels' blocks of
// elements (or rows) are independent.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <numbers>
#include <thread>
#include <vector>

#include "phaseutils_cpu.h"
#include "pool.h"

namespace {

// Columns a row finishes between two publications of its progress: a row
// below waits at most this many more columns than it must.
constexpr std::size_t PUBLISH_EVERY = 16;
// Polls of a row's progress between two yields of the waiting thread, so that
// a thread waiting on a descheduled one gives its core back.
constexpr int POLLS_PER_YIELD = 1024;
// Bytes no two rows' progress counters share: a cache line of Apple silicon
// (sysctl hw.cachelinesize), two of an x86-64 (as pool.cpp).
constexpr std::size_t CACHE_LINE_BYTES = 128;
// Columns of a diffusion map entry: dx, dy, numerator, denominator.
constexpr std::size_t MAP_COLUMNS = 4;
// Rows the error ring holds beyond the map's depth: the rows that may run at
// once. The ring replaces a rows x cols error image, whose fresh pages cost
// more than the dithering on Linux (a 1200 x 1920 float64: 15 ms of page
// faults against 4 ms, Ryzen 3 4100).
constexpr std::size_t RING_SPARE_ROWS = 64;
// Elements a task of the flat pattern kernels takes: 141 tasks for a
// 1200 x 1920 SLM, enough to balance performance and efficiency cores.
constexpr std::size_t ELEMENTS_PER_TASK = 16384;
// Rows a task of the grating takes (as contrast.cpp).
constexpr std::size_t ROWS_PER_TASK = 8;
// rad
constexpr double PI = std::numbers::pi;
constexpr double TWO_PI = 2.0 * std::numbers::pi;
// PI / DEGREES_PER_HALF_TURN is one degree in rad.
constexpr double DEGREES_PER_HALF_TURN = 180.0;

struct alignas(CACHE_LINE_BYTES) Progress {
    std::atomic<std::size_t> done{0};  // columns of the row finished
};

template <class T>
struct Term {
    std::ptrdiff_t dx;
    std::ptrdiff_t dy;
    T weight;  // numerator / denominator, rounded to T
};

template <class T>
struct Dither {
    const T *image;
    T *out;
    T *error;               // row y's errors in ring row y & ring_mask
    std::size_t ring_mask;  // ring rows - 1, a power of two minus one
    std::size_t rows;
    std::size_t cols;
    std::vector<Term<T>> terms;      // by source in scan order
    std::vector<std::ptrdiff_t> lead;  // lead[dy - 1]: row y - dy must have
                                       // finished x + lead columns before x
    Progress *progress;
};

// The terms of a map by source in scan order (rows down, then columns
// right), which is the order the sequential scan adds them to a pixel; false
// if an entry diffuses backwards or divides by zero.
template <class T>
bool pull_order(const std::int32_t *map, std::size_t entries, std::vector<Term<T>> &terms) {
    for (std::size_t e = 0; e < entries; ++e) {
        const std::int32_t *row = map + MAP_COLUMNS * e;
        if (row[1] < 0 || (row[1] == 0 && row[0] <= 0) || row[3] == 0) {
            return false;
        } else {
            terms.push_back({row[0], row[1], static_cast<T>(row[2]) / static_cast<T>(row[3])});
        }
    }
    std::stable_sort(terms.begin(), terms.end(), [](const Term<T> &a, const Term<T> &b) {
        return a.dy != b.dy ? a.dy > b.dy : a.dx > b.dx;
    });
    return true;
}

// lead[dy - 1] = max over the entries of that dy of 1 - dx: pixel x reads
// row y - dy up to column x - dx.
template <class T>
std::vector<std::ptrdiff_t> leads(const std::vector<Term<T>> &terms) {
    std::ptrdiff_t deepest = 0;
    for (const Term<T> &t : terms) {
        deepest = std::max(deepest, t.dy);
    }
    std::vector<std::ptrdiff_t> lead(static_cast<std::size_t>(deepest), PTRDIFF_MIN);
    for (const Term<T> &t : terms) {
        if (t.dy > 0) {
            std::ptrdiff_t &l = lead[static_cast<std::size_t>(t.dy - 1)];
            l = std::max(l, 1 - t.dx);
        }
    }
    return lead;
}

// Columns of row y that may run now, from x on: those whose sources above
// are finished.
template <class T>
std::size_t ready_end(const Dither<T> &d, std::size_t y) {
    std::size_t end = d.cols;
    for (std::size_t k = 0; k < d.lead.size() && k < y; ++k) {
        std::size_t done = d.progress[y - 1 - k].done.load(std::memory_order_acquire);
        if (done < d.cols && d.lead[k] != PTRDIFF_MIN) {
            std::ptrdiff_t limit = static_cast<std::ptrdiff_t>(done) - d.lead[k] + 1;
            end = std::min(end, static_cast<std::size_t>(std::max<std::ptrdiff_t>(limit, 0)));
        }
    }
    return end;
}

template <class T>
void dither_pixel(const Dither<T> &d, std::size_t y, std::size_t x) {
    T value = d.image[y * d.cols + x];
    for (const Term<T> &t : d.terms) {
        std::ptrdiff_t sy = static_cast<std::ptrdiff_t>(y) - t.dy;
        std::ptrdiff_t sx = static_cast<std::ptrdiff_t>(x) - t.dx;
        if (sy >= 0 && sx >= 0 && sx < static_cast<std::ptrdiff_t>(d.cols)) {
            std::size_t ring_row = static_cast<std::size_t>(sy) & d.ring_mask;
            value += d.error[ring_row * d.cols + static_cast<std::size_t>(sx)] * t.weight;
        }
    }
    T level = std::nearbyint(value);
    d.out[y * d.cols + x] = level;
    d.error[(y & d.ring_mask) * d.cols + x] = value - level;
}

// Waits for row y's ring row to be free: row y - ring, its owner before, and
// the rows that read it finished. Rows wait on earlier rows only, which the
// pool hands out first: no cycle.
template <class T>
void claim_ring_row(const Dither<T> &d, std::size_t y) {
    std::size_t ring = d.ring_mask + 1;
    if (y >= ring) {
        int polls = 0;
        for (std::size_t k = 0; k <= d.lead.size(); ++k) {
            while (d.progress[y - ring + k].done.load(std::memory_order_acquire) < d.cols) {
                if (++polls == POLLS_PER_YIELD) {
                    polls = 0;
                    std::this_thread::yield();
                }
            }
        }
    } else {
        // The ring row is fresh.
    }
}

template <class T>
void dither_row(void *context, std::size_t y) {
    const Dither<T> &d = *static_cast<const Dither<T> *>(context);
    claim_ring_row(d, y);
    std::size_t x = 0;
    int polls = 0;
    while (x < d.cols) {
        std::size_t end = std::min(ready_end(d, y), x + PUBLISH_EVERY);
        if (end <= x) {
            if (++polls == POLLS_PER_YIELD) {
                polls = 0;
                std::this_thread::yield();
            }
            continue;
        }
        for (; x < end; ++x) {
            dither_pixel(d, y, x);
        }
        d.progress[y].done.store(x, std::memory_order_release);
    }
}

template <class T>
int error_diffusion(const T *image, std::size_t rows, std::size_t cols,
                    const std::int32_t *map, std::size_t entries, T *out) {
    std::size_t pixels = rows * cols;
    if (image == nullptr || map == nullptr || out == nullptr || rows == 0 || cols == 0 ||
        pixels / cols != rows || pixels > PTRDIFF_MAX) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    try {
        std::vector<Term<T>> terms;
        if (!pull_order(map, entries, terms)) {
            return PHASEUTILS_CPU_BAD_ARGUMENT;
        } else {
            std::vector<std::ptrdiff_t> lead = leads(terms);
            // rows <= ring when it holds them all: then no row waits for one
            std::size_t ring = std::bit_ceil(std::min(rows, lead.size() + 1 + RING_SPARE_ROWS));
            std::vector<T> error(ring * cols);
            std::vector<Progress> progress(rows);
            Dither<T> d{image, out, error.data(), ring - 1, rows, cols, terms, lead,
                        progress.data()};
            int status = phaseutils::pool::parallel_for(rows, dither_row<T>, &d);
            return status == 0 ? PHASEUTILS_CPU_OK : PHASEUTILS_CPU_NO_THREADS;
        }
    } catch (const std::bad_alloc &) {
        return PHASEUTILS_CPU_NO_MEMORY;
    }
}

std::size_t blocks(std::size_t count, std::size_t per_block) {
    return count / per_block + (count % per_block != 0);
}

int pool_status(int status) {
    return status == 0 ? PHASEUTILS_CPU_OK : PHASEUTILS_CPU_NO_THREADS;
}

// a mod b with the sign of b, as np.mod.
double floored_mod(double a, double b) {
    double m = std::fmod(a, b);
    return m != 0.0 && (m < 0.0) != (b < 0.0) ? m + b : m;
}

// x(t), t = sqrt(1 - y), linearly interpolated on `nodes` nodes uniform in t in
// [0, 1]; y is clamped to [0, 1], NaN gives NaN.
double interpolate_inv_sinc(double y, const double *table, std::size_t nodes) {
    if (std::isnan(y)) {
        return y;
    } else {
        std::size_t last = nodes - 1;
        double pos = std::sqrt(1.0 - std::clamp(y, 0.0, 1.0)) * static_cast<double>(last);
        std::size_t node = std::min(static_cast<std::size_t>(pos), last - 1);
        double frac = pos - static_cast<double>(node);
        return table[node] + frac * (table[node + 1] - table[node]);
    }
}

struct InvSinc {
    const double *y;
    std::size_t count;
    const double *table;
    std::size_t nodes;
    double *out;
};

void inv_sinc_task(void *context, std::size_t index) {
    const InvSinc &s = *static_cast<const InvSinc *>(context);
    std::size_t end = std::min(s.count, (index + 1) * ELEMENTS_PER_TASK);
    for (std::size_t i = index * ELEMENTS_PER_TASK; i < end; ++i) {
        s.out[i] = interpolate_inv_sinc(s.y[i], s.table, s.nodes);
    }
}

struct PhaseAmplitude {
    const double *amp;
    const double *phase;
    const float *grat;
    std::size_t count;
    const double *table;
    std::size_t nodes;
    double peak;
    double cal;
    std::uint8_t *out;
};

void phase_amplitude_task(void *context, std::size_t index) {
    const PhaseAmplitude &p = *static_cast<const PhaseAmplitude *>(context);
    std::size_t end = std::min(p.count, (index + 1) * ELEMENTS_PER_TASK);
    for (std::size_t i = index * ELEMENTS_PER_TASK; i < end; ++i) {
        // Bolduc et al. eq. 4: M = 1 + sinc^-1(A) / pi
        double depth = 1.0 + interpolate_inv_sinc(p.amp[i] / p.peak, p.table, p.nodes) / PI;
        // eq. 9 with F = phase - pi M
        double arg = p.phase[i] - PI * depth + TWO_PI * static_cast<double>(p.grat[i]);
        double psi = depth * floored_mod(arg, TWO_PI) / TWO_PI;
        p.out[i] = std::isnan(psi) ? std::uint8_t{0}
                                   : static_cast<std::uint8_t>(std::nearbyint(psi * p.cal));
    }
}

struct PhaseOnly {
    const double *phase;
    const float *grat;
    std::size_t count;
    double cal;
    std::uint8_t *out;
};

void phase_only_task(void *context, std::size_t index) {
    const PhaseOnly &p = *static_cast<const PhaseOnly *>(context);
    std::size_t end = std::min(p.count, (index + 1) * ELEMENTS_PER_TASK);
    for (std::size_t i = index * ELEMENTS_PER_TASK; i < end; ++i) {
        // the product is rounded to float32, as numpy's float * float32 array
        float shift = static_cast<float>(TWO_PI) * p.grat[i];
        double shown = floored_mod(p.phase[i] + static_cast<double>(shift), TWO_PI);
        p.out[i] = std::isfinite(shown)
                       ? static_cast<std::uint8_t>(shown / TWO_PI * p.cal)
                       : std::uint8_t{0};
    }
}

struct Grating {
    std::size_t rows;
    std::size_t cols;
    double c;  // cos of the angle
    double s;  // sin of the angle
    double pitch;
    float *out;
};

void grating_task(void *context, std::size_t index) {
    const Grating &g = *static_cast<const Grating *>(context);
    std::size_t end = std::min(g.rows, (index + 1) * ROWS_PER_TASK);
    for (std::size_t i = index * ROWS_PER_TASK; i < end; ++i) {
        for (std::size_t j = 0; j < g.cols; ++j) {
            double along = g.c * static_cast<double>(i) + g.s * static_cast<double>(j);
            g.out[i * g.cols + j] =
                static_cast<float>(floored_mod(along, g.pitch) / g.pitch);
        }
    }
}

}  // namespace

extern "C" {

int phaseutils_cpu_inv_sinc(const double *y, size_t count, const double *table,
                            size_t nodes, double *out) {
    if (y == nullptr || table == nullptr || out == nullptr || nodes < 2) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        InvSinc s{y, count, table, nodes, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(count, ELEMENTS_PER_TASK), inv_sinc_task, &s));
    }
}

int phaseutils_cpu_phase_amplitude(const double *amp, const double *phase, const float *grat,
                                   size_t count, const double *table, size_t nodes,
                                   double peak, double cal, uint8_t *out) {
    if (amp == nullptr || phase == nullptr || grat == nullptr || table == nullptr ||
        out == nullptr || nodes < 2) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        PhaseAmplitude p{amp, phase, grat, count, table, nodes, peak, cal, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(count, ELEMENTS_PER_TASK), phase_amplitude_task, &p));
    }
}

int phaseutils_cpu_phase_only(const double *phase, const float *grat, size_t count,
                              double cal, uint8_t *out) {
    if (phase == nullptr || grat == nullptr || out == nullptr) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        PhaseOnly p{phase, grat, count, cal, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(count, ELEMENTS_PER_TASK), phase_only_task, &p));
    }
}

int phaseutils_cpu_grating(size_t rows, size_t cols, double theta, double pitch, float *out) {
    if (out == nullptr) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        double angle = PI / DEGREES_PER_HALF_TURN * theta;
        Grating g{rows, cols, std::cos(angle), std::sin(angle), pitch, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(rows, ROWS_PER_TASK), grating_task, &g));
    }
}

int phaseutils_cpu_error_diffusion_f32(const float *image, size_t rows, size_t cols,
                                       const int32_t *diffusion_map, size_t entries,
                                       float *out) {
    return error_diffusion(image, rows, cols, diffusion_map, entries, out);
}

int phaseutils_cpu_error_diffusion_f64(const double *image, size_t rows, size_t cols,
                                       const int32_t *diffusion_map, size_t entries,
                                       double *out) {
    return error_diffusion(image, rows, cols, diffusion_map, entries, out);
}

}  // extern "C"
