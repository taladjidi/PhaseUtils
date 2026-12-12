// The contrast kernels of include/phaseutils_cpu.h, for
// PhaseUtils/kernels/contrast.py: an off-axis interferogram's frame to float,
// its spectrum's band about the carrier, the band's moments, a field's
// rotation and its phase. Each runs on the library's pool, a task a block of
// rows (or of elements), and writes only its own outputs.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

#include "phaseutils_cpu.h"
#include "pool.h"

namespace {

// Rows a task takes: 8 rows of a 4K frame are 60 KiB of uint16, against which
// the pool's atomic counter is lost.
constexpr std::size_t ROWS_PER_TASK = 8;
// Elements a task takes in the flat kernels (angle, rotate): 64 Ki complex64,
// 512 KiB.
constexpr std::size_t ELEMENTS_PER_TASK = 65536;
// The moments of a band, PHASEUTILS_CPU_MOMENTS: sum |S|, sum |S| du, sum |S| dv.
constexpr std::size_t MOMENTS = 3;

std::size_t blocks(std::size_t count, std::size_t per_block) {
    return count / per_block + (count % per_block != 0);
}

int pool_status(int status) {
    return status == 0 ? PHASEUTILS_CPU_OK : PHASEUTILS_CPU_NO_THREADS;
}

// The signed frequency of index k of an n-point DFT, numpy's fftfreq times n.
std::int64_t frequency(std::size_t k, std::size_t n) {
    std::int64_t signed_k = static_cast<std::int64_t>(k);
    return k < (n + 1) / 2 ? signed_k : signed_k - static_cast<std::int64_t>(n);
}

// k modulo n, in [0, n).
std::size_t wrap(std::int64_t k, std::size_t n) {
    std::int64_t m = static_cast<std::int64_t>(n);
    return static_cast<std::size_t>(((k % m) + m) % m);
}

struct RealFrame {
    const std::uint16_t *frame;
    std::size_t planes, rows, cols, plane_stride, row_stride;
    const float *inverse;  // rows x cols, or null
    float *out;
};

void real_frame_task(void *context, std::size_t index) {
    const RealFrame &f = *static_cast<const RealFrame *>(context);
    std::size_t total = f.planes * f.rows;
    for (std::size_t line = index * ROWS_PER_TASK;
         line < total && line < (index + 1) * ROWS_PER_TASK; ++line) {
        std::size_t plane = line / f.rows, r = line % f.rows;
        const std::uint16_t *in = f.frame + plane * f.plane_stride + r * f.row_stride;
        float *out = f.out + line * f.cols;
        if (f.inverse == nullptr) {
            for (std::size_t c = 0; c < f.cols; ++c) {
                out[c] = static_cast<float>(in[c]);
            }
        } else {
            const float *inverse = f.inverse + r * f.cols;
            for (std::size_t c = 0; c < f.cols; ++c) {
                out[c] = static_cast<float>(in[c]) * inverse[c];
            }
        }
    }
}

struct Demodulation {
    const float *spectrum;  // planes x rows x cols complex64, interleaved
    std::size_t planes, rows, cols, out_rows, out_cols;
    std::int64_t carrier_row, carrier_col, limit;
    float scale;
    float *out;  // planes x out_rows x out_cols complex64
};

void demodulate_task(void *context, std::size_t index) {
    const Demodulation &d = *static_cast<const Demodulation *>(context);
    std::size_t total = d.planes * d.out_rows;
    for (std::size_t line = index * ROWS_PER_TASK;
         line < total && line < (index + 1) * ROWS_PER_TASK; ++line) {
        std::size_t plane = line / d.out_rows, u = line % d.out_rows;
        std::int64_t du = frequency(u, d.out_rows);
        const float *source = d.spectrum + 2 * (plane * d.rows +
                                                 wrap(d.carrier_row + du, d.rows)) *
                                               d.cols;
        float *out = d.out + 2 * line * d.out_cols;
        for (std::size_t v = 0; v < d.out_cols; ++v) {
            std::int64_t dv = frequency(v, d.out_cols);
            if (du * du + dv * dv < d.limit) {
                const float *s = source + 2 * wrap(d.carrier_col + dv, d.cols);
                out[2 * v] = d.scale * s[0];
                out[2 * v + 1] = d.scale * s[1];
            } else {
                out[2 * v] = 0.0f;
                out[2 * v + 1] = 0.0f;
            }
        }
    }
}

struct Moments {
    const float *spectrum;
    std::size_t planes, rows, cols;
    double *partial;  // MOMENTS per row
};

void moments_task(void *context, std::size_t index) {
    const Moments &m = *static_cast<const Moments *>(context);
    std::size_t total = m.planes * m.rows;
    for (std::size_t line = index * ROWS_PER_TASK;
         line < total && line < (index + 1) * ROWS_PER_TASK; ++line) {
        double weight = 0.0, along_cols = 0.0;
        const float *row = m.spectrum + 2 * line * m.cols;
        for (std::size_t v = 0; v < m.cols; ++v) {
            float re = row[2 * v], im = row[2 * v + 1];
            double magnitude = std::sqrt(re * re + im * im);
            weight += magnitude;
            along_cols += magnitude * static_cast<double>(frequency(v, m.cols));
        }
        double du = static_cast<double>(frequency(line % m.rows, m.rows));
        m.partial[MOMENTS * line] = weight;
        m.partial[MOMENTS * line + 1] = weight * du;
        m.partial[MOMENTS * line + 2] = along_cols;
    }
}

struct Rotation {
    float *field;
    std::size_t planes, count;
    const float *rotation;  // one complex64 a plane
};

void rotate_task(void *context, std::size_t index) {
    const Rotation &r = *static_cast<const Rotation *>(context);
    std::size_t total = r.planes * r.count;
    for (std::size_t k = index * ELEMENTS_PER_TASK;
         k < total && k < (index + 1) * ELEMENTS_PER_TASK; ++k) {
        const float *w = r.rotation + 2 * (k / r.count);
        float re = r.field[2 * k], im = r.field[2 * k + 1];
        r.field[2 * k] = re * w[0] - im * w[1];
        r.field[2 * k + 1] = re * w[1] + im * w[0];
    }
}

struct Angle {
    const float *field;
    std::size_t count;
    float *out;
};

void angle_task(void *context, std::size_t index) {
    const Angle &a = *static_cast<const Angle *>(context);
    for (std::size_t k = index * ELEMENTS_PER_TASK;
         k < a.count && k < (index + 1) * ELEMENTS_PER_TASK; ++k) {
        a.out[k] = std::atan2(a.field[2 * k + 1], a.field[2 * k]);
    }
}

}  // namespace

extern "C" {

int phaseutils_cpu_real_frame_u16(const uint16_t *frame, size_t planes, size_t rows,
                                  size_t cols, size_t plane_stride, size_t row_stride,
                                  const float *inverse, float *out) {
    if (frame == nullptr || out == nullptr || row_stride < cols ||
        (planes > 1 && plane_stride < rows * row_stride)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        RealFrame f{frame, planes, rows, cols, plane_stride, row_stride, inverse, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(planes * rows, ROWS_PER_TASK), real_frame_task, &f));
    }
}

int phaseutils_cpu_demodulate_c64(const float *spectrum, size_t planes, size_t rows,
                                  size_t cols, size_t image_cols, int64_t carrier_row,
                                  int64_t carrier_col, int64_t limit, size_t out_rows,
                                  size_t out_cols, float *out) {
    if (spectrum == nullptr || out == nullptr || rows == 0 || cols == 0 ||
        image_cols == 0 || out_rows == 0 || out_cols == 0) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        float scale = static_cast<float>(static_cast<double>(out_rows * out_cols) /
                                         static_cast<double>(rows * image_cols));
        Demodulation d{spectrum,    planes,      rows,  cols,  out_rows, out_cols,
                       carrier_row, carrier_col, limit, scale, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(planes * out_rows, ROWS_PER_TASK), demodulate_task, &d));
    }
}

int phaseutils_cpu_band_moments_c64(const float *spectrum, size_t planes, size_t rows,
                                    size_t cols, double *moments) {
    if (spectrum == nullptr || moments == nullptr || rows == 0 || cols == 0) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        try {
            std::vector<double> partial(MOMENTS * planes * rows);
            Moments m{spectrum, planes, rows, cols, partial.data()};
            int status = phaseutils::pool::parallel_for(
                blocks(planes * rows, ROWS_PER_TASK), moments_task, &m);
            for (std::size_t p = 0; p < planes; ++p) {
                for (std::size_t k = 0; k < MOMENTS; ++k) {
                    double sum = 0.0;
                    for (std::size_t r = 0; r < rows; ++r) {
                        sum += partial[MOMENTS * (p * rows + r) + k];
                    }
                    moments[MOMENTS * p + k] = sum;
                }
            }
            return pool_status(status);
        } catch (const std::bad_alloc &) {
            return PHASEUTILS_CPU_NO_MEMORY;
        }
    }
}

int phaseutils_cpu_rotate_c64(float *field, size_t planes, size_t count,
                              const float *rotation) {
    if (field == nullptr || rotation == nullptr) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        Rotation r{field, planes, count, rotation};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(planes * count, ELEMENTS_PER_TASK), rotate_task, &r));
    }
}

int phaseutils_cpu_angle_c64(const float *field, size_t count, float *out) {
    if (field == nullptr || out == nullptr) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else {
        Angle a{field, count, out};
        return pool_status(phaseutils::pool::parallel_for(
            blocks(count, ELEMENTS_PER_TASK), angle_task, &a));
    }
}

}  // extern "C"
