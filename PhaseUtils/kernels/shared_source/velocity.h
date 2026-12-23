// The velocity kernels on a device, for PhaseUtils/kernels/velocity.py: the
// float32 phase gradient and longitudinal projection of
// native/cpu/velocity.cpp, and its Bessel sums in REAL (binary64 on CUDA,
// float32 on Metal). Each *_one function is a kernel's body for thread i.
// Written against the dialect words of PhaseUtils/kernels/device.py.
//
// Indices are int: kernels/velocity.py keeps a launch's threads and a plane's
// points to LIMIT (2^31 - 1). A second plane is reached through its pointer,
// as plane + i overflows an int past 2^30 points a plane.

#define VELOCITY_PI 3.14159265358979323846f
#define VELOCITY_TWO_PI 6.28318530717958647692f

// A complex64 element and its parts (MLX's complex64_t, CUDA's float2).
#ifdef PHASEUTILS_METAL
typedef complex64_t velocity_complex;
#define VELOCITY_RE(z) ((z).real)
#define VELOCITY_IM(z) ((z).imag)
#else
typedef float2 velocity_complex;
#define VELOCITY_RE(z) ((z).x)
#define VELOCITY_IM(z) ((z).y)
#endif

// The step from phase a to b as np.unwrap takes it (native/cpu/velocity.cpp).
DEVICE float velocity_wrapped(float step) {
    return fabs(step) > VELOCITY_PI ? step - VELOCITY_TWO_PI * rint(step / VELOCITY_TWO_PI)
                                    : step;
}

// 0 at a node, signed zeros included, as the CPU's angle_rows: Metal's fast
// atan2(0, 0) is NaN
DEVICE float velocity_angle(velocity_complex z) {
    float re = VELOCITY_RE(z), im = VELOCITY_IM(z);
    return (re == 0.0f && im == 0.0f) ? 0.0f : atan2(im, re);
}

// The phase at flat index j: of the field if it is not null, else of phase.
DEVICE float velocity_phase_at(GLOBAL const velocity_complex *field,
                               GLOBAL const float *phase, int j) {
    return field ? velocity_angle(field[j]) : phase[j];
}

// np.gradient's derivative of the unwrapped phase at point j of a line of n
// points, base its first point's flat index, stride the next one's offset.
DEVICE float velocity_derivative(GLOBAL const velocity_complex *field,
                                 GLOBAL const float *phase, int base, int j, int n,
                                 int stride, float scale) {
    float here = velocity_phase_at(field, phase, base + j * stride);
    if (j == 0) {
        return velocity_wrapped(velocity_phase_at(field, phase, base + stride) - here) * scale;
    } else if (j == n - 1) {
        return velocity_wrapped(here - velocity_phase_at(field, phase, base + (j - 1) * stride)) *
               scale;
    } else {
        float before = velocity_phase_at(field, phase, base + (j - 1) * stride);
        float after = velocity_phase_at(field, phase, base + (j + 1) * stride);
        return 0.5f * (velocity_wrapped(here - before) + velocity_wrapped(after - here)) * scale;
    }
}

// size = {rows, cols, weighted}, scale = {1 / dx}; out (2, rows, cols).
DEVICE void velocity_gradient(int i, GLOBAL const velocity_complex *field,
                              GLOBAL const float *phase, GLOBAL const int *size,
                              GLOBAL const float *scale, GLOBAL float *out) {
    int rows = size[0], cols = size[1];
    GLOBAL float *out_y = out + rows * cols;
    int r = i / cols, c = i - r * cols;
    float vx = velocity_derivative(field, phase, r * cols, c, cols, 1, scale[0]);
    float vy = velocity_derivative(field, phase, c, r, rows, cols, scale[0]);
    if (field && size[2]) {
        float re = VELOCITY_RE(field[i]), im = VELOCITY_IM(field[i]);
        float amplitude = sqrt(re * re + im * im);
        vx *= amplitude;
        vy *= amplitude;
    }
    out[i] = vx;
    out_y[i] = vy;
}

DEVICE void phase_gradient_one(int i, GLOBAL const float *phase, GLOBAL const int *size,
                               GLOBAL const float *scale, GLOBAL float *out) {
    velocity_gradient(i, 0, phase, size, scale, out);
}

DEVICE void field_gradient_one(int i, GLOBAL const velocity_complex *field,
                               GLOBAL const int *size, GLOBAL const float *scale,
                               GLOBAL float *out) {
    velocity_gradient(i, field, 0, size, scale, out);
}

// numpy's fftfreq(n)[j], in cycles a point.
DEVICE float velocity_frequency(int j, int n) {
    return (float)(j <= (n - 1) / 2 ? j : j - n) / (float)n;
}

// spectrum and out (2, rows, cols / 2 + 1); size = {rows, cols}: out is the
// part of spectrum along k, 0 at k = 0 (native/cpu/velocity.cpp).
DEVICE void longitudinal_one(int i, GLOBAL const velocity_complex *spectrum,
                             GLOBAL const int *size, GLOBAL velocity_complex *out) {
    int rows = size[0], cols = size[1], halves = cols / 2 + 1;
    int r = i / halves, c = i - r * halves, plane = rows * halves;
    GLOBAL const velocity_complex *spectrum_y = spectrum + plane;
    GLOBAL velocity_complex *out_y = out + plane;
    float kx = (float)c / (float)cols, ky = velocity_frequency(r, rows);
    float k2 = kx * kx + ky * ky;
    velocity_complex x = spectrum[i], y = spectrum_y[i];
    float re = 0.0f, im = 0.0f;
    if (k2 > 0.0f) {
        re = (kx * VELOCITY_RE(x) + ky * VELOCITY_RE(y)) / k2;
        im = (kx * VELOCITY_IM(x) + ky * VELOCITY_IM(y)) / k2;
    }
    VELOCITY_RE(out[i]) = kx * re;
    VELOCITY_IM(out[i]) = kx * im;
    VELOCITY_RE(out_y[i]) = ky * re;
    VELOCITY_IM(out_y[i]) = ky * im;
}

// corr (rows, cols), zero lag at (rows / 2, cols / 2); size = {rows, cols,
// folded rows, folded cols}: folded[a, b] sums corr over the lags (+-a, +-b)
// inside it, each once.
DEVICE void fold_one(int i, GLOBAL const REAL *corr, GLOBAL const int *size,
                     GLOBAL REAL *folded) {
    int rows = size[0], cols = size[1], fcols = size[3];
    int a = i / fcols, b = i - a * fcols, cy = rows / 2, cx = cols / 2;
    REAL sum = 0;
    for (int sa = -1; sa <= 1; sa += 2) {
        int r = cy + sa * a;
        if ((sa < 0 && a == 0) || r < 0 || r >= rows) {
            continue;
        }
        for (int sb = -1; sb <= 1; sb += 2) {
            int c = cx + sb * b;
            if ((sb < 0 && b == 0) || c < 0 || c >= cols) {
                continue;
            }
            sum += corr[r * cols + c];
        }
    }
    folded[i] = sum;
}

#ifdef PHASEUTILS_CUDA
DEVICE REAL velocity_j0(REAL x) { return j0(x); }
#else
// Cephes' j0f (Release 2.2, S. L. Moshier; scipy's cephes is BSD-licensed):
// absolute error 1.3e-7 on [0, 2], 1.9e-7 on [2, 32], then the argument's
// float32 rounding.
DEVICE float velocity_polynomial(float x, constant const float *coef, int n) {
    float sum = coef[0];
    for (int j = 1; j <= n; ++j) {
        sum = sum * x + coef[j];
    }
    return sum;
}

constant const float VELOCITY_J0_MO[8] = {
    -6.838999669318810E-002f, 1.864949361379502E-001f, -2.145007480346739E-001f,
    1.197549369473540E-001f, -3.560281861530129E-003f, -4.969382655296620E-002f,
    -3.355424622293709E-006f, 7.978845717621440E-001f};
constant const float VELOCITY_J0_PH[8] = {
    3.242077816988247E+001f, -3.630592630518434E+001f, 1.756221482109099E+001f,
    -4.974978466280903E+000f, 1.001973420681837E+000f, -1.939906941791308E-001f,
    6.490598792654666E-002f, -1.249992184872738E-001f};
constant const float VELOCITY_J0_JP[5] = {
    -6.068350350393235E-008f, 6.388945720783375E-006f, -3.969646342510940E-004f,
    1.332913422519003E-002f, -1.729150680240724E-001f};
#define VELOCITY_J0_DR1 5.78318596294678452118f
#define VELOCITY_PI_4 0.78539816339744830962f

DEVICE float velocity_j0(float x) {
    x = fabs(x);
    if (x <= 2.0f) {
        float z = x * x;
        if (x < 1.0e-3f) {
            return 1.0f - 0.25f * z;
        } else {
            return (z - VELOCITY_J0_DR1) * velocity_polynomial(z, VELOCITY_J0_JP, 4);
        }
    }
    float q = 1.0f / x;
    float modulus = sqrt(q) * velocity_polynomial(q, VELOCITY_J0_MO, 7);
    float phase = q * velocity_polynomial(q * q, VELOCITY_J0_PH, 7) - VELOCITY_PI_4;
    return modulus * cos(phase + x);
}
#endif

// partial (k count, chunks): thread (w, t) sums folded[j] J0(kd[w] |lag j|)
// over the folded lags j of chunk t; size = {folded rows, folded cols,
// chunks, lags a chunk}. |lag|^2 is a REAL: a * a overflows an int from a
// lag of 46341.
DEVICE void bessel_one(int i, GLOBAL const REAL *folded, GLOBAL const REAL *kd,
                       GLOBAL const int *size, GLOBAL REAL *partial) {
    int fcols = size[1], chunks = size[2], per = size[3];
    int lags = size[0] * fcols;
    int w = i / chunks, t = i - w * chunks;
    int last = min(lags, (t + 1) * per);
    REAL k = kd[w], sum = 0;
    for (int j = t * per; j < last; ++j) {
        int a = j / fcols, b = j - a * fcols;
        sum += folded[j] * velocity_j0(k * sqrt((REAL)a * a + (REAL)b * b));
    }
    partial[i] = sum;
}
