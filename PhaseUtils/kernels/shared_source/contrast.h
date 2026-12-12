// contrast's per-frame steps on a device, for PhaseUtils/kernels/contrast.py:
// native/cpu/contrast.cpp's real frame, band and phase, one thread an output
// element. Each *_one function is a kernel's body for thread i (a flat C
// index). Written against the dialect words of PhaseUtils/kernels/device.py;
// float32 and complex64 on both dialects.
//
// band = {rows, cols, image_cols, carrier_row, carrier_col, limit, out_rows,
// out_cols} (int32): the rfft2 spectrum's shape, the image's columns, the
// carrier's bin, the band's bound (du du + dv dv < limit) and the output's
// shape (native/cpu/include/phaseutils_cpu.h, phaseutils_cpu_demodulate_c64).

#ifdef PHASEUTILS_METAL
#define CONTRAST_U16 uint16_t
#define CONTRAST_COMPLEX complex64_t
#define CONTRAST_INDEX long
#define CONTRAST_RE(z) (z).real
#define CONTRAST_IM(z) (z).imag
#define CONTRAST_MAKE(re, im) complex64_t((re), (im))
#define CONTRAST_ATAN2(y, x) precise::atan2((y), (x))
#else
#define CONTRAST_U16 unsigned short
#define CONTRAST_COMPLEX float2
#define CONTRAST_INDEX long long
#define CONTRAST_RE(z) (z).x
#define CONTRAST_IM(z) (z).y
#define CONTRAST_MAKE(re, im) make_float2((re), (im))
#define CONTRAST_ATAN2(y, x) atan2f((y), (x))
#endif

// The signed frequency of index k of an n-point DFT (numpy's fftfreq(n) n).
DEVICE int contrast_frequency(int k, int n) {
    return k < (n + 1) / 2 ? k : k - n;
}

// k modulo n, in [0, n).
DEVICE int contrast_wrap(int k, int n) {
    int m = k % n;
    return m < 0 ? m + n : m;
}

// out[i] = frame[i] as a float.
DEVICE void real_frame_one(int i, GLOBAL const CONTRAST_U16 *frame, GLOBAL float *out) {
    out[i] = (float)frame[i];
}

// out[i] = frame[i] as a float times the reference's inverse amplitude at
// its pixel (inverse: one plane, size elements; size = {pixels}).
DEVICE void referenced_frame_one(int i, GLOBAL const CONTRAST_U16 *frame,
                                 GLOBAL const float *inverse, GLOBAL const int *size,
                                 GLOBAL float *out) {
    out[i] = (float)frame[i] * inverse[i % size[0]];
}

// The band about the carrier of a stack's rfft2 spectrum, in an inverse DFT's
// order, scaled so that the inverse DFT over the output's size is the field.
DEVICE void demodulate_one(int i, GLOBAL const CONTRAST_COMPLEX *spectrum,
                           GLOBAL const int *band, GLOBAL CONTRAST_COMPLEX *out) {
    int rows = band[0], cols = band[1], image_cols = band[2];
    int out_rows = band[6], out_cols = band[7];
    int plane_size = out_rows * out_cols;
    int plane = i / plane_size, k = i % plane_size;
    int du = contrast_frequency(k / out_cols, out_rows);
    int dv = contrast_frequency(k % out_cols, out_cols);
    if (du * du + dv * dv < band[5]) {
        CONTRAST_INDEX at = ((CONTRAST_INDEX)plane * rows +
                             contrast_wrap(band[3] + du, rows)) * cols +
                            contrast_wrap(band[4] + dv, cols);
        float scale = (float)plane_size / ((float)rows * (float)image_cols);
        CONTRAST_COMPLEX s = spectrum[at];
        out[i] = CONTRAST_MAKE(scale * CONTRAST_RE(s), scale * CONTRAST_IM(s));
    } else {
        out[i] = CONTRAST_MAKE(0.0f, 0.0f);
    }
}

// out[i] = the argument of field[i].
DEVICE void angle_one(int i, GLOBAL const CONTRAST_COMPLEX *field, GLOBAL float *out) {
    out[i] = CONTRAST_ATAN2(CONTRAST_IM(field[i]), CONTRAST_RE(field[i]));
}
