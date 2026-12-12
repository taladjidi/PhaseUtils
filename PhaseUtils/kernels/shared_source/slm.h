/* SLM.py's device kernels (PhaseUtils/kernels/slm.py launches them), written
   once for CUDA and Metal against the words of kernels/device.py. They
   compute in float32 on both. */

#ifdef PHASEUTILS_CUDA
#define SLM_RINT(v) rintf(v)
#define SLM_FLOOR(v) floorf(v)
#define SLM_SQRT(v) sqrtf(v)
#define SLM_NAN __int_as_float(0x7FC00000)
#define SLM_ISNAN(v) isnan(v)
#else
#define SLM_RINT(v) metal::rint(v)
#define SLM_FLOOR(v) metal::floor(v)
#define SLM_SQRT(v) metal::sqrt(v)
#define SLM_NAN NAN
#define SLM_ISNAN(v) metal::isnan(v)
#endif

#define SLM_PI 3.14159265358979323846f
#define SLM_TWO_PI 6.28318530717958647692f

/* x in [-pi, 0] with sin(x)/x = y, y clamped to [0, 1], NaN for NaN: the
   linear interpolation in t = sqrt(1 - y) of SLM.py's INV_SINC_X, `nodes`
   values at t = k / (nodes - 1). */
DEVICE float slm_inv_sinc(float y, GLOBAL const float *table, int nodes) {
    if (SLM_ISNAN(y)) {
        return SLM_NAN;
    }
    int last = nodes - 1;
    float pos = SLM_SQRT(1.0f - fmin(fmax(y, 0.0f), 1.0f)) * (float)last;
    int node = min((int)pos, last - 1);
    float frac = pos - (float)node;
    return table[node] + frac * (table[node + 1] - table[node]);
}

/* a mod 2 pi, in [0, 2 pi]. */
DEVICE float slm_mod_two_pi(float a) {
    return a - SLM_TWO_PI * SLM_FLOOR(a / SLM_TWO_PI);
}

/* inv_sinc of y[i] into x[i]; size = {nodes}. */
DEVICE void inv_sinc(int i, GLOBAL const float *y, GLOBAL const float *table,
                     GLOBAL const int *size, GLOBAL float *x) {
    x[i] = slm_inv_sinc(y[i], table, size[0]);
}

/* Bolduc et al. (2013) eq. 4 and 9 at pixel i, as SLM.py's _phase_amplitude:
   M = 1 + inv_sinc(amp / (peak + eps)) / pi, psi = M ((phase - pi M + 2 pi
   grat) mod 2 pi) / 2 pi, out = rint(psi cal) (0 for a NaN amplitude).
   params = {peak, eps, cal}; size = {nodes}. */
DEVICE void phase_amplitude(int i, GLOBAL const float *amp, GLOBAL const float *phase,
                            GLOBAL const float *grat, GLOBAL const float *table,
                            GLOBAL const float *params, GLOBAL const int *size,
                            GLOBAL unsigned char *out) {
    float x = slm_inv_sinc(amp[i] / (params[0] + params[1]), table, size[0]);
    float depth = 1.0f + x / SLM_PI;
    float arg = phase[i] - SLM_PI * depth + SLM_TWO_PI * grat[i];
    float psi = depth * slm_mod_two_pi(arg) / SLM_TWO_PI;
    out[i] = SLM_ISNAN(psi) ? (unsigned char)0 : (unsigned char)SLM_RINT(psi * params[2]);
}

/* floor(((phase + 2 pi grat) mod 2 pi) / 2 pi cal) at pixel i; params = {cal}. */
DEVICE void phase_only(int i, GLOBAL const float *phase, GLOBAL const float *grat,
                       GLOBAL const float *params, GLOBAL unsigned char *out) {
    float shown = slm_mod_two_pi(phase[i] + SLM_TWO_PI * grat[i]) / SLM_TWO_PI;
    out[i] = (unsigned char)SLM_FLOOR(fmin(shown, 1.0f) * params[0]);
}
