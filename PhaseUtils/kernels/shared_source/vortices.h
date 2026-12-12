// detect_vortices on a device, for PhaseUtils/kernels/vortices.py: each
// plaquette's winding and box mask (vortex_plaquette, one thread a plaquette,
// native/cpu/vortices.cpp's rule bit for bit), then each vortex found placed
// at the zero of its plaquette's bilinear interpolant (vortex_place, one
// thread a vortex). From NLSE 2c34fb64 NLSE/kernels/shared_source/vortices.h.
// Written against the dialect words of PhaseUtils/kernels/device.py; the
// field is complex64 (float pairs), positions are REAL.
//
// The list's columns (VORTEX_PLANE ...) are kernels/vortices.py's PLANE,
// PLAQUETTE, CHARGE and COLUMNS; a row's corners are VORTEX_CORNER_REALS
// floats, its four corners' (re, im) in path order.

#define VORTEX_PLANE 0
#define VORTEX_PLAQUETTE 1
#define VORTEX_CHARGE 2
#define VORTEX_COLUMNS 3
#define VORTEX_CORNER_REALS 8
// vortex_plaquette's params: rows, cols, half_rows, half_cols, capacity,
// periodic; vortex_place's size: rows, cols.
#define VORTEX_ROWS 0
#define VORTEX_COLS 1
#define VORTEX_HALF_ROWS 2
#define VORTEX_HALF_COLS 3
#define VORTEX_CAPACITY 4
#define VORTEX_PERIODIC 5
// Where a plaquette whose interpolant has no usable zero puts its vortex: its
// centre (PhaseUtils/kernels/vortices.py CENTRE).
#define VORTEX_CENTRE 0.5

#ifdef PHASEUTILS_METAL
// Metal contracts a * b + c into a fused multiply-add unless told not to;
// the CPU never does (-ffp-contract=off), and the box sums must be its.
#pragma METAL fp contract(off)
#define VORTEX_FIELD complex64_t
#define VORTEX_RE(z) ((z).real)
#define VORTEX_IM(z) ((z).imag)
// MLX makes every output of an atomic launch atomic.
#define VORTEX_INT_OUT GLOBAL atomic<int>
#define VORTEX_FLOAT_OUT GLOBAL atomic<float>
#define VORTEX_INT64 long
DEVICE float vortex_mul(float a, float b) { return a * b; }
DEVICE float vortex_add(float a, float b) { return a + b; }
DEVICE int vortex_reserve(VORTEX_INT_OUT *count) {
    return atomic_fetch_add_explicit(count, 1, memory_order_relaxed);
}
DEVICE void vortex_put_int(VORTEX_INT_OUT *out, int k, int value) {
    atomic_store_explicit(out + k, value, memory_order_relaxed);
}
DEVICE void vortex_put_float(VORTEX_FLOAT_OUT *out, int k, float value) {
    atomic_store_explicit(out + k, value, memory_order_relaxed);
}
#else
#define VORTEX_FIELD float2
#define VORTEX_RE(z) ((z).x)
#define VORTEX_IM(z) ((z).y)
#define VORTEX_INT_OUT int
#define VORTEX_FLOAT_OUT float
#define VORTEX_INT64 long long
// Rounded products and sums, never fused (NVRTC fuses by default).
DEVICE float vortex_mul(float a, float b) { return __fmul_rn(a, b); }
DEVICE float vortex_add(float a, float b) { return __fadd_rn(a, b); }
DEVICE int vortex_reserve(VORTEX_INT_OUT *count) { return atomicAdd(count, 1); }
DEVICE void vortex_put_int(VORTEX_INT_OUT *out, int k, int value) { out[k] = value; }
DEVICE void vortex_put_float(VORTEX_FLOAT_OUT *out, int k, float value) {
    out[k] = value;
}
#endif

// The winding the edge a -> b adds about 0: +1 up across the positive real
// axis, -1 down, from two rounded products compared, never subtracted.
DEVICE int vortex_crossing(VORTEX_FIELD a, VORTEX_FIELD b) {
    float ab = vortex_mul(VORTEX_RE(a), VORTEX_IM(b));
    float ba = vortex_mul(VORTEX_IM(a), VORTEX_RE(b));
    if (VORTEX_IM(a) <= 0 && VORTEX_IM(b) > 0 && ab > ba) {
        return 1;
    } else if (VORTEX_IM(b) <= 0 && VORTEX_IM(a) > 0 && ab < ba) {
        return -1;
    } else {
        return 0;
    }
}

// Whether |A|^2 averaged over the box about plaquette (r, c) of plane P
// reaches least: the box's rows r - half_rows + 1 to r + half_rows, wrapped
// if periodic, else clipped to the plane (likewise its columns); summed in
// float row by row, stopping once the sum reaches least x the box's points
// (rounded to float from REAL). least <= 0 keeps every winding unread; NaN
// none.
DEVICE bool vortex_bright(GLOBAL const VORTEX_FIELD *P, GLOBAL const int *params,
                          int r, int c, REAL least) {
    if (least <= 0) {
        return true;
    }
    int rows = params[VORTEX_ROWS], cols = params[VORTEX_COLS];
    int row = r + 1 - params[VORTEX_HALF_ROWS], end_row = r + 1 + params[VORTEX_HALF_ROWS];
    int col = c + 1 - params[VORTEX_HALF_COLS], end_col = c + 1 + params[VORTEX_HALF_COLS];
    if (params[VORTEX_PERIODIC] != 0) {
        row += row < 0 ? rows : 0;
        col += col < 0 ? cols : 0;
        end_row = row + 2 * params[VORTEX_HALF_ROWS];
        end_col = col + 2 * params[VORTEX_HALF_COLS];
    } else {
        row = row < 0 ? 0 : row;
        col = col < 0 ? 0 : col;
        end_row = end_row > rows ? rows : end_row;
        end_col = end_col > cols ? cols : end_col;
    }
    float target = (float)(least * (REAL)((end_row - row) * (end_col - col)));
    float sum = 0;
    for (int i = row, y = row; i < end_row && !(sum >= target); ++i) {
        for (int j = col, x = col; j < end_col; ++j) {
            VORTEX_FIELD v = P[y * cols + x];
            sum = vortex_add(sum, vortex_add(vortex_mul(VORTEX_RE(v), VORTEX_RE(v)),
                                             vortex_mul(VORTEX_IM(v), VORTEX_IM(v))));
            x = x + 1 == cols ? 0 : x + 1;
        }
        y = y + 1 == rows ? 0 : y + 1;
    }
    return sum >= target;
}

// Plaquette i of a stack of rows x cols planes: its plane, its first corner
// (r, c), and the winding of (r, c) -> (r, c + 1) -> (r + 1, c + 1) ->
// (r + 1, c) -> (r, c), whose last row and column wrap to the first; counter-
// clockwise in (x, y), the row being y. Off a periodic plane, the plaquettes
// of the last row and column are skipped. A winding vortex_bright keeps takes
// the next slot of total and, under capacity, is written there with its four
// corners: total ends at the true number.
DEVICE void vortex_plaquette(int i, GLOBAL const VORTEX_FIELD *A,
                             GLOBAL const REAL *least, GLOBAL const int *params,
                             VORTEX_INT_OUT *total, VORTEX_INT_OUT *found,
                             VORTEX_FLOAT_OUT *corners) {
    int rows = params[VORTEX_ROWS], cols = params[VORTEX_COLS];
    int plane_size = rows * cols;
    int plane = i / plane_size, plaquette = i - plane * plane_size;
    int r = plaquette / cols, c = plaquette - r * cols;
    bool last = r + 1 == rows || c + 1 == cols;
    if (last && params[VORTEX_PERIODIC] == 0) {
        return;
    }
    int below = r + 1 == rows ? 0 : r + 1, right = c + 1 == cols ? 0 : c + 1;
    GLOBAL const VORTEX_FIELD *P = A + plane * plane_size;
    VORTEX_FIELD path[4] = {P[r * cols + c], P[r * cols + right],
                            P[below * cols + right], P[below * cols + c]};
    int winding = vortex_crossing(path[0], path[1]) + vortex_crossing(path[1], path[2]) +
                  vortex_crossing(path[2], path[3]) + vortex_crossing(path[3], path[0]);
    if (winding == 0 || !vortex_bright(P, params, r, c, least[plane])) {
        return;
    }
    int slot = vortex_reserve(total);
    if (slot < params[VORTEX_CAPACITY]) {
        vortex_put_int(found, VORTEX_COLUMNS * slot + VORTEX_PLANE, plane);
        vortex_put_int(found, VORTEX_COLUMNS * slot + VORTEX_PLAQUETTE, plaquette);
        vortex_put_int(found, VORTEX_COLUMNS * slot + VORTEX_CHARGE, winding);
        for (int k = 0; k < 4; ++k) {
            vortex_put_float(corners, VORTEX_CORNER_REALS * slot + 2 * k,
                             VORTEX_RE(path[k]));
            vortex_put_float(corners, VORTEX_CORNER_REALS * slot + 2 * k + 1,
                             VORTEX_IM(path[k]));
        }
    }
}

// One root u of the interpolant's quadratic (vortex_place), and its v: kept
// in best (u, v, distance^2 off the unit square) if finite and nearer the
// square than best's.
DEVICE void vortex_root(REAL u, REAL z0r, REAL z0i, REAL Br, REAL Bi, REAL Cr,
                        REAL Ci, REAL Dr, REAL Di, PRIVATE REAL *best) {
    REAL Pr = z0r + Br * u, Pi = z0i + Bi * u, Qr = Cr + Dr * u, Qi = Ci + Di * u;
    REAL v = -(Pr * Qr + Pi * Qi) / (Qr * Qr + Qi * Qi);
    REAL cu = fmin(fmax(u, (REAL)0), (REAL)1), cv = fmin(fmax(v, (REAL)0), (REAL)1);
    REAL off = (u - cu) * (u - cu) + (v - cv) * (v - cv);
    if (isfinite(u) && isfinite(v) && off < best[2]) {
        best[0] = cu;
        best[1] = cv;
        best[2] = off;
    }
}

// Vortex i of the list, the order-th row of found and corners (order sorts
// them by plane, then plaquette): its plane, its charge, and its position (x,
// y) = origin + (c + u, r + v) spacing, (u, v) the zero of z0 + B u + C v +
// D u v over the plaquette, z0 ... z3 at (0, 0), (1, 0), (1, 1), (0, 1) in
// (column, row). P = z0 + B u and Q = C + D u are parallel where a u^2 + b u
// + k = 0; of its roots q / a and k / q (the stable pair), the one nearest
// the plaquette, clipped to it, with v = -Re(P Q*) / |Q|^2; with neither
// finite, the centre. The corners are divided by their largest component
// first (the zero is scale invariant; b * b and a * k would over/underflow).
// A far half that wraps to the
// first row or column is placed there. grid: origin x, y, then spacing dx,
// dy; size: rows, cols.
DEVICE void vortex_place(int i, GLOBAL const int *order, GLOBAL const int *found,
                         GLOBAL const float *corners, GLOBAL const REAL *grid,
                         GLOBAL const int *size, GLOBAL REAL *positions,
                         GLOBAL int *charges, GLOBAL VORTEX_INT64 *planes) {
    int slot = order[i], cols = size[VORTEX_COLS];
    int plaquette = found[VORTEX_COLUMNS * slot + VORTEX_PLAQUETTE];
    int r = plaquette / cols, c = plaquette - r * cols;
    GLOBAL const float *z = corners + VORTEX_CORNER_REALS * slot;
    REAL z0r = z[0], z0i = z[1], z1r = z[2], z1i = z[3];
    REAL z2r = z[4], z2i = z[5], z3r = z[6], z3i = z[7];
    REAL s = fmax(fmax(fmax(fabs(z0r), fabs(z0i)), fmax(fabs(z1r), fabs(z1i))),
                  fmax(fmax(fabs(z2r), fabs(z2i)), fmax(fabs(z3r), fabs(z3i))));
    if (s > 0 && s < (REAL)REAL_INF) {
        z0r /= s; z0i /= s; z1r /= s; z1i /= s;
        z2r /= s; z2i /= s; z3r /= s; z3i /= s;
    }
    REAL Br = z1r - z0r, Bi = z1i - z0i, Cr = z3r - z0r, Ci = z3i - z0i;
    REAL Dr = ((z2r - z1r) - z3r) + z0r, Di = ((z2i - z1i) - z3i) + z0i;
    REAL a = Bi * Dr - Br * Di;
    REAL b = (z0i * Dr - z0r * Di) + (Bi * Cr - Br * Ci);
    REAL k = z0i * Cr - z0r * Ci;
    REAL q = -(b + copysign(sqrt(b * b - 4 * a * k), b)) / 2;
    REAL best[3] = {(REAL)VORTEX_CENTRE, (REAL)VORTEX_CENTRE, (REAL)REAL_INF};
    vortex_root(q / a, z0r, z0i, Br, Bi, Cr, Ci, Dr, Di, best);
    vortex_root(k / q, z0r, z0i, Br, Bi, Cr, Ci, Dr, Di, best);
    REAL x = (REAL)c + best[0], y = (REAL)r + best[1];
    x = x >= (REAL)cols ? x - (REAL)cols : x;
    y = y >= (REAL)size[VORTEX_ROWS] ? y - (REAL)size[VORTEX_ROWS] : y;
    positions[2 * i] = grid[0] + x * grid[2];
    positions[2 * i + 1] = grid[1] + y * grid[3];
    charges[i] = found[VORTEX_COLUMNS * slot + VORTEX_CHARGE];
    planes[i] = found[VORTEX_COLUMNS * slot + VORTEX_PLANE];
}
