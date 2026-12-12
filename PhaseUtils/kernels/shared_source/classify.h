// classify_vortices' rule 1 on a device: native/cpu/classify.cpp's rounds on
// a uniform cell grid, one thread a vortex, for PhaseUtils/kernels/classify.py.
// Each *_one function is a kernel's body for thread i. Distances are dx dx +
// dy dy in REAL: binary64 on CUDA, rounded at each operation (__d*_rn, never
// fused), as the CPU does; float32 on Metal, which has no double, so its ties
// and near ties may go otherwise than the CPU's.
// Written against the dialect words of PhaseUtils/kernels/device.py.
//
// Arrays shared by the kernels: pos (n, 2) REAL; sign (n,) -1, 0 or 1;
// partner (n,) or -1; size = {n, cols, rows, shift}; the grid: home (n,) each
// vortex's cell, order (n,) the vortices it holds by cell, spos their
// positions in that order (a walk reads them in a row), first and last
// (cols rows,) each cell's run of order, ring (cols or rows + 1,) REAL: ring
// k's vortices are farther than r once r^2 < ring[k] (kernels/classify.py
// ring_bounds).

#define CLASSIFY_NONE (-1)

#ifdef PHASEUTILS_METAL
DEVICE REAL classify_squared(REAL xi, REAL yi, REAL xj, REAL yj) {
    REAL dx = xi - xj, dy = yi - yj;
    return dx * dx + dy * dy;
}
#else
DEVICE REAL classify_squared(REAL xi, REAL yi, REAL xj, REAL yj) {
    REAL dx = __dsub_rn(xi, xj), dy = __dsub_rn(yi, yj);
    return __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
}
#endif

// The cell of coordinate v along an axis of count cells from v0, of side
// 2^shift / inv; clamped, so that rounding never puts a vortex off the grid.
DEVICE int classify_cell(REAL v, REAL v0, int shift, float inv, int count) {
    float at = floor((float)ldexp(v - v0, -shift) * inv);
    if (!(at >= 0.0f)) {
        return 0;
    } else if (at >= (float)count) {
        return count - 1;
    } else {
        return (int)at;
    }
}

struct ClassifyGrid {
    GLOBAL const int *home;
    GLOBAL const int *order;
    GLOBAL const REAL *spos;
    GLOBAL const int *first;
    GLOBAL const int *last;
    GLOBAL const REAL *ring;
    int cols, rows;
};

// A walk over a vortex's cells, ring by ring of Chebyshev distance k.
struct ClassifyWalk {
    int cx, cy, reach, k, t, slot, end;
};

DEVICE struct ClassifyWalk classify_start(struct ClassifyGrid g, int i) {
    struct ClassifyWalk w;
    int c = g.home[i];
    w.cx = c % g.cols;
    w.cy = c / g.cols;
    int far_x = w.cx > g.cols - 1 - w.cx ? w.cx : g.cols - 1 - w.cx;
    int far_y = w.cy > g.rows - 1 - w.cy ? w.cy : g.rows - 1 - w.cy;
    w.reach = far_x > far_y ? far_x : far_y;
    w.k = 0;
    w.t = 0;
    w.slot = g.first[c];
    w.end = g.last[c];
    return w;
}

// Cell t of ring k about (cx, cy), or -1 off the grid; ring k > 0 has 8 k.
DEVICE int classify_ring_cell(struct ClassifyGrid g, PRIVATE struct ClassifyWalk *w) {
    int side = w->t / (2 * w->k), off = w->t % (2 * w->k), x, y;
    switch (side) {
        case 0: x = w->cx - w->k + off; y = w->cy - w->k; break;
        case 1: x = w->cx + w->k; y = w->cy - w->k + off; break;
        case 2: x = w->cx + w->k - off; y = w->cy + w->k; break;
        default: x = w->cx - w->k; y = w->cy + w->k - off; break;
    }
    return (x < 0 || y < 0 || x >= g.cols || y >= g.rows) ? -1 : y * g.cols + x;
}

DEVICE void classify_enter(struct ClassifyGrid g, PRIVATE struct ClassifyWalk *w) {
    int c = classify_ring_cell(g, w);
    if (c >= 0) {
        w->slot = g.first[c];
        w->end = g.last[c];
    }
}

// The walk's next slot of order and spos, or -1 once every vortex left is
// farther than sqrt(radius2).
DEVICE int classify_next(struct ClassifyGrid g, PRIVATE struct ClassifyWalk *w, REAL radius2) {
    while (w->slot == w->end) {
        if (w->k > 0 && ++w->t < 8 * w->k) {
            classify_enter(g, w);
            continue;
        }
        ++w->k;
        w->t = 0;
        if (w->k > w->reach || radius2 < g.ring[w->k]) {
            return -1;
        }
        classify_enter(g, w);
    }
    return w->slot++;
}

// The distance^2 from (xi, yi) to the vortex at slot t of the grid.
DEVICE REAL classify_to(struct ClassifyGrid g, REAL xi, REAL yi, int t) {
    return classify_squared(xi, yi, g.spos[2 * t], g.spos[2 * t + 1]);
}

DEVICE struct ClassifyGrid classify_grid(GLOBAL const int *home, GLOBAL const int *order,
                                         GLOBAL const REAL *spos, GLOBAL const int *first,
                                         GLOBAL const int *last, GLOBAL const REAL *ring,
                                         GLOBAL const int *size) {
    struct ClassifyGrid g;
    g.home = home;
    g.order = order;
    g.spos = spos;
    g.first = first;
    g.last = last;
    g.ring = ring;
    g.cols = size[1];
    g.rows = size[2];
    return g;
}

// Vortex i's cell, or cols x rows (past every cell) for one the grid leaves
// out: keep[0] = 0 keeps every vortex, 1 those in no dipole (once many have
// paired).
DEVICE void cells_one(int i, GLOBAL const REAL *pos, GLOBAL const REAL *corner,
                      GLOBAL const float *inv, GLOBAL const int *size, GLOBAL const int *keep,
                      GLOBAL const int *partner, GLOBAL int *home) {
    if (i >= size[0]) {
        return;
    } else if (keep[0] != 0 && partner[i] != CLASSIFY_NONE) {
        home[i] = size[1] * size[2];
    } else {
        int cx = classify_cell(pos[2 * i], corner[0], size[3], inv[0], size[1]);
        int cy = classify_cell(pos[2 * i + 1], corner[1], size[3], inv[0], size[2]);
        home[i] = cy * size[1] + cx;
    }
}

// Each cell's run [first, last) of order, the vortices sorted by cell.
DEVICE void bounds_one(int t, GLOBAL const int *home, GLOBAL const int *order,
                       GLOBAL const int *size, GLOBAL int *first, GLOBAL int *last) {
    if (t >= size[0]) {
        return;
    }
    int c = home[order[t]];
    if (c >= size[1] * size[2]) {
        return;
    }
    if (t == 0 || home[order[t - 1]] != c) {
        first[c] = t;
    }
    if (t == size[0] - 1 || home[order[t + 1]] != c) {
        last[c] = t + 1;
    }
}

// Rule 1's search, again only where its answer may have changed: the least
// distance from signed vortex i to another in no dipole, the least index at
// it and whether there are several. Every round's alive set is the last's
// less the dipoles, so an untied nearest still alive is still the nearest.
DEVICE void nearest_one(int i, GLOBAL const REAL *pos, GLOBAL const int *sign,
                        GLOBAL const int *partner, GLOBAL const int *home,
                        GLOBAL const int *order, GLOBAL const REAL *spos,
                        GLOBAL const int *first, GLOBAL const int *last,
                        GLOBAL const REAL *ring, GLOBAL const int *size,
                        GLOBAL const int *again, GLOBAL const REAL *near_in,
                        GLOBAL const int *witness_in, GLOBAL const int *tied_in,
                        GLOBAL REAL *near, GLOBAL int *witness, GLOBAL int *tied) {
    if (i >= size[0]) {
        return;
    }
    REAL best = near_in[i];
    int w = witness_in[i], several = tied_in[i];
    bool stale = again[0] == 0 || several || w == CLASSIFY_NONE || partner[w] != CLASSIFY_NONE;
    if (sign[i] != 0 && partner[i] == CLASSIFY_NONE && stale) {
        struct ClassifyGrid g = classify_grid(home, order, spos, first, last, ring, size);
        struct ClassifyWalk walk = classify_start(g, i);
        best = REAL_INF;
        w = CLASSIFY_NONE;
        several = 0;
        REAL xi = pos[2 * i], yi = pos[2 * i + 1];
        for (int t = classify_next(g, &walk, best); t >= 0; t = classify_next(g, &walk, best)) {
            int j = order[t];
            if (j == i || partner[j] != CLASSIFY_NONE) {
                continue;
            }
            REAL d = classify_to(g, xi, yi, t);
            if (d < best) {
                best = d;
                w = j;
                several = 0;
            } else if (d == best) {
                w = j < w ? j : w;
                several = 1;
            }
        }
    }
    near[i] = best;
    witness[i] = w;
    tied[i] = several;
}

// Whether j may pair with i, its distance^2 to i aside: in no dipole, of the
// other sign, and as near its nearest as i is to its own.
DEVICE bool classify_may_pair(GLOBAL const int *sign, GLOBAL const int *partner,
                              GLOBAL const REAL *near, int i, int j) {
    return j != i && partner[j] == CLASSIFY_NONE && sign[i] * sign[j] < 0 &&
           near[j] == near[i];
}

// The least index j that may pair with i, or -1. Pairing each with its best
// where the two agree, again until none is left, takes the pairs (i, j) in
// (i, j) order, each vortex once, as the CPU does: an edge is taken first
// that no lower one touches.
DEVICE void best_one(int i, GLOBAL const REAL *pos, GLOBAL const int *sign,
                     GLOBAL const int *partner, GLOBAL const int *home, GLOBAL const int *order,
                     GLOBAL const REAL *spos, GLOBAL const int *first, GLOBAL const int *last,
                     GLOBAL const REAL *ring, GLOBAL const int *size, GLOBAL const REAL *near,
                     GLOBAL const int *witness, GLOBAL const int *tied, GLOBAL int *best) {
    if (i >= size[0]) {
        return;
    }
    int b = CLASSIFY_NONE, w = witness[i];
    REAL xi = pos[2 * i], yi = pos[2 * i + 1];
    if (sign[i] == 0 || partner[i] != CLASSIFY_NONE) {
        b = CLASSIFY_NONE;
    } else if (!tied[i]) {
        bool pairs = w != CLASSIFY_NONE && classify_may_pair(sign, partner, near, i, w) &&
                     classify_squared(xi, yi, pos[2 * w], pos[2 * w + 1]) == near[i];
        b = pairs ? w : b;
    } else {
        struct ClassifyGrid g = classify_grid(home, order, spos, first, last, ring, size);
        struct ClassifyWalk walk = classify_start(g, i);
        for (int t = classify_next(g, &walk, near[i]); t >= 0;
             t = classify_next(g, &walk, near[i])) {
            int j = order[t];
            if ((b == CLASSIFY_NONE || j < b) && classify_may_pair(sign, partner, near, i, j) &&
                classify_to(g, xi, yi, t) == near[i]) {
                b = j;
            }
        }
    }
    best[i] = b;
}

// Pairs i with its best if that one's best is i, in round step[0]; state is
// 1 for a pair, 2 for one whose best is taken by another this time, else 0.
DEVICE void accept_one(int i, GLOBAL const int *best, GLOBAL const int *partner_in,
                       GLOBAL const int *round_in, GLOBAL const int *size,
                       GLOBAL const int *step, GLOBAL int *partner, GLOBAL int *round,
                       GLOBAL int *state) {
    if (i >= size[0]) {
        return;
    }
    int p = partner_in[i], r = round_in[i], s = 0, b = best[i];
    if (p == CLASSIFY_NONE && b != CLASSIFY_NONE && best[b] == i) {
        p = b;
        r = step[0];
        s = 1;
    } else if (p == CLASSIFY_NONE && b != CLASSIFY_NONE) {
        s = 2;
    }
    partner[i] = p;
    round[i] = r;
    state[i] = s;
}
