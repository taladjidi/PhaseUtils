// classify_vortices of include/phaseutils_cpu.h: Reeves et al.'s rules
// (arXiv:1209.5824) on k-d trees, its searches on the library's pool.
// Distances are compared as dx dx + dy dy in binary64, never contracted
// (-ffp-contract=off): PhaseUtils/kernels/shared_source/classify.h computes
// the same bits on CUDA. A node's least and greatest distance^2 to a point,
// computed so from its members' box, bound theirs exactly (rounding is
// monotone), so the searches prune with no slack.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#include "phaseutils_cpu.h"
#include "pool.h"

namespace {

// Vortices a pool task takes: a search costs about 0.1 us, so this is ~30 us.
constexpr std::size_t SPAN = 256;
// Vortices a leaf holds at most (a usual k-d tree leaf; not tuned).
constexpr std::size_t LEAF = 8;
// The level whose nodes' subtrees build as a task each (2^8 tasks), the
// levels above it a level at a time: below it a level's tasks are too small.
constexpr std::size_t SUBTREE_LEVEL = 8;
// Levels below the root at most: a tree holds under 2^31 vortices.
constexpr int MOST_LEVELS = 31;
// No vortex, no partner, no round.
constexpr std::int32_t NONE = -1;
constexpr double INF = std::numeric_limits<double>::infinity();

double squared(double dx, double dy) { return dx * dx + dy * dy; }

double squared_distance(const double *p, std::size_t i, std::size_t j) {
    return squared(p[2 * i] - p[2 * j], p[2 * i + 1] - p[2 * j + 1]);
}

struct Point {
    double x, y;
    std::uint32_t id;
};

// The box of a node's members; empty: +inf to -inf.
struct Box {
    double x0, y0, x1, y1;
};

double gap(double v, double lo, double hi) { return v < lo ? lo - v : (v > hi ? v - hi : 0.0); }

// At most the distance^2 from (x, y) to any point of the box.
double least(const Box &b, double x, double y) { return squared(gap(x, b.x0, b.x1), gap(y, b.y0, b.y1)); }

// At least the distance^2 from (x, y) to any point of the box.
double most(const Box &b, double x, double y) {
    return squared(std::max(x - b.x0, b.x1 - x), std::max(y - b.y0, b.y1 - y));
}

// A complete binary tree over points: node k's children are 2 k + 1 and
// 2 k + 2, nodes from `leaves` on are leaves, and node k holds
// points[begin[k] .. end[k]), split at the median of its box's longer side.
struct Tree {
    std::vector<Point> points;
    std::vector<Box> box;
    std::vector<std::uint32_t> begin, end;
    std::size_t leaves = 0;
};

struct Build {
    Tree *tree;
    std::size_t level_first;
};

// Node k: its box, and its children's halves.
void build_node(Tree &t, std::size_t k) {
    Point *first = t.points.data() + t.begin[k], *last = t.points.data() + t.end[k];
    Box box{INF, INF, -INF, -INF};
    for (const Point *q = first; q != last; ++q) {
        box = Box{std::min(box.x0, q->x), std::min(box.y0, q->y), std::max(box.x1, q->x),
                  std::max(box.y1, q->y)};
    }
    t.box[k] = box;
    if (k >= t.leaves) {
        return;
    }
    Point *mid = first + (last - first) / 2;
    if (box.x1 - box.x0 >= box.y1 - box.y0) {
        std::nth_element(first, mid, last, [](const Point &a, const Point &c) { return a.x < c.x; });
    } else {
        std::nth_element(first, mid, last, [](const Point &a, const Point &c) { return a.y < c.y; });
    }
    std::uint32_t split = static_cast<std::uint32_t>(mid - t.points.data());
    t.begin[2 * k + 1] = t.begin[k];
    t.end[2 * k + 1] = split;
    t.begin[2 * k + 2] = split;
    t.end[2 * k + 2] = t.end[k];
}

// Node level_first + index.
void build_task(void *context, std::size_t index) {
    Build &b = *static_cast<Build *>(context);
    build_node(*b.tree, b.level_first + index);
}

// Node k and all below it.
void build_subtree(Tree &t, std::size_t k) {
    build_node(t, k);
    if (k < t.leaves) {
        build_subtree(t, 2 * k + 1);
        build_subtree(t, 2 * k + 2);
    }
}

// The subtree of node level_first + index.
void subtree_task(void *context, std::size_t index) {
    Build &b = *static_cast<Build *>(context);
    build_subtree(*b.tree, b.level_first + index);
}

// The tree of the vortices `ids` of p on the pool: a level at a time, then
// a subtree a task from SUBTREE_LEVEL.
int build_tree(Tree &t, const double *p, const std::vector<std::uint32_t> &ids) {
    std::size_t m = ids.size(), levels = 0;
    while (((m + (std::size_t{1} << levels) - 1) >> levels) > LEAF) {
        ++levels;  // until ceil(m / 2^levels) <= LEAF: no leaf is empty but the root
    }
    std::size_t nodes = (std::size_t{2} << levels) - 1;
    t.points.resize(m);
    for (std::size_t q = 0; q < m; ++q) {
        t.points[q] = Point{p[2 * ids[q]], p[2 * ids[q] + 1], ids[q]};
    }
    t.box.assign(nodes, Box{});
    t.begin.assign(nodes, 0);
    t.end.assign(nodes, 0);
    t.end[0] = static_cast<std::uint32_t>(m);
    t.leaves = (std::size_t{1} << levels) - 1;
    std::size_t top = std::min(levels, SUBTREE_LEVEL);
    for (std::size_t level = 0; level < top; ++level) {
        Build b{&t, (std::size_t{1} << level) - 1};
        if (phaseutils::pool::parallel_for(std::size_t{1} << level, build_task, &b) != 0) {
            return PHASEUTILS_CPU_NO_THREADS;
        }
    }
    Build b{&t, (std::size_t{1} << top) - 1};
    if (phaseutils::pool::parallel_for(std::size_t{1} << top, subtree_task, &b) != 0) {
        return PHASEUTILS_CPU_NO_THREADS;
    }
    return PHASEUTILS_CPU_OK;
}

// Calls leaf(begin, end) for each leaf of t whose box is within
// sqrt(radius2) of (x, y), the nearer child first; radius2 may shrink
// meanwhile. Adds the nodes it opens to work.
template <class Leaf>
void search(const Tree &t, double x, double y, const double &radius2, Leaf &&leaf,
            std::uint64_t &work) {
    struct Entry {
        std::size_t node;
        double least;
    };
    Entry stack[2 * MOST_LEVELS + 2];
    int top = 0;
    stack[top++] = Entry{0, least(t.box[0], x, y)};
    while (top > 0) {
        Entry e = stack[--top];
        if (e.least > radius2) {
            continue;
        }
        ++work;
        if (e.node >= t.leaves) {
            leaf(t.begin[e.node], t.end[e.node]);
            continue;
        }
        Entry a{2 * e.node + 1, least(t.box[2 * e.node + 1], x, y)};
        Entry b{2 * e.node + 2, least(t.box[2 * e.node + 2], x, y)};
        stack[top++] = a.least > b.least ? a : b;
        stack[top++] = a.least > b.least ? b : a;
    }
}

// Rule 2's state of one sign: its tree over the vortices left, each node's
// least and greatest distance^2 to the other sign over its members, and
// whether each node's members are all linked to one vortex.
struct Side {
    Tree tree;
    std::vector<double> rmin, rmax;
    std::vector<std::atomic<std::uint8_t>> covered;
    std::uint32_t element;  // the node elements' first in the union-find
};

struct Classify {
    const double *p;
    const std::int8_t *sign;
    std::size_t n;
    std::int32_t *partner, *round;
    Tree tree;                          // rule 1: the vortices in no dipole
    std::vector<double> near;           // rule 1: least distance^2 to a vortex left
    std::vector<std::int32_t> witness;  // the least index at it
    std::vector<std::uint8_t> tied;     // more than one at it
    std::vector<std::uint32_t> queue;   // the vortices a parallel pass takes
    std::vector<std::vector<std::int32_t>> found;  // a pass's pairs, per task
    std::vector<double> opposite;       // rule 2: least distance^2 to the other sign
    Side sides[2];                      // rule 2: [0] -, [1] +
    std::vector<std::atomic<std::uint32_t>> parent;  // rule 2's union-find
    std::atomic<std::uint64_t> work{0};
};

std::size_t tasks_of(const Classify &s) { return s.queue.size() / SPAN + (s.queue.size() % SPAN != 0); }

// Rule 1's search: vortex i's least distance to another in no dipole.
void nearest_task(void *context, std::size_t task) {
    Classify &s = *static_cast<Classify *>(context);
    std::uint64_t work = 0;
    std::size_t stop = std::min((task + 1) * SPAN, s.queue.size());
    for (std::size_t q = task * SPAN; q < stop; ++q) {
        std::uint32_t i = s.queue[q];
        double x = s.p[2 * i], y = s.p[2 * i + 1], best = INF;
        std::int32_t witness = NONE;
        std::uint8_t tied = 0;
        auto leaf = [&](std::uint32_t first, std::uint32_t last) {
            for (std::uint32_t k = first; k < last; ++k) {
                const Point &o = s.tree.points[k];
                std::int32_t j = static_cast<std::int32_t>(o.id);
                if (o.id == i || s.partner[j] != NONE) {
                    continue;
                }
                double d = squared(x - o.x, y - o.y);
                if (d < best) {
                    best = d;
                    witness = j;
                    tied = 0;
                } else if (d == best) {
                    witness = std::min(witness, j);
                    tied = 1;
                }
            }
            work += last - first;
        };
        search(s.tree, x, y, best, leaf, work);
        s.near[i] = best;
        s.witness[i] = witness;
        s.tied[i] = tied;
    }
    s.work += work;
}

// Whether j may pair with i: in no dipole, of the other sign, and i one of
// its nearest at i's own least distance.
bool candidate(const Classify &s, std::uint32_t i, std::int32_t j) {
    return s.partner[j] == NONE && s.sign[i] * s.sign[j] < 0 && s.near[j] == s.near[i] &&
           squared_distance(s.p, i, static_cast<std::size_t>(j)) == s.near[i];
}

// Rule 1's pairs (i, j > i) of the task's vortices, in (i, j) order.
void pairs_task(void *context, std::size_t task) {
    Classify &s = *static_cast<Classify *>(context);
    std::vector<std::int32_t> &out = s.found[task];
    std::uint64_t work = 0;
    out.clear();
    std::size_t stop = std::min((task + 1) * SPAN, s.queue.size());
    for (std::size_t q = task * SPAN; q < stop; ++q) {
        std::uint32_t i = s.queue[q];
        std::int32_t w = s.witness[i];
        if (!s.tied[i]) {
            if (w > static_cast<std::int32_t>(i) && candidate(s, i, w)) {
                out.push_back(static_cast<std::int32_t>(i));
                out.push_back(w);
            }
            continue;
        }
        // The tree gives the ties in no index order: sort them.
        std::vector<std::int32_t> js;
        auto leaf = [&](std::uint32_t first, std::uint32_t last) {
            for (std::uint32_t k = first; k < last; ++k) {
                std::int32_t j = static_cast<std::int32_t>(s.tree.points[k].id);
                if (j > static_cast<std::int32_t>(i) && candidate(s, i, j)) {
                    js.push_back(j);
                }
            }
            work += last - first;
        };
        search(s.tree, s.p[2 * i], s.p[2 * i + 1], s.near[i], leaf, work);
        std::sort(js.begin(), js.end());
        for (std::int32_t j : js) {
            out.push_back(static_cast<std::int32_t>(i));
            out.push_back(j);
        }
    }
    s.work += work;
}

int run_tasks(Classify &s, phaseutils::pool::Task task) {
    s.found.resize(tasks_of(s));  // exactly: take_pairs reads every entry
    return phaseutils::pool::parallel_for(tasks_of(s), task, &s);
}

// Rule 1's pairs taken in (i, j) order, each vortex once; returns how many.
std::size_t take_pairs(Classify &s, std::int32_t round) {
    std::size_t taken = 0;
    for (const std::vector<std::int32_t> &pairs : s.found) {
        for (std::size_t k = 0; k < pairs.size(); k += 2) {
            std::int32_t i = pairs[k], j = pairs[k + 1];
            if (s.partner[i] == NONE && s.partner[j] == NONE) {
                s.partner[i] = j;
                s.partner[j] = i;
                s.round[i] = s.round[j] = round;
                ++taken;
            }
        }
    }
    return taken;
}

// The vortices to search again: left, signed, and their nearest gone or tied.
void requeue(Classify &s, std::vector<std::uint32_t> &left) {
    std::size_t kept = 0;
    s.queue.clear();
    for (std::uint32_t i : left) {
        if (s.partner[i] != NONE) {
            continue;
        }
        left[kept++] = i;
        std::int32_t w = s.witness[i];
        if (s.tied[i] || (w != NONE && s.partner[w] != NONE)) {
            s.queue.push_back(i);
        }
    }
    left.resize(kept);
}

// Rule 1 from round first_round, round after round until one pairs none.
int dipoles(Classify &s, std::int32_t first_round) {
    std::vector<std::uint32_t> left, free;
    for (std::size_t i = 0; i < s.n; ++i) {
        if (s.partner[i] == NONE) {
            free.push_back(static_cast<std::uint32_t>(i));
            if (s.sign[i] != 0) {
                left.push_back(static_cast<std::uint32_t>(i));
            }
        }
    }
    if (build_tree(s.tree, s.p, free) != PHASEUTILS_CPU_OK) {
        return PHASEUTILS_CPU_NO_THREADS;
    }
    s.near.assign(s.n, INF);
    s.witness.assign(s.n, NONE);
    s.tied.assign(s.n, 0);
    s.queue = left;
    for (std::int32_t round = first_round;; ++round) {
        if (run_tasks(s, nearest_task) != 0) {
            return PHASEUTILS_CPU_NO_THREADS;
        }
        s.queue = left;
        if (run_tasks(s, pairs_task) != 0) {
            return PHASEUTILS_CPU_NO_THREADS;
        }
        if (take_pairs(s, round) == 0) {
            return PHASEUTILS_CPU_OK;
        }
        requeue(s, left);
    }
}

// Rule 2's search: vortex i's least distance to one of the other sign.
void opposite_task(void *context, std::size_t task) {
    Classify &s = *static_cast<Classify *>(context);
    std::uint64_t work = 0;
    std::size_t stop = std::min((task + 1) * SPAN, s.queue.size());
    for (std::size_t q = task * SPAN; q < stop; ++q) {
        std::uint32_t i = s.queue[q];
        const Tree &other = s.sides[s.sign[i] < 0].tree;
        double x = s.p[2 * i], y = s.p[2 * i + 1], best = INF;
        auto leaf = [&](std::uint32_t first, std::uint32_t last) {
            for (std::uint32_t k = first; k < last; ++k) {
                best = std::min(best, squared(x - other.points[k].x, y - other.points[k].y));
            }
            work += last - first;
        };
        search(other, x, y, best, leaf, work);
        s.opposite[i] = best;
    }
    s.work += work;
}

std::uint32_t find_root(std::atomic<std::uint32_t> *parent, std::uint32_t x) {
    for (;;) {
        std::uint32_t up = parent[x].load(std::memory_order_relaxed);
        if (up == x) {
            return x;
        }
        std::uint32_t above = parent[up].load(std::memory_order_relaxed);
        if (above == up) {
            return up;
        }
        parent[x].compare_exchange_weak(up, above, std::memory_order_relaxed);  // path halving
        x = above;
    }
}

// Joins the sets of a and b under the lower root, which stays each set's
// least element: a vortex, as nodes come after them. Safe from any thread.
void join(std::atomic<std::uint32_t> *parent, std::uint32_t a, std::uint32_t b) {
    for (;;) {
        a = find_root(parent, a);
        b = find_root(parent, b);
        if (a == b) {
            return;
        }
        std::uint32_t high = std::max(a, b), low = std::min(a, b);
        if (parent[high].compare_exchange_strong(high, low, std::memory_order_relaxed)) {
            return;
        }
    }
}

// Rule 2's links of vortex i to the vortices of its sign: j where d^2 <
// opposite[i] and < opposite[j]. A node all of whose members are linked to
// i joins i as a whole, as its node element, and is marked covered; a
// covered node already in i's set is skipped, its links adding nothing.
void link_vortex(Classify &s, Side &side, std::uint32_t i, std::uint64_t &work) {
    const Tree &t = side.tree;
    std::atomic<std::uint32_t> *parent = s.parent.data();
    double x = s.p[2 * i], y = s.p[2 * i + 1], r = s.opposite[i];
    std::size_t stack[MOST_LEVELS + 2];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        std::size_t k = stack[--top];
        ++work;
        double low = least(t.box[k], x, y);
        if (!(low < r) || !(low < side.rmax[k])) {
            continue;
        }
        std::uint32_t element = side.element + static_cast<std::uint32_t>(k);
        if (side.covered[k].load(std::memory_order_relaxed) &&
            find_root(parent, element) == find_root(parent, i)) {
            continue;
        }
        double high = most(t.box[k], x, y);
        if (high < r && high < side.rmin[k]) {
            join(parent, i, element);
            side.covered[k].store(1, std::memory_order_relaxed);
            continue;
        }
        if (k >= t.leaves) {
            for (std::uint32_t q = t.begin[k]; q < t.end[k]; ++q) {
                const Point &o = t.points[q];
                double d = squared(x - o.x, y - o.y);
                if (o.id != i && d < r && d < s.opposite[o.id]) {
                    join(parent, i, o.id);
                }
            }
            work += t.end[k] - t.begin[k];
            continue;
        }
        stack[top++] = 2 * k + 2;
        stack[top++] = 2 * k + 1;
    }
}

void links_task(void *context, std::size_t task) {
    Classify &s = *static_cast<Classify *>(context);
    std::uint64_t work = 0;
    std::size_t stop = std::min((task + 1) * SPAN, s.queue.size());
    for (std::size_t q = task * SPAN; q < stop; ++q) {
        std::uint32_t i = s.queue[q];
        link_vortex(s, s.sides[s.sign[i] > 0], i, work);
    }
    s.work += work;
}

// Each node's least and greatest opposite over its members, leaves up.
void reach(Classify &s, Side &side) {
    const Tree &t = side.tree;
    side.rmin.assign(t.box.size(), INF);
    side.rmax.assign(t.box.size(), -INF);
    for (std::size_t k = t.box.size(); k-- > 0;) {
        if (k >= t.leaves) {
            for (std::uint32_t q = t.begin[k]; q < t.end[k]; ++q) {
                side.rmin[k] = std::min(side.rmin[k], s.opposite[t.points[q].id]);
                side.rmax[k] = std::max(side.rmax[k], s.opposite[t.points[q].id]);
            }
        } else {
            side.rmin[k] = std::min(side.rmin[2 * k + 1], side.rmin[2 * k + 2]);
            side.rmax[k] = std::max(side.rmax[2 * k + 1], side.rmax[2 * k + 2]);
        }
    }
}

// Joins each covered node's members to it, roots down.
void spread_covers(Classify &s, Side &side) {
    const Tree &t = side.tree;
    for (std::size_t k = 0; k < t.box.size(); ++k) {
        if (!side.covered[k].load(std::memory_order_relaxed)) {
            continue;
        }
        std::uint32_t element = side.element + static_cast<std::uint32_t>(k);
        if (k >= t.leaves) {
            for (std::uint32_t q = t.begin[k]; q < t.end[k]; ++q) {
                join(s.parent.data(), element, t.points[q].id);
            }
            continue;
        }
        for (std::size_t c = 2 * k + 1; c <= 2 * k + 2; ++c) {
            side.covered[c].store(1, std::memory_order_relaxed);
            join(s.parent.data(), element, side.element + static_cast<std::uint32_t>(c));
        }
    }
}

// Rule 2 over the vortices in no dipole, written as each one's cluster's
// least index into root (NONE for a dipole's).
int clusters(Classify &s, std::int32_t *root) {
    std::vector<std::uint32_t> ids[2];
    for (std::size_t i = 0; i < s.n; ++i) {
        if (s.partner[i] == NONE && s.sign[i] != 0) {
            ids[s.sign[i] > 0].push_back(static_cast<std::uint32_t>(i));
        }
    }
    std::size_t elements = s.n;
    for (int side = 0; side < 2; ++side) {
        if (build_tree(s.sides[side].tree, s.p, ids[side]) != PHASEUTILS_CPU_OK) {
            return PHASEUTILS_CPU_NO_THREADS;
        }
        s.sides[side].element = static_cast<std::uint32_t>(elements);
        elements += s.sides[side].tree.box.size();
    }
    s.parent = std::vector<std::atomic<std::uint32_t>>(elements);
    for (std::size_t e = 0; e < elements; ++e) {
        s.parent[e].store(static_cast<std::uint32_t>(e), std::memory_order_relaxed);
    }
    if (!ids[0].empty() && !ids[1].empty()) {
        s.opposite.assign(s.n, INF);
        for (int side = 0; side < 2; ++side) {
            s.queue.clear();  // tree order: neighbours search one after another
            for (const Point &o : s.sides[side].tree.points) {
                s.queue.push_back(o.id);
            }
            if (run_tasks(s, opposite_task) != 0) {
                return PHASEUTILS_CPU_NO_THREADS;
            }
        }
        for (int side = 0; side < 2; ++side) {
            reach(s, s.sides[side]);
            s.sides[side].covered = std::vector<std::atomic<std::uint8_t>>(s.sides[side].tree.box.size());
            s.queue.clear();
            for (const Point &o : s.sides[side].tree.points) {
                s.queue.push_back(o.id);
            }
            if (run_tasks(s, links_task) != 0) {
                return PHASEUTILS_CPU_NO_THREADS;
            }
            spread_covers(s, s.sides[side]);
        }
    } else {
        // No vortex of the other sign is left: one cluster holds them all.
        for (const std::vector<std::uint32_t> &same : ids) {
            for (std::uint32_t i : same) {
                join(s.parent.data(), same[0], i);
            }
        }
    }
    for (std::size_t i = 0; i < s.n; ++i) {
        bool alone = s.partner[i] == NONE;
        root[i] = alone ? static_cast<std::int32_t>(find_root(s.parent.data(), static_cast<std::uint32_t>(i))) : NONE;
    }
    return PHASEUTILS_CPU_OK;
}

// Whether partner holds dipoles, each of a + and a - vortex, both ways.
bool valid_partners(const std::int8_t *sign, std::size_t n, const std::int32_t *partner) {
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t j = partner[i];
        if (j != NONE && (j < 0 || static_cast<std::size_t>(j) >= n ||
                          partner[j] != static_cast<std::int32_t>(i) || sign[i] * sign[j] >= 0)) {
            return false;
        }
    }
    return true;
}

// Whether partner and round hold dipoles of rounds before first_round only,
// each of a + and a - vortex, both ways.
bool valid_dipoles(const std::int8_t *sign, std::size_t n, std::int32_t first_round,
                   const std::int32_t *partner, const std::int32_t *round) {
    if (!valid_partners(sign, n, partner)) {
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        std::int32_t j = partner[i];
        if (j == NONE ? round[i] != NONE
                      : round[i] != round[j] || round[i] < 0 || round[i] >= first_round) {
            return false;
        }
    }
    return true;
}

bool valid_vortices(const double *positions, const std::int8_t *sign, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(positions[2 * i]) || !std::isfinite(positions[2 * i + 1]) ||
            sign[i] < -1 || sign[i] > 1) {
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" {

int phaseutils_cpu_classify_vortices(const double *positions, const int8_t *sign, size_t n,
                                     int32_t first_round, int32_t *partner, int32_t *round,
                                     int32_t *root, uint64_t *work) {
    if (n > 0 && (positions == nullptr || sign == nullptr || partner == nullptr ||
                  round == nullptr || root == nullptr)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else if (n > INT32_MAX || first_round < 0 || !valid_vortices(positions, sign, n) ||
               !valid_dipoles(sign, n, first_round, partner, round)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    try {
        Classify s{positions, sign, n, partner, round, {}, {}, {}, {}, {}, {}, {}, {}, {}};
        int status = dipoles(s, first_round);
        status = status != PHASEUTILS_CPU_OK ? status : clusters(s, root);
        if (work != nullptr) {
            *work = s.work.load();
        }
        return status;
    } catch (const std::bad_alloc &) {
        return PHASEUTILS_CPU_NO_MEMORY;
    }
}

int phaseutils_cpu_classify_clusters(const double *positions, const int8_t *sign, size_t n,
                                     const int32_t *partner, int32_t *root, uint64_t *work) {
    if (n > 0 && (positions == nullptr || sign == nullptr || partner == nullptr || root == nullptr)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    } else if (n > INT32_MAX || !valid_vortices(positions, sign, n) ||
               !valid_partners(sign, n, partner)) {
        return PHASEUTILS_CPU_BAD_ARGUMENT;
    }
    try {
        // Rule 2 reads partner only; a copy keeps the caller's const array const.
        std::vector<std::int32_t> partners(partner, partner + n);
        Classify s{positions, sign, n, partners.data(), nullptr,
                   {}, {}, {}, {}, {}, {}, {}, {}, {}};
        int status = clusters(s, root);
        if (work != nullptr) {
            *work = s.work.load();
        }
        return status;
    } catch (const std::bad_alloc &) {
        return PHASEUTILS_CPU_NO_MEMORY;
    }
}

}  // extern "C"
