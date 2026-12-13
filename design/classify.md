# classify_vortices: native CPU, CUDA, Metal

**Metric.** S = dx*dx + dy*dy, no FMA. CPU, CUDA: float64, exact ties (least
indices pair first), equal to the reference index for index. Metal: float32
rounds; near ties may differ. Positions finite with a finite extent, else
ValueError. Output: VortexClusters(dipoles, members, offsets), CSR, input's
array type; the cluster statistics take and return that type too.

**CPU** (native/cpu/classify.cpp, ABI 5): implicit k-d trees (leaf 8,
median split, built on the pool), exact box bounds. Rule 1: tree of the free
vortices; rounds re-search tied vortices or those whose witness paired; pairs
sorted, taken in (i, j) order. Rule 2: a tree per sign, R_i = nearest
opposite. Links: DFS from i pruned at least >= min(R_i, node max R); a node
with most < R_i and < node min R joins whole (CAS union-find over vortices
and nodes, least root), spread to members after. No longer O(n^2) with few
minority vortices. Returns a work counter; partner/round in/out from
first_round, validated; bad_alloc -> -3. classify_clusters runs rule 2
alone on a finished rule 1's partners (validated).

**Device** (shared_source/classify.h, kernels/classify.py): rule 1 only, one
thread per vortex, on a uniform grid sized for n, built once (no rebuild;
random 100k is faster without it, below). The box comes from the float64
host copy of the positions that rule 2 needs anyway, not from a sync on
device reductions. Rule 1's state ctl = {round, phase, taken} stays on the
device: begin_one writes it, then MOST_PASSES = 8 passes are queued with no
host sync, each {nearest (settling the last pass first), best, accept, count
(atomic)}, and settle_one settles the last; one readback (partner, round,
sign, ctl). Phase DONE (a round paired none; the live frame takes 7 passes):
the host runs rule 2 alone (phaseutils_cpu_classify_clusters). Else the
round left undone is dropped and the CPU kernel goes on from it (float64
host copy): passes run out, a pass leaves more vortices waiting than it
pairs (tie lattice), or a grid cell holds over 64 (dense core: the CPU takes
rule 1 from round 0). Passes after DONE or a handover do nothing. Rule 2
runs on the host; the device rule-2 kernels are gone.

**Scaffold** (API in kernels/__init__.py): Backend, PACKAGES, backend_of
(MRO: subclasses), kernels_of (lazy). Backends: xp, fft, to_host, from_host,
cast, add_at; devices also DIALECT, REAL, DTYPES, launch(function, header,
shape, inputs, outputs: device.Output(shape, dtype, init, atomic)) over a
flat C index. device.source (cached) defines the generic words; feature words
stay in the feature header. Metal: float64/complex128 -> TypeError (cast),
one init/atomicity a launch, 64-bit add_at on the CPU stream. Features are
modules (classify.py, vortices.py); backend modules know none.

**Tests.** numpy/cupy: equal to the reference always, tie lattices included
(kills both mutants). MLX: valid by the rules,
equal counts/clusters if tie-free. Skewed sets vs dense reference; work guard
skewed <= 2x uniform at 22k (measured 1.41); tie line 4000 and checkerboard
150^2 pair by index with <= MOST_PASSES passes; ABI error paths; device
cluster statistics; scaffold (no device import at load).

**Measured** (ms; bench.py median of 11, public/kernel; all identical; Python
reference 137 at 22k, 1033 at 100k on M3):

| set | C++ 1t | C++ all | GPU |
|---|---|---|---|
| M3 Max, 16 thr, Metal | | | |
| random 22k | 15.5/14.8 | 3.51/2.84 | 5.69/4.81 |
| random 100k | 79.8/76.5 | 16.4/13.3 | 16.3/12.4 |
| defect f99 9.9k | 3.42/3.24 | 1.12/0.89 | 4.66/4.31 |
| fluid f99 75.7k | 35.1/33.9 | 7.41/6.32 | 7.76/5.90 |
| Ryzen 3 4100, 8 thr, RTX 3050 | | | |
| random 22k | 23.1/21.8 | 6.72/5.69 | 7.51/6.49 |
| random 100k | 129/126 | 33.0/29.2 | 25.9/22.3 |

skew.py (public, min of 3; CPU all threads / GPU), was CPU/Metal before:

| case | M3 CPU | Metal | box CPU | CUDA | was |
|---|---|---|---|---|---|
| uniform 22k | 3.94 | 7.02 | 7.25 | 7.80 | 4.2/5.4 |
| 22k, 2 minority | 3.50 | 5.21 | 6.94 | 8.15 | 279/314 |
| 100k, 3 minority | 16.8 | 18.6 | 37.3 | 36.2 | 8064/5972 |
| gauss s30 + 3 out | 3.53 | 4.81 | 6.40 | 7.02 | 68/28 |
| chain 4000 | 0.37 | 1.70 | 0.61 | 2.31 | 0.24/575 |
| checker 150^2 | 2.18 | 3.89 | 5.06 | 5.99 | 1.1/72 |

**Device-resident rule 1** (ms; live: bench/live.py clusters, 2160 x
3840 frame, 21736 vortices, median of 21, Mac under other load so a range;
random: uniform in 1920 x 1080, public, median of 11, same session):

| frames | M3 CPU | Metal was | Metal | box CPU | CUDA was | CUDA |
|---|---|---|---|---|---|---|
| live 21736 | 3.05-3.31 | 5.37 | 3.00-3.05 | 5.12 | 7.32 | 3.97 |
| random 22k | 4.23 | 7.35 | 4.92 | 7.25 | 7.49 | 5.81 |
| random 100k | 19.4 | 19.3 | 13.6 | 35.9 | 26.1 | 17.8 |

Live frame split after (synchronised timers): CUDA box readback and host
copy 0.4, rule 1 1.8 queueing 33 launches (the GPU's span is 0.6: the host's
~50 us a cupy launch bounds it), readback 0.15, rule 2 on the host 0.87,
VortexClusters 0.62. Metal rule 1 0.55 queueing + 1.0 to wait (MLX ~20 us a
dispatch), rule 2 0.55, VortexClusters 0.36.

**Open.** Metal float32 recentring; MLX float64 charges; cupy without a GPU
skips; warm-up hook; bare indices; allocations inside pool tasks can still
throw past the C ABI; device rule 2 with node bounds (to win back uniform
100k); cuda extra pins cupy-cuda13x.
on_host's box, p.min(axis=0) on (n, 2), costs 1.0 ms on the box and 0.37 on
M3 (rows: 0.03); the CPU path keeps it. cuda.launch's host cost (cp.full
init 15 us, wrapper) now bounds device rule 1.
