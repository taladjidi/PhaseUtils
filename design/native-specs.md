# Specs for stages 2-3 (after stage1.patch)

Base for 2a/2b: PhaseUtils `58ebf9f` + `stage1.patch` (sha1 29d92a11) committed; call that commit S1. Line ranges in PhaseUtils files below are at S1 (taken from the patch). NLSE ranges are at `2c34fb64` (= origin/main when written): re-check them with `git show origin/main:<path>` before starting; if main moved, the implementer re-locates by symbol name, not line.
Tests run from a scratch cwd with `NUMBA_CACHE_DIR` set (numba stays). Jobs go through `ts -nf` (Mac) / `tsp -nf` (CUDA box).

---
## 2a. Device vortex kernels (CUDA via cupy, OpenCL via pyopencl, Metal via MLX)

**Goal**: `detect_vortices` accepts cupy, pyopencl and MLX fields and runs the plaquette kernel on their device; only the list, corners and one float per plane cross to the host.

**Files and symbols**
- New `PhaseUtils/kernels/shared_source/vortices.h`: copy of NLSE `2c34fb64:NLSE/kernels/shared_source/vortices.h`, header comment citing it.
- New `PhaseUtils/kernels/templating.py`: copy from NLSE `NLSE/kernels/templating.py` only `FLOAT_TYPES` (421-451), the `MOMENTS_DIALECTS` (452-526) and `CHI_DIALECTS` (527-588) words that vortices.h uses (keep a key iff it occurs in vortices.h; INDEX and GLOBAL_ID from CHI), `VORTEX_DIALECTS` (589-624), `fill_types` (753-780), `vortices_source` (626-657, its `vortices` import -> `from . import vortices`). No mako, no NLSE import.
- New `PhaseUtils/kernels/cuda.py`: `plaquette_vortices` from NLSE `NLSE/kernels/cupy_kernels.py:613-661` as a module function; kernel cache = `functools.cache` on `_vortices_kernel(dtype_name)` compiling `cp.RawKernel(vortices_source(dtype, "CUDA"), "plaquette_vortices")`; group size as NLSE's.
- New `PhaseUtils/kernels/cl.py`: from NLSE `NLSE/kernels/cl.py:61-64` (arg dtypes), `1016-1093` (method + `_vortices_kernel`), as module functions taking the array's `A.queue`/`A.context`; kernel cache keyed by `(context, dtype)` in a module dict.
- New `PhaseUtils/kernels/metal.py`: from NLSE `NLSE/kernels/mlx_kernels.py:846-912`.
- `PhaseUtils/kernels/__init__.py`: add `backend_of(A) -> module` (below).
- `PhaseUtils/vortices.py:101-121` `_box_thresholds`, `159-177` `_vortex_list`, `180-247` `detect_vortices`: route through `backend_of`.
- `pyproject.toml` `[project.optional-dependencies]`: add `cuda = ["cupy-cuda12x"]`, `opencl = ["pyopencl"]`, `metal = ["mlx; sys_platform == 'darwin' and platform_machine == 'arm64'"]`. `[tool.scikit-build] wheel.packages` already ships `PhaseUtils/kernels/shared_source/*.h` only if listed: add `sdist`/wheel include of `PhaseUtils/kernels/shared_source/*.h` (check with `unzip -l` on the wheel).

**Signatures**
- `kernels.backend_of(A) -> types.ModuleType`: `match type(A).__module__.split(".")[0]`: `"numpy"` -> `cpu`; `"cupy"` -> `cuda`; `"pyopencl"` -> `cl`; `"mlx"` -> `metal`; `case _:` raise `TypeError(f"detect_vortices takes numpy, cupy, pyopencl or mlx arrays, not {type(A)}")`. Imports the backend module lazily (inside the case) so no GPU package is needed for numpy.
- Every backend module exposes the same two functions:
  - `plaquette_vortices(A, threshold: np.ndarray, half_rows: int, half_cols: int, capacity: int) -> tuple[int, np.ndarray, np.ndarray]` (host numpy outputs, contract of `kernels/cpu.py:86-136`);
  - `plane_power(A) -> np.ndarray`: `(planes,)` float64 host array of sum |A|^2 per plane of `A` shaped `(planes, rows, cols)`, computed on the device (`cpu`: the vdot loop now in `_box_thresholds`; cupy: `cp.sum(cp.abs(A)**2, axis=(-2,-1)).get()`; pyopencl: per-plane `cla.dot(p.conj(), p).get().real` or `cla.sum(abs(p)**2)`; mlx: `np.array(mx.sum(mx.abs(A)**2, axis=(-2,-1)))`).
- `_box_thresholds(stack, floor, half_rows, half_cols)` becomes `floor * backend_of(stack).plane_power(stack) / (rows*cols) * box`.

**Behaviour**
- `detect_vortices`: `A = field if type(field).__module__.split(".")[0] in ("cupy","pyopencl","mlx") else np.asarray(field)`; reshape with the array's own `.reshape`; everything after `_vortex_list` stays numpy (host).
- complex128 on MLX: TypeError("MLX has no complex128"); on an OpenCL device without fp64: TypeError naming the device.
- MLX outputs corners as 2 floats per corner (NLSE 904-905): view them as complex64 before returning.

**Housekeeping**: move the vdot loop from `_box_thresholds` into `cpu.plane_power`.

**Patch**: none (implementer).

**Acceptance check**
- Mac: `ts -nf env NUMBA_CACHE_DIR=/tmp/nc uv run pytest -q tests/test_plaquette_vortices.py tests/test_vortices.py; echo rc=$?` -> `rc=0`; the tests are parametrised over `["numpy", "mlx"]` (+ `cupy`, `pyopencl` when importable, else `pytest.importorskip`), and every NLSE test ported in stage 1 runs per backend (as NLSE's `AVAILABLE_BACKENDS` did).
- Box: same with `tsp -nf`, `cupy` cases not skipped.
- `uv run python -c "import sys, PhaseUtils.vortices; assert 'cupy' not in sys.modules and 'mlx' not in sys.modules"; echo rc=$?` -> `rc=0`.

**Baseline**: at S1 there is no backend parametrisation: `uv run pytest -q -k mlx tests/test_vortices.py; echo rc=$?` -> `rc=5` (no tests collected); an MLX field is silently copied to the host by `np.asarray`.

**Out of scope**: contrast.py; native GPU libraries; NLSE.

---
## 2b. Device-generic live path (owner: orchestrator decides the API; then implementer)

**Goal**: `im_osc_fast`, `phase_fast`, `angle_fast` take a numpy, cupy or MLX frame and return the field/phase on the same device, so frame -> field -> `detect_vortices` has no host round trip.

**Files and symbols**: `PhaseUtils/contrast.py:29-43` (`angle_fast`), `46-59` (`exp_angle_fast_scalar`), `62-76` (`disk`), `410-498` (`im_osc_fast`), `567-588` (`phase_fast`); new `PhaseUtils/_xp.py`.

**Signatures**
- `_xp.namespace(A) -> tuple[module, fft_module]`: `match` on `type(A).__module__.split(".")[0]`: numpy -> `(np, scipy.fft)`; cupy -> `(cupy, cupy.fft)`; mlx -> `(mlx.core, mlx.core.fft)`; else TypeError.
- `im_osc_fast(im, radius=0, cont=False, center=None)`: unchanged signature; numpy path unchanged (bit-identical, keep `workers=FFT_WORKERS`, numba `angle_fast`/`exp_angle_fast_scalar`); device paths cast the uint16 frame to float32, `rfft2`, crop the disk around `center` into a zeroed complex64 full-size array (the same index arithmetic as lines 455-490), `ifft2`, then the centre-phase normalisation via `xp.exp(-1j*xp.angle(c))` multiply.
- `angle_fast(x)`: device path `xp.arctan2(x.imag, x.real).astype(float32)` (MLX: `mx.arctan2(mx.imag(x), mx.real(x))`).

**Behaviour**: decided by the orchestrator before handing over: (1) full resolution vs decimated output (DESIGN open question 1); (2) whether the numpy path also casts to float32 (open question 4). Until decided, the numpy path is untouched.

**Acceptance check**: `tests/test_contrast.py` gains a parametrisation over `["numpy", "mlx"]` (+cupy) asserting the device result equals the numpy result to `rtol=1e-4` (float32 FFT vs float64: tolerance to be measured on the patched copy and recorded with its date); timing: `ts -nf uv run python bench/live_device.py` (new, from scratchpad `bench/metal.py`) prints the median of 21 of `im_osc_fast + detect_vortices` on a 2160x3840 uint16 frame on MLX; expected <= 5.0 ms (3.4 measured for the FFT part, DESIGN table).

**Baseline**: at S1 `im_osc_fast(mx.array(frame))` raises (scipy.fft on an MLX array).

**Out of scope**: `im_osc`, `contr`, SLM, native libraries.

**Order**: after 2a (needs `backend_of`-style dispatch; share `_xp.namespace` with `kernels.backend_of` if the orchestrator wants one dispatcher: decide before handing over).

---
## 3. NLSE side: no vortex code in NLSE

**Goal**: NLSE deletes all vortex code; its examples and docs detect vortices with PhaseUtils, a `docs` dependency-group entry pinned to a fork commit.

**Files and symbols (NLSE at 2c34fb64)**
- Delete: `NLSE/vortices.py`; `NLSE/kernels/vortices.py`; `NLSE/kernels/shared_source/vortices.h`; `native/cpu/vortices.cpp`; `tests/test_vortices.py`; `tests/backends/test_plaquette_vortices.py`; `tests/test_classify_vortices.py`.
- Edit:
  - `NLSE/__init__.py:22` (`track_vortices`), `35-40` (the `.vortices` import block);
  - `NLSE/callbacks.py:14` (import), `126-153` (`track_vortices`);
  - `NLSE/kernels/cpu.py:23` (`vortices` import; keep `moments`), `135-146` (`_NATIVE_VORTICES`), `995-1044` (`plaquette_vortices`);
  - `NLSE/kernels/cl.py:20` (import), `61-64`, `285-286`, `1016-1093`;
  - `NLSE/kernels/cupy_kernels.py:18` (import), `613-661`;
  - `NLSE/kernels/mlx_kernels.py:18` (import), `846-866`, `869-912`;
  - `NLSE/kernels/templating.py:21` (import), `28`, `589-657`;
  - `native/cpu/CMakeLists.txt:21-22` (drop `vortices.cpp`);
  - `native/cpu/include/nlse_cpu.h:182-215` (vortex block; bump `NLSE_CPU_ABI_VERSION` and `NLSE/_native.py`'s `ABI_VERSIONS["cpu"]` together);
  - `tests/test_native.py:10` (import), `58-62`, and `VORTEX_DEFINE`;
  - `tests/backends/test_capabilities.py:45`;
  - `tests/test_packaging.py:49`, `352`;
  - `tests/physics/test_radial.py:6` (import), `391-395` (test).
- Examples and docs:
  - `examples/colliding_fluids_turbulence.py:54-55` (imports), `1003-1006` (callback, exit detection), `1160` (`classify_vortices`);
  - `docs/callbacks.md` (lines 63, 206-248);
  - `docs/how-to/find-vortices.md` (whole page);
  - `docs/api/index.md:63-86`;
  - `docs/how-to-guides.md:31,59`;
  - `docs/literature-examples.md:42,201-207`;
  - `docs/migration.md:170`;
  - a CHANGELOG entry.
- `pyproject.toml` `[dependency-groups] docs`: add `"PhaseUtils @ git+https://github.com/taladjidi/PhaseUtils@<S-commit>"` (S = the PhaseUtils commit that has stage 1 (+2a/2b if done); the fork, never `lkb`).

**Signatures**: the example's callback (in `examples/colliding_fluids_turbulence.py`, top level, replacing `track_vortices`):
`def track_vortices(simu, A, z, i, save_every, found, smoothing, floor=0.1) -> None` with body `if i % save_every == 0: found.append((z, *detect_vortices(field, smoothing, floor, spacing=(width / simu.NX, height / simu.NY), origin=(-width / 2, -height / 2), periodic=True)))` where `width, height = (float(e) for e in simu.window)` and `field = A` if PhaseUtils has stage 2a, else `simu.to_numpy(A)`. `detect_vortices`/`classify_vortices` imported from `PhaseUtils.vortices`. The same text goes in `docs/callbacks.md` and `docs/how-to/find-vortices.md`.

**Behaviour**: positions identical to NLSE's for the same field (same kernel, same bilinear zeros, same float64 window arithmetic); box rounding used `float(delta_X)` (float32 step) vs `width/NX` now: may differ only when `smoothing/step` is within float32 rounding of a .5 — accepted.

**Housekeeping**: `examples/vortex_shedding.py` (lines 284-291, 441-479, 571) lives on the other session's branch and calls `detect_vortices`/`track_vortices`: flag it to that session before merging; do not edit it here.

**Acceptance check** (NLSE repo, its own worktree)
- `git grep -n -i "plaquette\|detect_vortices\|classify_vortices\|track_vortices" -- NLSE native tests; echo rc=$?` -> only `rc=1`.
- `uv sync && uv run pytest -q; echo rc=$?` -> `rc=0`.
- `uv sync --group docs && uv run python examples/colliding_fluids_turbulence.py` (or its smoke option) exits 0.
- `uv run python -c "import NLSE, sys; assert 'numba' not in sys.modules and 'PhaseUtils' not in sys.modules"; echo rc=$?` -> `rc=0`.

**Baseline**: at 2c34fb64 the grep lists every file above, rc=0.

**Out of scope**: `examples/vortex_shedding.py`; NLSE's moments/radial kernels; PhaseUtils.

**Order**: 3 can start after stage 1 (host copy in the callback); for GPU mid-propagation detection it waits for 2a. 2a and 2b can run in parallel (they touch different files except `pyproject.toml` extras: 2a owns that edit). Owners: 2a implementer; 2b orchestrator decides open questions 1 and 4, then implementer; 3 implementer for deletions, orchestrator for the docs pages' prose.
