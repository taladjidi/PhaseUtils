# PhaseUtils native build and vortex move

Base `58ebf9f`. Stage 1 = `stage1.patch` (validated). Stages 2-4 = `SPECS.md`.

## Layout
- `native/CMakeLists.txt` (top), `native/cpu/`: `libphaseutils_cpu` (C++20, pthread pool from NLSE `2c34fb64`, `-ffp-contract=off`), header `include/phaseutils_cpu.h` = the ABI.
- `PhaseUtils/_native.py`: the loader. `PhaseUtils/kernels/`: `vortices.py` (columns, argument checks), `cpu.py` (ctypes). Stage 2 adds `shared_source/*.h`, `templating.py`, `cuda.py`, `cl.py`, `metal.py`.
- `PhaseUtils/vortices.py`: `detect_vortices`, `classify_vortices`, the cluster statistics.

## ABI and loader
Plain C, `phaseutils_cpu_*`, status int (0 ok, -1 no threads, -2 bad argument), `PHASEUTILS_CPU_ABI_VERSION 1`, which the loader checks (`stale build` error). Search order: `PHASEUTILS_NATIVE_LIB_DIR`, then every `PhaseUtils.__path__` entry's `_lib` (the editable install has two). ctypes releases the GIL.

## Build and wheel
scikit-build-core, `wheel.py-api="py3"`: one `py3-none-<platform>` wheel per OS/arch, not per Python. `sdist.exclude` allow-list (fixes the 33 MB sdist). `uv` rebuilds on `native/**` changes (`cache-keys`). Runtime deps unchanged: numpy, scipy, numba. Numba stays (owner, latest) for kernels off the live path.
Open: the macOS tag follows the build machine (`macosx_27_0`); release wheels need `MACOSX_DEPLOYMENT_TARGET` (e.g. 11.0) in CI.

## Vortex API (stage 1)
`detect_vortices(field, smoothing=1.0, floor=0.1, *, spacing=(1,1), origin=(0,0), periodic=False, capacity)` -> `Vortices(positions (n,2) x,y; charges; planes)`. It takes a plain field plus the grid, never a solver. Positions are bilinear zeros, sub-pixel, x along columns. This fixes F13: a vortex at a plaquette centre comes back exactly there.
NLSE's call is `spacing=(width/NX, height/NY), origin=(-width/2, -height/2), periodic=True`.
- `periodic=False` is the default. NLSE's kernel is periodic, and on a camera image that adds seam windings (the torus forces the total charge to 0). The kernel is unchanged; the seam plaquettes are dropped on the host.
- `classify_vortices(positions, charges)` -> `VortexClusters(dipoles, clusters)`. This is NLSE's k-d tree version; `cluster_vortices` is deleted.
- Breaking: `vortex_detection`, `phase_sum`, `cluster_vortices` go. The `r` multi-radius filter is replaced by the intensity mask; `plot` is dropped. The stats move to `PhaseUtils.vortices`; `ck` stays in velocity, numba.
- The plane mean for the mask is BLAS `vdot`: 2.1 ms vs 12.0 ms for `np.mean(abs**2)` at UHD c64, 1.3e-3 relative off float64.

## Live path: 3840x2160 uint16 at 60 FPS = 16.7 ms/frame
M3 Max (12P+4E), Python 3.12.16, numpy 2.5.5, scipy 1.18.1, numba 0.68.1, mlx 0.32.5, 16 threads.
- Frame: a synthetic speckle interferogram, about 22k vortices.
- Timings are the median of 11 runs (CPU) and 21 runs (MLX).
- *est*: closed form, not measured.

| stage | CPU now (ms) | target | C++ CPU | CUDA | Metal (MLX, measured) |
|---|---|---|---|---|---|
| upload 16.6 MB | - | <1, overlapped | - | 0.66 est (25 GB/s PCIe4) | 0.64 (+cast to f32) |
| rfft2 | 6.4 (uint16 -> f64) / 2.3 (f32) | 1 | 2.3 | <1 est (cuFFT) | 0.87 |
| demod (mask, shift, zero) | 9.9 (in im_osc_fast) | 0.5 | ~1 est | yes | yes |
| ifft2 c64 full frame | 5.2 | 2 | 5.2 | <1 est | 1.6 |
| angle | 3.0 (numba) | 1 | ~3 | yes | 1.1 |
| detect_vortices | 184 old -> 5.7 (floor 0.1) / 8.0 (floor 0) | 3 | 3.1 kernel + host | <1 est | ~1 est |
| total | 208 old (phase_fast + vortex_detection); 30 after stage 1 | 16.7 | ~17: does not fit at full resolution | fits | 3.4 measured for rfft2+demod+ifft2+angle, ~5 with detection |
| velocity + helmholtz_decomp (1080x1920 c64) | 129 old on the M3 Max (velocity(phase) 46 + helmholtz 84; a field raised TypeError) | 3 | 9.0 (M3 Max, 16 threads) / 31.9 (box, 8 threads) | 2.8 (RTX 3050) | 1.6 |

- Flagged, fits on no backend as is: `classify_vortices` takes 69 ms for 22k vortices, which is sequential host work.
  - Run it off the frame loop (every Nth frame, or a worker); or
  - port it native (stage 4).
- At 2048² everything is about half the UHD time: `im_osc_fast` 12 ms, detection 3 ms.

### FFT sizes
- 3840 = 2^8·3·5 and 2160 = 2^4·3^3·5 are both 5-smooth, so pocketfft, cuFFT, VkFFT and MLX run them mixed-radix without padding.
- Padding would move the carrier off its bin and add edge ringing. Never pad.
- DCI 4096x2160 changes nothing: 4096 is a power of two.
- The real lever is decimation. The demodulated band is radius N/4, so an ifft2 at half size per axis is 1/4 the work for the ifft, the angle and the detection. This is the trade `im_osc_fast_t` already makes.
  - With decimation the C++ CPU path fits (about 7 ms, est).
  - Owner: does live detection need full-resolution positions?

### FFT per backend
- CUDA: cuFFT through cupy (stage 2). VkFFT CUDA (header-only, NVRTC) only if stage 3 wants one native FFT across backends.
- Metal: `mlx.fft`, measured above (stage 2); the VkFFT Metal backend in stage 3.
- CPU: scipy.fft now (decision 6); pocketfft C++ or VkFFT-CPU are not worth it, since scipy is already pocketfft.
- OpenCL: pyvkfft. Off the live path unless asked.

## Device-field interface (stage 2)
- Dispatch on the array's type, `type(A).__module__.split(".")[0]`, with a `match` over the backends:
  - `numpy` -> `kernels.cpu`, `cupy` -> `kernels.cuda`, `pyopencl` -> `kernels.cl`, `mlx` -> `kernels.metal`;
  - anything else raises TypeError.
- No NLSE import, and no native GPU library in stage 2. The kernels come from NLSE's shared header `vortices.h` and compile at run time: cupy `RawKernel`, pyopencl `Program`, `mx.fast.metal_kernel`. The templating is copied without mako.
- Only the list, the corners and one float per plane come back to the host. The plane mean is computed on the device by the array library.
- The live path: `im_osc_fast`, `phase_fast` and `angle` work on the array's own module (`xp`, with `xp.fft`), so frame -> field -> vortices stays on the device.
- Upload overlap: the caller uploads frame n+1 while frame n computes. For CUDA that means cupy streams and pinned memory; MLX is unified memory, so its upload is a cast.
- Extras: `cuda = cupy-cuda12x`, `metal = mlx` (darwin arm64), `opencl = pyopencl`.

## Stages
1. **Stage 1 (this patch):** the build, the CPU library, `detect_vortices` and `classify_vortices`, NLSE's tests ported, F13 fixed.
2. **Stage 2 (SPECS 2a, 2b):** the device vortex kernels and the device-generic live path (`xp`). This meets the budget on GPU with no new native library.
3. **Stage 3 (SPECS 3):** NLSE's side. NLSE keeps no vortex code. PhaseUtils becomes a `docs` dependency group pinned to a fork commit, and the example callbacks call PhaseUtils.
   - It can follow stage 1 with a host copy (`simu.to_numpy(A)`).
   - For mid-propagation GPU detection it has to follow stage 2.
   - NLSE stays numba-free at runtime either way: numba only comes in through the docs group.
4. **Stage 4 (only if stage 2 misses on the real camera or GPU):**
   - native `libphaseutils_cuda` / `libphaseutils_metal`, with VkFFT, one fused demod+angle kernel and a C entry point for the camera SDK;
   - native classify.

## Open questions for the owner
1. Should live detection run at full resolution or decimated (it decides whether the CPU path can work)? Camera spec and target GPU?
2. Defaults: `smoothing=1 px`, `floor=0.1` mask almost all of a speckle field's vortices (3 of 22k kept). Should the default be `floor=0`, or a smoothing tied to the speckle grain?
3. `classify_vortices` per frame: should it run off the loop or go native?
4. Should `im_osc_fast` cast uint16 to float32 before the rfft2? It saves 4 ms per frame on CPU; this is a precision vs speed call.
5. HANDOFF decisions 1, 2 and 5 are superseded by the owner's later messages: NLSE keeps no vortex code, numba stays, and native is used where compute-heavy. HANDOFF should say so.
