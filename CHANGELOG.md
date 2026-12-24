# Changelog

## Unreleased

### Fixed

- `SLM.phase_amplitude` gives 0 for an amplitude that is negative everywhere, as documented; it gave a full-strength pattern.
- `SLM.phase_amplitude` keeps the shape () of a 0-D NumPy input with a user grating; it returned (1,).

## 2.0.0

Installing from source now needs a C++20 compiler and CMake.

### Removed since 1.0.1

| Removed | Replacement |
| --- | --- |
| `velocity.vortex_detection` | `vortices.detect_vortices(np.exp(1j * phase))` |
| `velocity.phase_sum` | `vortices.detect_vortices` |
| `velocity.cluster_vortices` | `vortices.classify_vortices` |
| `velocity.build_pairs`, `edges_to_connect`, `grow_clusters`, `mutual_nearest_neighbors` | `vortices.classify_vortices` |
| `velocity.cluster_histogram`, `cluster_barycenters`, `cluster_radii` | the same names in `vortices`, which take the `members` and `offsets` of `classify_vortices`: `cluster_histogram(offsets)`, `cluster_barycenters(vortices, members, offsets)`, `cluster_radii(vortices, members, offsets, barys)`; `plot` now defaults to False |
| `velocity.velocity_fft` | `velocity.velocity` |
| `contrast.az_avg` | `velocity.az_avg` |
| `contrast.exp_angle_fast` | `contrast.exp_angle_fast_scalar`, which takes an array too |
| `contrast.disk` | build the mask with NumPy |
| `velocity.phase_sum_cp`, `vortex_detection_cp`, `velocity_fft_cp`; `contrast.az_avg_cp` | as for the names without `_cp`, given cupy arrays |
| `velocity.pair_correlations_cp` | none |
| the other `*_cp` functions | the same names without `_cp`, given cupy arrays |
| `fast_interp` module | `SLM.inv_sinc` for the SLM's inverse sinc, else `scipy.interpolate` |
| `plans=` of `im_osc_fast` and `im_osc_fast_t` | none, drop it |
| `contrast.im_osc` | `contrast.im_osc_fast(im, radius, center=(row, column))`: give the fringe peak's bin in the rfft2 spectrum, it is no longer searched, and a `radius` of at most min(column, Nx // 2 - column) + 1 |
| `contrast.contr` | `contrast.contr_fast`, for a fringe peak at (Ny // 4, Nx // 4); for another, `cont, field = im_osc_fast(im, radius, cont=True, center=(row, column))`, then `2 * abs(field) / abs(cont)` |
| `contrast.phase` | `skimage.restoration.unwrap_phase(contrast.phase_fast(im))`, for a fringe peak at (Ny // 4, Nx // 4); for another, unwrap `contrast.angle_fast(field)` of the `field` above |
| `cp=` of `comp_incomp_spectrum`, `corr_reduce` and `corr_spectra` | none, pass cupy arrays |
| `SLM.hyper_gaussian(value=)` | none, drop it |
| `numba`, `pyfftw`, `networkx`, `numbalsoda`, `tqdm` dependencies | none; `matplotlib` and `screeninfo` are now optional extras; `scikit-image` is no longer a dependency: install it to unwrap a phase |

### Changed

- `SLM.cross` takes `i0`, `j0` instead of `x0`, `y0`; `SLM.black_hole_phase_profile` requires `r_velocity`; `phase_amplitude` defaults to `cal_value=255`.
- `energy_spectrum` is divided by the pixel count.
- `energy` is the sum of |u|^2 over the pixels; 1.0.1 summed |rfft2(u)|^2 over the half spectrum, unnormalised.
- The amplitude of `im_osc_fast_t` is 1/4 of before.
- `kinetic_spectrum` takes the complex field instead of its phase: the velocity is weighted by the amplitude.
- `auto_correlate` and `cross_correlate` return (2 ny - 1, 2 nx - 1) lags, zero lag at (ny - 1, nx - 1), real for real fields; 1.0.1 returned complex (2 N, 2 N), zero lag at (N, N), on an N x N field. They are no longer divided by the size of the padded frame (2 N), and take the pixel size `d` (default 1), whose square multiplies them.
- `kinetic_spectrum` and `comp_incomp_spectrum` follow that scale: about 2 N d^2 times 1.0.1 on an N x N field, before the change of weight of `kinetic_spectrum`.
- `corr_reduce` and `corr_spectra` return one value per `r`, normalised at `r[0]`; 1.0.1 returned one per `k` and needed as many `r`.
- `drag_force` returns an array (..., 2) instead of the tuple (fx, fy) for one plane.
- `error_diffusion_dithering` returns a new array; 1.0.1 dithered its input in place. Its first argument is `image` instead of `ni`.

### Changed results

- `energy_spectrum`: the rings are rings of |k| on non-square fields.
- `ck`: the fraction of same-sign neighbours; 1.0.1 returned 0.5 for any vortices of charge 1 and -1.
- `centre`, `waist`.
- `im_osc_fast_t`: default radius on wide frames.
- `phase_fast(cont=True)`: the field's phase and the continuous part, at full resolution; 1.0.1 returned the continuous part's phase and the field, at half resolution.

### New errors

- `jrs` outside sqrt(5/8) <= |Mach| <= 1.
- `detect_vortices` on a spacing that is not finite and > 0.
- `kinetic_spectrum` on a real field, `drag_force` on a complex one.
- `ck` unless 1 <= `k` < the number of vortices.
- `SLMscreen` on an ambiguous or unknown monitor name.
- `im_osc_fast` and `phase_fast` with a filter radius over min(column, Nx // 2 - column) + 1 of the fringe peak (the default radius included), and `im_osc_fast_t` when its disk, cut to the output's band, crosses the same edge: the disk wrapped around the half spectrum, which could pick up DC.
