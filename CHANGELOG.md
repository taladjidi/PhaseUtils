# Changelog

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
| `phase(masks=)` | none, drop it |
| `SLM.hyper_gaussian(value=)` | none, drop it |
| `numba`, `pyfftw`, `networkx`, `numbalsoda`, `tqdm` dependencies | none; `matplotlib`, `scikit-image` and `screeninfo` are now optional extras |

### Changed

- `SLM.cross` takes `i0`, `j0` instead of `x0`, `y0`; `SLM.black_hole_phase_profile` requires `r_velocity`; `phase_amplitude` defaults to `cal_value=255`.
- `energy_spectrum` is divided by the pixel count.
- `energy` is the sum of |u|^2 over the pixels; 1.0.1 summed |rfft2(u)|^2 over the half spectrum, unnormalised.
- The amplitude of `im_osc_fast_t` is 1/4 of before.

### Changed results

- `energy_spectrum`: the rings are rings of |k| on non-square fields.
- `im_osc`: carrier and tilt.
- `centre`, `waist`.
- `im_osc_fast_t`: default radius on wide frames.

### New errors

- `im_osc` on a frame without a fringe spot.
- `jrs` outside sqrt(5/8) <= |Mach| <= 1.
- `detect_vortices` on a spacing that is not finite and > 0.
- `SLMscreen` on an ambiguous or unknown monitor name.
