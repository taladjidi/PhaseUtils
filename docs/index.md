# PhaseUtils

*Utilities to retrieve and process the phase of optical fields.*

PhaseUtils turns off-axis interferograms into complex fields, and fields into
velocities, vortices and their clusters, and energy spectra; it also draws
phase masks for spatial light modulators. Every per-frame function takes a
numpy, cupy or MLX array and computes where the array is: on the CPU through
the compiled `libphaseutils_cpu`, on CUDA and Metal through the same kernels.
A live path (`PhaseUtils.live`) processes a 4K camera's ring buffer within a
60 Hz frame on a GPU.

## Installation

With [uv](https://docs.astral.sh/uv/) (needs a C++20 compiler and CMake, which
build the native library):

```bash
uv add git+https://github.com/taladjidi/PhaseUtils@feat/native-build
```

Extras: `cuda` (cupy), `metal` (MLX), `plot` (matplotlib), `contrast`
(scikit-image) and `slm` (opencv-python, screeninfo), for example
`uv add "PhaseUtils[metal,plot] @ git+https://github.com/taladjidi/PhaseUtils@feat/native-build"`.

## Example

The field of an off-axis interferogram, its carrier at the default
quarter-frequency peak:

```python
from PhaseUtils.contrast import im_osc_fast

field = im_osc_fast(interferogram)
```

## Documentation

- [**Gallery**](auto_examples/index): runnable examples on synthetic fields,
  each checked against its closed form.
- [**Maths**](math/index): what each function computes, every formula linked
  to its paper or to the line of code that computes it.
- [**API**](api/index): every public function and class.

```{toctree}
:hidden:
:caption: Guides

Example gallery <auto_examples/index>
```

```{toctree}
:hidden:
:caption: Explanation

math/index
```

```{toctree}
:hidden:
:caption: Reference

api/index
```
