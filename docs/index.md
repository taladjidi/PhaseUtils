# PhaseUtils

Utilities to retrieve and process the phase of optical fields: off-axis
interferograms to fields, fields to velocities, vortices and their clusters,
energy spectra, and phase masks for spatial light modulators. Every per-frame
function takes a numpy, cupy or MLX array and computes where the array is: on
the CPU through the compiled `libphaseutils_cpu`, on CUDA and Metal through
the same kernels.

```bash
uv add git+https://github.com/Quantum-Optics-LKB/PhaseUtils
```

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
