# <img src="assets/icon.png" alt="" width="48" align="center"> PhaseUtils
*A selection of utilities to retrieve and process phase information of optical fields*

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
uv add git+https://github.com/taladjidi/PhaseUtils@main
```

Optional extras: `plot` (matplotlib), `contrast` (scikit-image) and `slm` (opencv-python, screeninfo). For example:

```bash
uv add "PhaseUtils[plot,contrast,slm] @ git+https://github.com/taladjidi/PhaseUtils@main"
```

## Dependencies

- `numpy`
- `scipy`
- `numba` (the remaining JIT kernels of `SLM.py`)
- optional: `matplotlib` (`plot`), `scikit-image` (`contrast`), `opencv-python` and `screeninfo` (`slm`)

### GPU computing

Native CUDA (`cupy`, extra `cuda`) and Metal (MLX, extra `metal`) kernels run the array functions where the arrays are.

## `contrast.py`

This code contains all the functions necessary to retrieve the phase from an off-axis interferogram as presented in [this preprint](https://arxiv.org/abs/2202.05764).
It is fast enough for phase recovery in real time.

The detailed tutorial of the process is explained in the [`demo_contrast`](examples/demo_contrast.ipynb) Jupyter notebook.

Every per-frame function (`im_osc_fast`, `im_osc_fast_t`, `phase_fast`, `contr_fast`, `angle_fast`, `carrier_offset`, ...) takes a numpy, cupy or MLX array and returns arrays of the same library (`carrier_offset` reads the tilt as the band's centroid or, given a frame at rest, as the rigid shift of the band's power from it), computed in float32 / complex64: on the CPU through `libphaseutils_cpu` and `scipy.fft`, on CUDA and Metal through the shared kernels of `PhaseUtils/kernels/shared_source/contrast.h` and the library's FFT. `im_osc`, `contr`, `phase`, `centre` and `waist` run on the host and give their arrays back on the input's backend.

### Live phase retrieval: `live.py`

`Live` reads a camera's ring buffer of uint16 frames (`Ring`: base address, slot count, slot and row strides), registered once, and returns per slot the field on the decimated grid of `im_osc_fast_t`, its phase, and on demand the carrier offset (kx, ky), the velocity, the vortices and their clusters. The carrier's center and radius are fixed once; an optional reference amplitude (`contrast.reference_amplitude` of the reference arm's intensity) divides each frame. On the CPU a slot is a strided numpy view, on Metal an MLX array aliasing it through DLPack, on CUDA a page-locked upload overlapped with the previous frame's compute:

```python
from PhaseUtils.kernels import Backend
from PhaseUtils.live import Live, Ring, Stage

live = Live(Ring.of(buffer), Backend.CUDA, center=(540, 960), radius=480, pitch=3.45e-6)
loaded = live.load(0)
for slot in range(1, slots):
    following = live.load(slot)  # uploads while this frame is computed
    frame = live.process(loaded, Stage.PHASE)
    loaded = following
live.close()
```

`uv run python bench/live.py` times every stage at 2160 x 3840 on each backend (a synthetic speckle interferogram with about 22k vortices, `bench/frames.py`) against a 60 Hz camera's 16.7 ms.

## `monitor_phase.py`

A set of live viewers for lab use:
- `monitor_fourier_fringes` will display a live window with the two Fourier quadrans to align the interferometer.
- `monitor_phase` will display a live window with the phase and intensity of the field.
- `monitor_fourier_space` will display a live window with the Fourier space of the field.
The last function is especially useful since transforming the field instead of imaging directly the Fourier space after a lens allows to get a much better dynamic range.

## `SLM.py`

A small utility to display a borderless window to control SLM and DMD's in display mode. 
The `phase_amplitude` function allows to display a modulated grating allowing to control phase and intensity of a beam according to the technique presented in [this paper](https://opg.optica.org/abstract.cfm?URI=ao-42-11-2003).

Its array functions (`phase_amplitude`, `phase_only`, `inv_sinc`, `grating`, `error_diffusion_dithering` and the pattern generators) run where the arrays are and return arrays of the same kind: numpy, cupy or MLX. The generators, which take sizes rather than arrays, take a keyword `backend=Backend.CUDA` or `Backend.METAL` (`from PhaseUtils.kernels import Backend`). `phase_amplitude` and `phase_only` are float32 CUDA and Metal kernels on the devices (under 1 ms at 1920x1200). `error_diffusion_dithering` runs its rows in parallel in C++ (`native/cpu`), bit for bit the sequential scan; device images are dithered there and copied back. It returns a new array and leaves its input unchanged. `bench/slm.py` times them.

## `velocity.py`

A set of utilities to study 2D turbulence in fluids of light. The main code is `velocity.py` which contains all utilities to analyze the phase of the fluid in order to retrieve the velocity fields, detect vortices and cluster them in order to extract useful statistical properties. The code can be easily adapted to a wider variety of physical situations since it only relies on the information given by a 2D velocity field.

### How does it work ?

The code contains three main routines : 
- `helmholtz_decomp` to extract both the compressible and incompressible velocities of the flow using the Helmholtz decomposition into rotationnal and irrotationnal parts
- `vortices.detect_vortices` to detect vortices
- `vortices.classify_vortices` to sort vortices into dipoles and clusters of same sign vortices.

A sample phase front is in `examples/v500_1_phase.txt`.

### Velocity fields 

![v_inc](assets/v_inc.png)
In the context of fluids of light, one can define the speed of the fluid as the gradient of its phase : if $E = E_0 e^{i\phi}$ then the speed of the fluid in the transverse plane is simply $v =k_0 \nabla_\perp \phi$ (with $k_0$ the wavenumber and $\nabla_\perp = \partial_x+\partial_y$).\
The function `velocity` computes this from a phase $\phi$ or from the field itself, as numpy, cupy or MLX arrays (the result is on the input's library, in float32): each step between neighbouring pixels is the phase difference wrapped into $[-\pi, \pi]$, so a plane wave $e^{i(k_x x + k_y y)}$ gives exactly $v = +(k_x, k_y)$, with $x$ along the columns and $y$ along the rows.\
From this, the function `helmholtz_decomp` retrieves the compressible and incompressible flows using the Helmholtz decomposition.

### Vortex detection
![vortex](assets/vortex_detection.png)
`detect_vortices(field)` takes a complex field (a phase map is `np.exp(1j * phase)`) and counts the winding of its phase round each plaquette of 4 neighbouring pixels: if a pixel is in the position $i, j$, then $\sum_{i,i+1, j, j+1}\nabla\phi_{i,j}= m2\pi,~m\in\mathbf{Z}$ [as explained here](https://www.google.com/url?sa=t&rct=j&q=&esrc=s&source=web&cd=&cad=rja&uact=8&ved=2ahUKEwjB9qyC27D6AhWKZMAKHQNuD8gQFnoECBUQAQ&url=https%3A%2F%2Fopg.optica.org%2Fabstract.cfm%3Furi%3Doe-20-5-4988&usg=AOvVaw1tuvDn9DdnRWvQxqjd1SVL).\
A winding is kept where the intensity, averaged over a box of side `2 smoothing` about it, is at least `floor` times the plane's mean, which drops the singularities of the dark noise. Each vortex is placed at the zero of the field's bilinear interpolant on its plaquette, in pixels with x along the columns (or in the units of `spacing`, from `origin`). The box is clipped to the plane, or wraps with `periodic=True`, which also keeps the windings across the edges.\
It runs where the field is: C++ (`native/cpu`, built by `uv sync`) for numpy, CUDA for cupy and Metal for MLX, in complex64, and returns arrays of the same kind (positions in float32 on MLX), ready for `classify_vortices`.

### Vortex clustering
![cluster](assets/clusters.png)
Once we have detected vortices, one interesting observable to compute is how they cluster. For this the rules followed are :
- A pair of vortices of opposite sign that are mutual nearest neighbors are considered as a dipole
- Any pair of same sign vortices that are closer to each other than either is to an opposite sign vortices are put in the same cluster 
(see [this paper](https://doi.org/10.1103/PhysRevLett.110.104501) for more details).

`classify_vortices(positions, charges)` applies the first rule: the opposite-sign mutual nearest neighbours leave as dipoles, and this is repeated until no dipole is left; ties go to the lowest indices.\
Then two same-sign vortices of the rest are linked when they are closer to each other than either is to an opposite-sign vortex, and the clusters are the connected sets of these links.\
It runs where the arrays are: C++ k-d trees (`native/cpu`) for numpy; for cupy and MLX the first rule's rounds run in CUDA or Metal, a tie lattice's or a dense core's on the CPU, and the second rule on the CPU. It returns arrays of the same kind: `dipoles`, an `(m, 2)` array of index pairs, and the clusters flat, as `members` and `offsets` (cluster `c` is `members[offsets[c]:offsets[c + 1]]`, its size `np.diff(offsets)[c]`).
The CPU and CUDA compare distances as `dx * dx + dy * dy` in float64 and agree index for index; Metal has no float64, so it compares them in float32, where near ties may pair otherwise.
`cluster_histogram(offsets)`, `cluster_barycenters(positions, members, offsets)` and `cluster_radii(positions, members, offsets, barycenters)` take the flat clusters, numpy, cupy or MLX, and return arrays of the same kind.

### Examples and tests

An overview is presented within the `examples/demo_contrast.ipynb` Jupyter notebook.
It explains the principles of off-axis holography.
A sample of real phase data is given `v500_1_phase.txt` : a 1024 by 1024 array that contains 2981 vortices.

## License

GPL-3.0, see [LICENSE](LICENSE).

## Other references
[VortexDistributions.jl](https://github.com/AshtonSBradley/VortexDistributions.jl) A Julia based implementation of the authors of the excellent paper about clustering. Lacks the clustering routines on the main branch. 
