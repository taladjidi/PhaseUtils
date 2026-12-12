# PhaseUtils
*A selection of utilities to retrieve and process phase information of optical fields*

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
uv add git+https://github.com/Quantum-Optics-LKB/PhaseUtils
```

Optional extras: `plot` (matplotlib), `contrast` (scikit-image) and `slm` (opencv-python, screeninfo). For example:

```bash
uv add "PhaseUtils[plot,contrast,slm] @ git+https://github.com/Quantum-Optics-LKB/PhaseUtils"
```

## Dependencies

- `numpy`
- `scipy`
- `numba` (interim, native kernels will replace it)
- optional: `matplotlib` (`plot`), `scikit-image` (`contrast`), `opencv-python` and `screeninfo` (`slm`)

### GPU computing

The GPU (`cupy`, `*_cp`) functions were removed. Native kernels will bring GPU support back.

## `contrast.py`

This code contains all the functions necessary to retrieve the phase from an off-axis interferogram as presented in [this preprint](https://arxiv.org/abs/2202.05764).
It is fast enough for phase recovery in real time.

The detailed tutorial of the process is explained in the [`demo_contrast`](examples/demo_contrast.ipynb) Jupyter notebook.

## `monitor_phase.py`

A set of live viewers for lab use:
- `monitor_fourier_fringes` will display a live window with the two Fourier quadrans to align the interferometer.
- `monitor_phase` will display a live window with the phase and intensity of the field.
- `monitor_fourier_space` will display a live window with the Fourier space of the field.
The last function is especially useful since transforming the field instead of imaging directly the Fourier space after a lens allows to get a much better dynamic range.

## `SLM.py`

A small utility to display a borderless window to control SLM and DMD's in display mode. 
The `phase_amplitude` function allows to display a modulated grating allowing to control phase and intensity of a beam according to the technique presented in [this paper](https://opg.optica.org/abstract.cfm?URI=ao-42-11-2003).

## `velocity.py`

A set of utilities to study 2D turbulence in fluids of light. The main code is `velocity.py` which contains all utilities to analyze the phase of the fluid in order to retrieve the velocity fields, detect vortices and cluster them in order to extract useful statistical properties. The code can be easily adapted to a wider variety of physical situations since it only relies on the information given by a 2D velocity field.

### How does it work ?

The code contains three main routines : 
- `helmholtz_decomp` to extract both the compressible and incompressible velocities of the flow using the Helmholtz decomposition into rotationnal and irrotationnal parts
- `vortex_detection` to detect vortices
- `cluster_vortices` to cluster vortices into dipoles and clusters of same sign vortices.

A sample phase front is in `examples/v500_1_phase.txt`.

### Velocity fields 

![v_inc](assets/v_inc.png)
In the context of fluids of light, one can define the speed of the fluid as the gradient of its phase : if $E = E_0 e^{i\phi}$ then the speed of the fluid in the transverse plane is simply $v =k_0 \nabla_\perp \phi$ (with $k_0$ the wavenumber and $\nabla_\perp = \partial_x+\partial_y$).\
The function `velocity` computes exactly this starting from a phase distribution $\phi$. Note that it also unwraps the phase to avoid potentially problematic phase jumps.\
From this, the function `helmholtz_decomp` retrieves the compressible and incompressible flows using the Helmholtz decomposition.

### Vortex detection
![vortex](assets/vortex_detection.png)
Vortex detection is carried out by brute force calculation of the circulation of the phase gradient on a 4 pixel closed contour. If a pixel is in the position $i, j$, then $\sum_{i,i+1, j, j+1}\nabla\phi_{i,j}= m2\pi,~m\in\mathbf{Z}$ [as explained here](https://www.google.com/url?sa=t&rct=j&q=&esrc=s&source=web&cd=&cad=rja&uact=8&ved=2ahUKEwjB9qyC27D6AhWKZMAKHQNuD8gQFnoECBUQAQ&url=https%3A%2F%2Fopg.optica.org%2Fabstract.cfm%3Furi%3Doe-20-5-4988&usg=AOvVaw1tuvDn9DdnRWvQxqjd1SVL).

### Vortex clustering
![cluster](assets/clusters.png)
Once we have detected vortices, one interesting observable to compute is how they cluster. For this the rules followed are :
- A pair of vortices of opposite sign that are mutual nearest neighbors are considered as a dipole
- Any pair of same sign vortices that are closer to each other than either is to an opposite sign vortices are put in the same cluster 
(see [this paper](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.112.145301) for more details).

Clustering builds a dense pair-distance matrix between the vortices, which costs $O(N^2)$ memory.\
We then apply the first rule with `_dipoles`: `_mutual_opposite_pairs` finds the opposite-sign mutual nearest neighbors, which leave as dipoles, and this is repeated until no dipole is left.\
Then, `_same_sign_edges` applies the second rule to the remaining vortices: two same-sign vortices are linked when they are closer to each other than either is to an opposite-sign vortex. These links form an undirected graph whose nodes are the remaining vortices.\
Finally, the clusters are the connected components of this graph, found with `scipy.sparse.csgraph.connected_components`. 

### Examples and tests

An overview is presented within the `examples/demo_contrast.ipynb` Jupyter notebook.
It explains the principles of off-axis holography.
A sample of real phase data is given `v500_1_phase.txt` : a 1024 by 1024 array that contains 2981 vortices.

## License

GPL-3.0, see [LICENSE](LICENSE).

## Other references
[VortexDistributions.jl](https://github.com/AshtonSBradley/VortexDistributions.jl) A Julia based implementation of the authors of the excellent paper about clustering. Lacks the clustering routines on the main branch. 
