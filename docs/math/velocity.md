# Velocity and the Helmholtz decomposition

{func}`~PhaseUtils.velocity.velocity` returns the phase gradient of a field,
and {func}`~PhaseUtils.velocity.helmholtz_decomp` splits the density-weighted
velocity into its incompressible and compressible parts, as
[Bradley and Anderson, Phys. Rev. X 2, 041001 (2012)](https://doi.org/10.1103/PhysRevX.2.041001)
([arXiv:1204.1103](https://arxiv.org/abs/1204.1103)), Sec. II D. Gallery:
{doc}`/auto_examples/plot_uniform_flow`, {doc}`/auto_examples/plot_helmholtz`.

## The phase gradient

For $\psi = |\psi|\,e^{i\varphi}$ the velocity is
$\operatorname{Im}(\psi^*\nabla\psi)/|\psi|^2 = \nabla\varphi$, in rad per unit
of the grid step $\delta$ (multiply by $\hbar/m$ for a matter wave). Along each
axis the code differentiates the phase as
[`numpy.gradient`](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html)
would the unwrapped one
({src}`velocity.cpp L28-L49 <native/cpu/velocity.cpp#L28-L49>`): each link's
step is wrapped as [`numpy.unwrap`](https://numpy.org/doc/stable/reference/generated/numpy.unwrap.html)
wraps it,

$$
W(s) = \begin{cases} s - 2\pi\,\operatorname{rint}(s / 2\pi) & |s| > \pi\\
s & \text{otherwise,}\end{cases}
$$

and a point's derivative is the mean of its two links' steps, one link's at an
edge:

$$
\partial_x\varphi_j = \frac{W(\varphi_{j+1}-\varphi_j) + W(\varphi_j-\varphi_{j-1})}{2\delta},
\qquad
\partial_x\varphi_0 = \frac{W(\varphi_1-\varphi_0)}{\delta},
\qquad
\partial_x\varphi_{n-1} = \frac{W(\varphi_{n-1}-\varphi_{n-2})}{\delta}.
$$

A plane wave $e^{i\mathbf k\cdot\mathbf r}$ has every step $k_x\delta$: it
comes back as exactly $\mathbf k$ for $|k_x\delta|, |k_y\delta| < \pi$, and
aliased to $k_x - 2\pi/\delta$ past it (it is $\mathbf k$ modulo the grid's
reciprocal lattice). The output is `(2, rows, cols)`, $v_x$ along the columns
first.

## The density-weighted velocity

{func}`~PhaseUtils.velocity.helmholtz_decomp` and the spectra weight the
velocity by the amplitude, Bradley and Anderson's
$\mathbf u = \sqrt\rho\,\mathbf v$ (Sec. II D), here $\mathbf u = |\psi|\nabla\varphi$
({src}`velocity.py L145-L172 <PhaseUtils/velocity.py#L145-L172>`), so that the
kinetic energy is $\tfrac m2\int|\mathbf u|^2\,d^2r$ (their Eq. (25)).

## Helmholtz decomposition

$\mathbf u = \mathbf u^i + \mathbf u^c$ with $\nabla\cdot\mathbf u^i = 0$ and
$\nabla\times\mathbf u^c = 0$ (Sec. II D). In Fourier space the compressible
part is the projection of $\hat{\mathbf u}$ on $\mathbf k$
({src}`velocity.cpp L119-L143 <native/cpu/velocity.cpp#L119-L143>`):

$$
\hat{\mathbf u}^c(\mathbf k) = \frac{\mathbf k\,(\mathbf k\cdot\hat{\mathbf u}(\mathbf k))}{|\mathbf k|^2},
\qquad \hat{\mathbf u}^c(0) = 0,
\qquad \mathbf u^i = \mathbf u - \mathbf u^c,
$$

with $\hat{\mathbf u}$ the `rfft2` of each component and $\mathbf k$ numpy's
`fftfreq` of each axis
({src}`frequency <native/cpu/velocity.cpp#L112-L117>`; the scale of $\mathbf k$
cancels). The uniform flow, $\mathbf k = 0$, is both divergence- and curl-free:
it goes to $\mathbf u^i$. The projection treats the plane as periodic, the
finite differences above do not: a field whose phase does not wrap round the
plane leaves a little of its gradient in $\mathbf u^i$ at the edges
($1.5\times10^{-4}$ of the flow in {doc}`/auto_examples/plot_helmholtz`).

## Energies

{func}`~PhaseUtils.velocity.energy` returns
$\sum_{\text{pixels}}|\mathbf u^c|^2$ and $\sum_{\text{pixels}}|\mathbf u^i|^2$,
both components, with no $\tfrac12$ or $\delta^2$
({src}`velocity.py L231-L246 <PhaseUtils/velocity.py#L231-L246>`).
{func}`~PhaseUtils.velocity.energy_spectrum` splits each into rings of
$|\mathbf k|$ of $|\hat{\mathbf u}|^2/(N_yN_x)$ over the whole spectrum, ring
$n$ holding the modes whose $|\mathbf k|$ rounds to
$n\,2\pi/(\min(N_y,N_x)\,\delta)$ ({src}`velocity.py L249-L276 <PhaseUtils/velocity.py#L249-L276>`); by
[Parseval's theorem](https://en.wikipedia.org/wiki/Parseval%27s_theorem)
the rings add up to {func}`~PhaseUtils.velocity.energy`. For the energy
spectra as Bradley and Anderson define them, see {doc}`spectra`.
