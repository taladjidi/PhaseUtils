# Kinetic energy spectra

{func}`~PhaseUtils.velocity.kinetic_spectrum` and
{func}`~PhaseUtils.velocity.comp_incomp_spectrum` compute the
angle-integrated energy spectra of
[Bradley and Anderson, Phys. Rev. X 2, 041001 (2012)](https://doi.org/10.1103/PhysRevX.2.041001)
([arXiv:1204.1103](https://arxiv.org/abs/1204.1103)), per unit mass, from
the auto-correlation of the density-weighted velocity
$\mathbf u = |\psi|\nabla\varphi$ (see {doc}`velocity`). Gallery:
{doc}`/auto_examples/plot_kinetic_spectrum`.

## The spectrum

Bradley and Anderson define, for each component $j = x, y$ of
$\mathbf u^i$ (and likewise of $\mathbf u^c$ and $\mathbf u$), Eqs. (31) and (32),

$$
F_j(\mathbf k) = \frac{1}{2\pi}\int d^2r\,e^{-i\mathbf k\cdot\mathbf r}\,u_j(\mathbf r),
\qquad
E(k) = \frac{mk}{2}\sum_{j=x,y}\int_0^{2\pi}d\phi_k\,|F_j(\mathbf k)|^2 .
$$

With the auto-correlation
$C_j(\mathbf r) = \int d^2x\,u_j(\mathbf x)\,u_j(\mathbf x + \mathbf r)$,
$|F_j(\mathbf k)|^2 = \frac{1}{4\pi^2}\int d^2r\,C_j(\mathbf r)\,e^{-i\mathbf k\cdot\mathbf r}$
([Wiener–Khinchin](https://en.wikipedia.org/wiki/Wiener%E2%80%93Khinchin_theorem)),
and $\int_0^{2\pi}d\phi_k\,e^{-i\mathbf k\cdot\mathbf r} = 2\pi J_0(kr)$
([Bessel function, integral representation](https://dlmf.nist.gov/10.9.E1)),
so

$$
E(k) = m\,\frac{k}{2\pi}\int d^2r\,C(\mathbf r)\,J_0(k r),
\qquad C = \tfrac12\,(C_x + C_y).
$$

This is what the code computes with $m = 1$: $C$ is the mean of the two
components' auto-correlations
({src}`velocity.py L497-L507 <PhaseUtils/velocity.py#L497-L507>`), each the
zero-padded sum $\delta^2\sum_{\mathbf x} u_j(\mathbf x)\,u_j(\mathbf x+\mathbf r)$
({src}`velocity.py L424-L465 <PhaseUtils/velocity.py#L424-L465>`), and
{func}`~PhaseUtils.velocity.bessel_reduce` sums
$\frac{k}{2\pi}\,\delta^2\sum_{\mathbf r}\operatorname{Re}C(\mathbf r)\,J_0(k|\mathbf r|)$
over the lags in float64
({src}`velocity.py L468-L494 <PhaseUtils/velocity.py#L468-L494>`,
{src}`velocity.cpp L259-L275 <native/cpu/velocity.cpp#L259-L275>`), the four
lags $(\pm a, \pm b)$, which share $|\mathbf r|$, folded first
({src}`velocity.cpp L229-L249 <native/cpu/velocity.cpp#L229-L249>`).
{func}`~PhaseUtils.velocity.kinetic_spectrum` takes $\mathbf u$,
{func}`~PhaseUtils.velocity.comp_incomp_spectrum` its two parts
({src}`velocity.py L510-L555 <PhaseUtils/velocity.py#L510-L555>`).

## Two checks

The spectrum integrates to the kinetic energy: $\int_0^\infty dk\,k\int d\phi_k$
is $\int d^2k$, and Parseval's theorem for $F_j$ gives

$$
\int_0^\infty E(k)\,dk = \frac m2\int d^2r\,|\mathbf u|^2 = E_K,
$$

Bradley and Anderson's Eq. (25). On a grid of step $\delta$ the integral stops
at the Nyquist wavenumber $\pi/\delta$: for the gallery's vortex it gives
$0.99890\,E_K$.

The parts add up: $\hat{\mathbf u}^c$ is parallel to $\mathbf k$ and
$\hat{\mathbf u}^i$ orthogonal to it, so
$\sum_j|F^i_j + F^c_j|^2 = \sum_j|F^i_j|^2 + \sum_j|F^c_j|^2$ at every $\mathbf k$
and $E(k) = E_i(k) + E_c(k)$, the spectral form of $E_K = E_i + E_c$
(Eq. (29)). The code's projection is periodic and its correlation zero-padded,
which leaves a gap of $1.7\times10^{-5}$ of the peak in the gallery.

## Power laws

For a single vortex of core size $\xi$, Bradley and Anderson find
$E_i(k) \propto \Omega\xi^3/(k\xi)$ for $k\xi \ll 1$ (Eq. (40)), from the
$1/r$ far-field flow, and $E_i(k) \propto \Lambda^2\Omega\xi^3/(k\xi)^3$ for
$k\xi \gg 1$ (Eq. (41)), from the core; the $k^{-3}$ tail holds for any
configuration of $N$ vortices (Eq. (68)).
