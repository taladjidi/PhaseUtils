# Off-axis demodulation

{func}`~PhaseUtils.contrast.im_osc_fast`,
{func}`~PhaseUtils.contrast.im_osc_fast_t`,
{func}`~PhaseUtils.contrast.carrier_offset` and
{func}`~PhaseUtils.contrast.contr_fast` recover a field from one off-axis
interferogram by Fourier filtering, the method of
[Takeda, Ina and Kobayashi, J. Opt. Soc. Am. 72, 156 (1982)](https://doi.org/10.1364/JOSA.72.000156).
Gallery: {doc}`/auto_examples/plot_demodulation`,
{doc}`/auto_examples/plot_fringe_contrast`.

## The interferogram

A probe $E$ interferes with a reference $E_\mathrm{ref}$ tilted by the carrier
$\mathbf k_c$
({src}`contrast.py L476-L480 <PhaseUtils/contrast.py#L476-L480>`):

$$
I(\mathbf r) = \left|E_\mathrm{ref}(\mathbf r)\,e^{-i\mathbf k_c\cdot\mathbf r}
+ E(\mathbf r)\right|^2
= |E_\mathrm{ref}|^2 + |E|^2
+ E_\mathrm{ref}^*E\,e^{i\mathbf k_c\cdot\mathbf r}
+ E_\mathrm{ref}E^*\,e^{-i\mathbf k_c\cdot\mathbf r}.
$$

With $\tilde I(m_y, m_x) = \sum_{n_y, n_x} I(n_y, n_x)\,
e^{-2\pi i (m_y n_y / N_y + m_x n_x / N_x)}$, numpy's
[`rfft2`](https://numpy.org/doc/stable/reference/routines.fft.html#implementation-details)
convention on an $N_y \times N_x$ image, and the carrier on the bin
$(c_y, c_x)$, $\mathbf k_c = 2\pi\,(c_x / N_x,\ c_y / N_y)$ per pixel, the third
term's spectrum is that of $E_\mathrm{ref}^* E$ moved to $(c_y, c_x)$. The first
two sit about bin 0, the fourth about $-(c_y, c_x)$, which `rfft2` does not
store.

## The band and the field

The band is the open disk of radius $R$ bins about the carrier, moved to
frequency 0 and scaled
({src}`contrast.cpp L82-L103 <native/cpu/contrast.cpp#L82-L103>`,
{src}`L190-L191 <native/cpu/contrast.cpp#L190-L191>`;
the limit {src}`kernels/contrast.py L90 <PhaseUtils/kernels/contrast.py#L90>`):

$$
D(u, v) = s\,\tilde I(c_y + u,\ c_x + v)\quad\text{if } u^2 + v^2 < \lceil R^2 \rceil,
\qquad 0 \text{ otherwise},\qquad
s = \frac{M_y M_x}{N_y N_x},
$$

where $(u, v)$ runs over the signed frequencies of the $M_y \times M_x$ output
grid ({src}`frequency <native/cpu/contrast.cpp#L34-L38>`, numpy's `fftfreq`
times $M$). The field is its inverse DFT, whose $1/(M_y M_x)$ the scale $s$
undoes:

$$
f(j_y, j_x) = \frac{1}{N_y N_x}\sum_{u^2+v^2<\lceil R^2\rceil}
\tilde I(c_y + u, c_x + v)\,e^{2\pi i (u j_y / M_y + v j_x / M_x)} .
$$

- {func}`~PhaseUtils.contrast.im_osc_fast`: $M = N$, so $f(\mathbf j)$ is
  $E_\mathrm{ref}^*E$ at pixel $\mathbf j$, low-passed by the band. Default
  carrier $(N_y/4, N_x/4)$, $R = \min(N_y, N_x)/4$ (integer division;
  {src}`contrast.py L497-L500 <PhaseUtils/contrast.py#L497-L500>`).
- {func}`~PhaseUtils.contrast.im_osc_fast_t`: $M = N/2$
  ({src}`kernels/contrast.py L89 <PhaseUtils/kernels/contrast.py#L89>`), and
  $e^{2\pi i u j / (N/2)} = e^{2\pi i u (2 j) / N}$: $f(\mathbf j)$ is the same
  low-passed $E_\mathrm{ref}^*E$ at the even pixel $2\mathbf j$, at a quarter
  of the cost. Default carrier $(N_y/4, (N_x/2+1)/2)$, the centre of the
  `rfft2` half plane's quadrant, and $R = \min(N_y, N_x/2 + 1)/2$
  ({src}`contrast.py L510-L517 <PhaseUtils/contrast.py#L510-L517>`).

The field is exact where the spectrum of $E_\mathrm{ref}^*E$ lies inside the
band and the other terms outside it; the gallery's tilted, curved beam comes
back to $10^{-6}$ rad. For a 2D image the field is then rotated so that its
centre value $f(M_y/2, M_x/2)$ is real and $\ge 0$
({src}`kernels/contrast.py L379-L385 <PhaseUtils/kernels/contrast.py#L379-L385>`).

## The carrier offset

{func}`~PhaseUtils.contrast.carrier_offset` returns the centroid of $|D|$
about the carrier, in rad per unit of the pixel pitch $p$
({src}`contrast.cpp L113-L133 <native/cpu/contrast.cpp#L113-L133>`,
{src}`kernels/contrast.py L432-L450 <PhaseUtils/kernels/contrast.py#L432-L450>`):

$$
k_x = \frac{2\pi}{N_x p}\,\frac{\sum |D(u,v)|\,v}{\sum |D(u,v)|},\qquad
k_y = \frac{2\pi}{N_y p}\,\frac{\sum |D(u,v)|\,u}{\sum |D(u,v)|}.
$$

A probe $E = A\,e^{i\boldsymbol\kappa\cdot\mathbf r}$ whose $|\tilde A|$ is
symmetric about 0 and lies inside the band gives $\boldsymbol\kappa$, exactly.
What breaks the symmetry biases it: the tail of $|E|^2$ about bin 0 reaching
into the band, and a spectrum the band's edge clips on one side only. A vortex
has a $1/k^2$ tail, which the edge clips, so its centroid is pulled towards
the carrier: by 0.6 % in {doc}`/auto_examples/plot_live`.

Given an interferogram taken at rest, whose band is $D_0$, `carrier_offset`'s
`rest` returns instead the tilt from rest: the rigid shift
$\mathbf s = (s_u, s_v)$ of the band power $P = |D|^2$ from $P_0 = |D_0|^2$.
It is the maximum of their circular cross-correlation on the band's grid,

$$
C(\Delta u, \Delta v) = \sum_{u,v} P(u + \Delta u, v + \Delta v)\,P_0(u, v),
\qquad
s_v = \Delta v^\star + \frac{C_{-1} - C_{+1}}{2\,(C_{-1} - 2 C_0 + C_{+1})},
$$

where $\Delta v^\star$ is the integer lag of the largest $C$ and $C_{0,\pm1}$
are $C$ there and one bin either side along $v$; $s_u$ likewise along $u$.
Then $k_x = 2\pi s_v / (N_x p)$ and $k_y = 2\pi s_u / (N_y p)$, as for the
centroid. It is exact for a rigid translation of the spectrum,
$P(u, v) = P_0(u - s_u, v - s_v)$, by whole bins: $C$ is symmetric about
its peak and the parabola's vertex is the peak. Between bins the parabola
reads a Gaussian correlation $e^{-(n - s)^2/(2\sigma^2)}$ off by a fraction
of a bin that shrinks as $\sigma$ grows: 0.015 bin at a shift of 3.3 bins
for $\sigma = 1.8$ bins (the tests' beam). A part of $P$ that does not move, a static floor, adds
its own correlation, peaked at no shift: the rigid shift is insensitive to it
only as far as the floor is small against the disc.

## Contrast

The low-pass part $|E_\mathrm{ref}|^2 + |E|^2$ is the disk of radius
$\lfloor(\sqrt 2 - 1) R\rfloor$ bins about bin 0
({src}`contrast.py L504-L506 <PhaseUtils/contrast.py#L504-L506>`).
{func}`~PhaseUtils.contrast.contr_fast` divides
({src}`contrast.py L651 <PhaseUtils/contrast.py#L651>`):

$$
C = \frac{2|f|}{|E_\mathrm{ref}|^2 + |E|^2}
= \frac{2ab}{a^2 + b^2}
= \frac{I_\max - I_\min}{I_\max + I_\min},
\qquad a = |E_\mathrm{ref}|,\ b = |E|,
$$

since $I_{\max,\min} = (a \pm b)^2$: the fringes'
[visibility](https://en.wikipedia.org/wiki/Interferometric_visibility).
$a = 1$, $b = 1/2$ gives $0.8$.
