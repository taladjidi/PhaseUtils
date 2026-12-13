# Vortex detection

{func}`~PhaseUtils.vortices.detect_vortices` finds a field's phase windings on
the plaquettes of its grid, keeps those where the field is bright, and places
each at the zero of the plaquette's bilinear interpolant. Gallery:
{doc}`/auto_examples/plot_single_vortex`,
{doc}`/auto_examples/plot_vortex_clusters`.

## Winding

The plaquette of point $(r, c)$ (row, column) is the closed path through its
four corners
({src}`vortices.cpp L132-L137 <native/cpu/vortices.cpp#L132-L137>`):

$$
z_0 = A_{r,c} \to z_1 = A_{r,c+1} \to z_2 = A_{r+1,c+1} \to z_3 = A_{r+1,c} \to z_0 .
$$

With $x$ along the columns and $y$ along the rows, this is counter-clockwise
in $(x, y)$; an image drawn with row 0 at the top shows it clockwise. Joining
the corners by straight segments in the complex plane, the charge is the
winding number of that polygon about 0. As long as no segment passes through
0, each turns by less than $\pi$, so this is the sum of the wrapped phase
steps,

$$
n = \frac{1}{2\pi}\sum_{k=0}^{3} \arg\frac{z_{k+1}}{z_k},
\qquad \arg \in (-\pi, \pi],\quad z_4 = z_0 ,
$$

and equally the signed count of the polygon's crossings of the positive real
axis, upwards $+1$, downwards $-1$
([winding number algorithm](https://en.wikipedia.org/wiki/Point_in_polygon#Winding_number_algorithm)).
The code counts the crossings, from two products compared and never
subtracted, so a winding is decided exactly in the field's float type
({src}`vortices.cpp L50-L61 <native/cpu/vortices.cpp#L50-L61>`): the edge
$a \to b$ adds

$$
\begin{cases}
+1 & \text{if } \operatorname{Im} a \le 0 < \operatorname{Im} b
\text{ and } \operatorname{Re} a \operatorname{Im} b > \operatorname{Im} a \operatorname{Re} b,\\
-1 & \text{if } \operatorname{Im} b \le 0 < \operatorname{Im} a
\text{ and } \operatorname{Re} a \operatorname{Im} b < \operatorname{Im} a \operatorname{Re} b,\\
0 & \text{otherwise.}
\end{cases}
$$

The edge meets the real axis at
$x^* = (\operatorname{Re} a \operatorname{Im} b - \operatorname{Im} a \operatorname{Re} b) /
(\operatorname{Im} b - \operatorname{Im} a)$; the product test is $x^* > 0$
with the sign of the denominator folded in. $e^{i\theta}$, $\theta$ the polar
angle about a point inside the plaquette, has $n = +1$. The field is cast to
complex64 first. On a plane that is not periodic the plaquettes of the last
row and column, whose corners would wrap, are skipped.

## The brightness mask

A winding is kept where the mean of $|A|^2$ over a box about the plaquette
reaches `floor` times the plane's mean
({src}`vortices.cpp L79-L103 <native/cpu/vortices.cpp#L79-L103>`):

$$
\frac{1}{|B|}\sum_{(i,j)\in B} |A_{i,j}|^2 \;\ge\; \text{floor}\times
\frac{1}{N_y N_x}\sum_{i,j} |A_{i,j}|^2 .
$$

The box $B$ spans rows $r + 1 - h_y$ to $r + h_y$ and columns
$c + 1 - h_x$ to $c + h_x$, wrapped on a periodic plane and clipped to it
otherwise ({src}`vortices.cpp L63-L77 <native/cpu/vortices.cpp#L63-L77>`),
with $h = \operatorname{round}(\text{smoothing} / \text{step})$ clipped to
$[1, N/2]$ along each axis
({src}`vortices.py L89-L92 <PhaseUtils/vortices.py#L89-L92>`). Outside a beam
the phase of the noise winds everywhere; these windings are not the beam's
vortices, and the mask drops them. `floor = 0` keeps every winding.

## Position: the bilinear zero

On the unit square $(u, v) \in [0, 1]^2$ of a plaquette, $u$ along the
columns and $v$ along the rows, the bilinear interpolant of the corners is
([bilinear interpolation on the unit square](https://en.wikipedia.org/wiki/Bilinear_interpolation#On_the_unit_square);
{src}`vortices.cpp L186-L190 <native/cpu/vortices.cpp#L186-L190>`)

$$
z(u, v) = z_0 + B u + C v + D u v,\qquad
B = z_1 - z_0,\quad C = z_3 - z_0,\quad D = z_2 - z_1 - z_3 + z_0 .
$$

Write $z = P(u) + v\,Q(u)$ with $P = z_0 + B u$ and $Q = C + D u$. For a real
$v$, $z = 0$ needs $P$ and $Q$ parallel,
$\operatorname{Im}(P^* Q) = P_r Q_i - P_i Q_r = 0$, a quadratic in $u$
({src}`vortices.cpp L204-L232 <native/cpu/vortices.cpp#L204-L232>`):

$$
a u^2 + b u + k = 0,\qquad
\begin{aligned}
a &= B_i D_r - B_r D_i,\\
b &= (z_{0i} D_r - z_{0r} D_i) + (B_i C_r - B_r C_i),\\
k &= z_{0i} C_r - z_{0r} C_i ,
\end{aligned}
$$

then $v = -P/Q = -\operatorname{Re}(P Q^*) / |Q|^2$. The roots are taken in the
form that does not cancel,
$q = -\tfrac12\left(b + \operatorname{sgn}(b)\sqrt{b^2 - 4ak}\right)$,
$u = q/a$ and $u = k/q$
([quadratic formula, numerical calculation](https://en.wikipedia.org/wiki/Quadratic_formula#Numerical_calculation)).
Of the two, the code keeps the one whose $(u, v)$ is nearest the unit square,
clipped to it ({src}`keep_root <native/cpu/vortices.cpp#L192-L202>`); with
neither finite ($b^2 < 4ak$, or $Q = 0$), the plaquette's centre
$(\tfrac12, \tfrac12)$. The corners are first divided by their largest
component, which leaves the zero unchanged and keeps $b^2$ and $ak$ in range.
The vortex is at
({src}`vortices.cpp L252-L257 <native/cpu/vortices.cpp#L252-L257>`)

$$
(x, y) = (x_0 + (c + u)\,\delta_x,\ \ y_0 + (r + v)\,\delta_y),
$$

$(x_0, y_0)$ = `origin` and $(\delta_x, \delta_y)$ = `spacing`, wrapped into the
plane if periodic. A field linear in $x$ and $y$ about its zero,
$(x - x_*) \pm i (y - y_*)$, is its own bilinear interpolant: the zero comes
back exactly, to the float32 rounding of the cast
({doc}`/auto_examples/plot_single_vortex`).
