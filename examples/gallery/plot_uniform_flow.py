"""
The velocity of a uniform flow
==============================

:func:`PhaseUtils.velocity.velocity` returns the phase gradient of a field, in
rad per unit of the spacing ``dx``. For a plane wave
``exp(i (kx x + ky y))`` it is ``(kx, ky)`` at every point, as long as the
phase steps less than pi between neighbours: the velocity of a fluid of light
is then ``c / k0`` times it, that of a matter wave ``hbar / m`` times it.
See :doc:`/math/velocity`.
"""

import matplotlib.pyplot as plt
import numpy as np

from PhaseUtils.velocity import velocity

# Grid points (rows, columns) and their spacing, um.
SHAPE = (64, 96)
DX = 2.0
# The flow's wavevector (kx, ky), rad/um: under pi / DX on each axis.
K = (0.9, -0.4)
# Tolerance on the velocity, rad/um: the steps are float32, and the CPU backend
# measured 3.6e-7.
TOLERANCE = 4e-6
# A flow past the Nyquist wavevector pi / DX, rad/um: it aliases.
ALIASED = 2.0


def grid(shape: tuple[int, int], dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the coordinates (x, y) in um, x along the columns."""
    y, x = np.indices(shape, dtype=np.float64)
    return x * dx, y * dx


def plane_wave(k: tuple[float, float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return exp(i (kx x + ky y)), complex64."""
    return np.exp(1j * (k[0] * x + k[1] * y)).astype(np.complex64)


# %%
# A field, or its phase
# ---------------------
# The field and its phase give the same velocity: the phase's steps are
# wrapped into [-pi, pi] before they are differenced.
x, y = grid(SHAPE, DX)
field = plane_wave(K, x, y)
for name, data in (("field", field), ("phase", np.angle(field))):
    v = velocity(data, dx=DX)
    error = max(np.abs(v[0] - K[0]).max(), np.abs(v[1] - K[1]).max())
    print(
        f"from the {name}: vx = {v[0].mean():.6f}, vy = {v[1].mean():.6f}, "
        f"largest error {error:.1e} rad/um"
    )
    assert error < TOLERANCE

# %%
# Aliasing
# --------
# Past pi / DX the phase steps more than pi between neighbours, and the
# velocity is the alias ``kx - 2 pi / DX``.
v = velocity(plane_wave((ALIASED, 0.0), x, y), dx=DX)
alias = ALIASED - 2 * np.pi / DX
print(f"kx = {ALIASED} rad/um gives vx = {v[0].mean():.6f}, alias {alias:.6f}")
assert np.abs(v[0] - alias).max() < TOLERANCE

# %%
# The figure: the phase and the velocity field.
fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
extent = (x.min(), x.max(), y.max(), y.min())
shown = ax.imshow(np.angle(field), cmap="twilight", extent=extent)
step = 8
v = velocity(field, dx=DX)
ax.quiver(
    x[::step, ::step],
    y[::step, ::step],
    v[0, ::step, ::step],
    v[1, ::step, ::step],
    color="w",
    angles="xy",
)
ax.set_xlabel("x (um)")
ax.set_ylabel("y (um)")
fig.colorbar(shown, ax=ax, label="phase (rad)")
plt.show()
