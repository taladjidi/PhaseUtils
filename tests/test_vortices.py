"""Tests of detect_vortices: closed-form fields, masks, batches, grids.

From NLSE 2c34fb64 tests/test_vortices.py (its grid passed as spacing and
origin) and from PhaseUtils' former vortex_detection tests (test_velocity.py).
"""

import numpy as np
import pytest

from PhaseUtils import vortices as vortices_module
from PhaseUtils.vortices import Vortices, detect_vortices

WIDTHS = (np.complex64, np.complex128)
# A beam of waist an eighth of the window, so that its edge is dark (e^-16),
# with four vortices well inside it, at (x, y) in waists, and their charges.
GRID = 256  # points per side
SPACING = 2e-6  # m per point, NLSE's delta_X
WAIST_IN_WINDOWS = 1 / 8
IMPRINTED = ((0.31, 0.22, 1), (-0.27, 0.35, -1), (0.12, -0.41, -1), (-0.38, -0.19, 1))
# Noise everywhere: past 2.6 waists it outshines the beam, whose box mean is
# there under 1e-6 of the plane's; the mask's floor, 0.1, is at 1.7 waists.
NOISE = 1e-3
# The mask box's half side, in cells.
BOX_CELLS = 3
# Windings in the noise without a mask: about a third of the 40 % of the
# plane the noise outshines, 1.4e4 on GRID^2; a tenth of it is plenty.
NOISE_WINDINGS = 1000
# A linear vortex off the grid, in cells from the centre, and how far from it
# the bilinear zero may be, in cells: round-off of corners of size one cell
# at each width (eps 1.2e-7 and 2.2e-16), with room.
OFF_GRID = (3.3, -2.6)
ROUND_OFF = {np.complex64: 1e-5, np.complex128: 1e-13}
# Unequal steps along x (columns) and y (rows), so a swap shows.
ANISOTROPIC = (0.5, 0.25)
LINEAR_GRID = 64
# A batch of two by two planes of noise, odd sides.
STACK = (2, 2, 37, 53)

# A phase-only plane: one vortex at a plaquette's centre, which its bilinear
# interpolant puts exactly there by symmetry; and a second one of the other
# sign, 6 pixels off, whose phase pulls each zero towards the other by
# DIPOLE_SHIFT at most: 4.25e-2 pixels measured on 2026-12-12.
VORTEX_GRID = 64  # pixels
VORTEX_POSITION = (20.5, 30.5)  # (x, y) pixels, centre of the plaquette (20, 30)
DIPOLE_PARTNER = (26.5, 30.5)  # (x, y) pixels of the opposite-sign vortex
DIPOLE_SHIFT = 5e-2  # pixels
SMOOTH_AMPLITUDE = 2.0  # rad, Gaussian bump of the vortex-free phase
SMOOTH_WAIST = 10.0  # pixels
SMOOTH_TILT = 0.3  # rad per pixel
BOX_HALF_SIDES = (1, 2, 3)  # pixels
# A small plane for the seams, (rows, columns): odd against even sides.
SEAM_PLANE = (8, 10)
# Plaquette centres of a linear vortex, (x, y) pixels: the first plaquette and
# the last one inside the plane.
FIRST_CENTRE = (0.5, 0.5)
LAST_CENTRE = (SEAM_PLANE[1] - 1.5, SEAM_PLANE[0] - 1.5)
# The centre of the last plaquette, whose corners wrap to the first row and
# column: the vortex sits in its far half.
WRAP_CENTRE = (SEAM_PLANE[1] - 0.5, SEAM_PLANE[0] - 0.5)
# Corners of a plaquette of a real field: no phase winds, so no zero is usable.
# Where its vortex goes: the plaquette's centre, in cells from its first corner.
CENTRE_CELLS = 0.5
REAL_CORNERS = [[1.0, 2.0, 3.0, 4.0]]  # arbitrary, all real


def centred_grid(points, spacing):
    """Return x and y of a square grid centred as NLSE's, and its origin."""
    origin = -points / 2 * spacing
    axis = origin + np.arange(points) * spacing
    xx, yy = np.meshgrid(axis, axis)
    return xx, yy, (origin, origin)


def imprinted_beam():
    """Return the beam with its four vortices and noise, the vortices, the origin."""
    xx, yy, origin = centred_grid(GRID, SPACING)
    waist = GRID * SPACING * WAIST_IN_WINDOWS
    field = np.exp(-(xx**2 + yy**2) / waist**2).astype(np.complex128)
    where = []
    for x0, y0, charge in IMPRINTED:
        z = (xx - x0 * waist) + 1j * charge * (yy - y0 * waist)
        field *= z / np.abs(z)
        where.append((x0 * waist, y0 * waist, charge))
    rng = np.random.default_rng(2)
    field += NOISE * (
        rng.standard_normal(xx.shape) + 1j * rng.standard_normal(xx.shape)
    )
    return field, np.array(where), origin


def noise(shape):
    """Return complex white noise."""
    rng = np.random.default_rng(3)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
        np.complex64
    )


def on_grid(field, smoothing, origin, **options):
    """Return detect_vortices on the SPACING grid."""
    return detect_vortices(
        field, smoothing, spacing=(SPACING, SPACING), origin=origin, **options
    )


@pytest.mark.parametrize("dtype", WIDTHS)
def test_imprinted_vortices_are_found_and_noise_is_masked(dtype):
    """The four vortices, each in its cell with its sign; none in the noise."""
    field, where, origin = imprinted_beam()
    smoothing = BOX_CELLS * SPACING
    got = on_grid(field.astype(dtype), smoothing, origin)
    assert isinstance(got, Vortices)
    assert len(got.charges) == len(where)
    for x0, y0, charge in where:
        near = np.flatnonzero(
            (np.abs(got.positions[:, 0] - x0) <= SPACING)
            & (np.abs(got.positions[:, 1] - y0) <= SPACING)
        )
        assert len(near) == 1
        assert got.charges[near[0]] == charge
    unmasked = on_grid(field.astype(dtype), smoothing, origin, floor=0)
    assert len(unmasked.charges) > NOISE_WINDINGS


@pytest.mark.parametrize("dtype", WIDTHS)
def test_a_linear_vortex_is_placed_to_round_off(dtype):
    """(x - x0) + i (y - y0) is bilinear: its zero is (x0, y0) itself, alone."""
    xx, yy, origin = centred_grid(LINEAR_GRID, SPACING)
    x0, y0 = OFF_GRID[0] * SPACING, OFF_GRID[1] * SPACING
    field = ((xx - x0) + 1j * (yy - y0)).astype(dtype)
    got = on_grid(field, SPACING, origin, floor=0)
    assert got.charges.tolist() == [1]
    np.testing.assert_allclose(
        got.positions[0], (x0, y0), rtol=0, atol=ROUND_OFF[dtype] * SPACING
    )


def test_unequal_steps_place_x_on_columns_and_y_on_rows():
    """With dx != dy, the zero of (x - x0) + i (y - y0) is still (x0, y0)."""
    dx, dy = ANISOTROPIC
    origin = (-LINEAR_GRID / 2 * dx, -LINEAR_GRID / 2 * dy)
    xx, yy = np.meshgrid(
        origin[0] + np.arange(LINEAR_GRID) * dx,
        origin[1] + np.arange(LINEAR_GRID) * dy,
    )
    x0, y0 = OFF_GRID[0] * dx, OFF_GRID[1] * dy
    got = detect_vortices(
        (xx - x0) + 1j * (yy - y0), dx, 0, spacing=ANISOTROPIC, origin=origin
    )
    assert got.charges.tolist() == [1]
    np.testing.assert_allclose(got.positions[0], (x0, y0), rtol=0, atol=1e-13)


def test_a_periodic_plane_keeps_the_seam_windings():
    """On a torus the charges sum to 0: the lone vortex's partners are on the seams."""
    xx, yy, origin = centred_grid(LINEAR_GRID, SPACING)
    field = (xx - OFF_GRID[0] * SPACING) + 1j * (yy - OFF_GRID[1] * SPACING)
    alone = on_grid(field, SPACING, origin, floor=0)
    torus = on_grid(field, SPACING, origin, floor=0, periodic=True)
    assert len(torus.charges) > len(alone.charges) == 1
    assert torus.charges.sum() == 0
    assert (torus.positions == alone.positions[0]).all(axis=1).sum() == 1


def test_a_batch_finds_what_each_plane_finds_alone():
    """Planes of a (2, 2) batch, plane by plane, the same."""
    stack = noise(STACK)
    got = detect_vortices(stack, 2.0)
    assert len(got.charges) > 0
    for p, plane in enumerate(stack.reshape(-1, *STACK[-2:])):
        alone = detect_vortices(plane, 2.0)
        mine = got.planes == p
        np.testing.assert_array_equal(got.positions[mine], alone.positions)
        np.testing.assert_array_equal(got.charges[mine], alone.charges)
    assert got.planes.max() < np.prod(STACK[:-2])


@pytest.mark.parametrize(
    ("field", "error", "match"),
    [
        (np.zeros(5, np.complex64), ValueError, "takes planes"),
        (np.zeros((1, 5), np.complex64), ValueError, "2 x 2 at least"),
        (np.zeros((4, 4)), TypeError, "complex64 or complex128"),
    ],
)
def test_a_field_the_kernel_cannot_take_raises(field, error, match):
    """A line, a row of points, a real plane."""
    with pytest.raises(error, match=match):
        detect_vortices(field)


def test_a_list_over_the_capacity_is_launched_again():
    """A capacity of one: the second launch brings back all of them."""
    field, _, origin = imprinted_beam()
    smoothing = BOX_CELLS * SPACING
    want = on_grid(field.astype(np.complex64), smoothing, origin, floor=0)
    got = on_grid(field.astype(np.complex64), smoothing, origin, floor=0, capacity=1)
    for mine, theirs in zip(got, want, strict=True):
        np.testing.assert_array_equal(mine, theirs)


def vortex_phase(position, charge):
    """Return the phase of (x - x0) + i charge (y - y0) on the pixels."""
    y, x = np.indices((VORTEX_GRID, VORTEX_GRID))
    return np.angle((x - position[0]) + 1j * charge * (y - position[1]))


@pytest.mark.parametrize("smoothing", BOX_HALF_SIDES)
@pytest.mark.parametrize("charge", [1, -1])
def test_a_phase_map_vortex_is_at_its_plaquette_s_centre(smoothing, charge):
    """No half-pixel offset: the vortex is where the phase winds about."""
    got = detect_vortices(np.exp(1j * vortex_phase(VORTEX_POSITION, charge)), smoothing)
    assert got.charges.tolist() == [charge]
    np.testing.assert_allclose(got.positions[0], VORTEX_POSITION, rtol=0, atol=1e-12)


@pytest.mark.parametrize("smoothing", BOX_HALF_SIDES)
def test_a_phase_map_dipole_is_found(smoothing):
    """Both vortices, each with its sign, within DIPOLE_SHIFT of where it was put."""
    phase = vortex_phase(VORTEX_POSITION, 1) + vortex_phase(DIPOLE_PARTNER, -1)
    got = detect_vortices(np.exp(1j * phase), smoothing)
    assert got.charges.tolist() == [1, -1]
    np.testing.assert_allclose(
        got.positions, [VORTEX_POSITION, DIPOLE_PARTNER], rtol=0, atol=DIPOLE_SHIFT
    )


@pytest.mark.parametrize("smoothing", BOX_HALF_SIDES)
def test_a_smooth_phase_has_no_vortex(smoothing):
    """A bump and a tilt below pi per pixel wind round no plaquette."""
    y, x = np.indices((VORTEX_GRID, VORTEX_GRID)) - VORTEX_GRID / 2
    phase = SMOOTH_AMPLITUDE * np.exp(-(x**2 + y**2) / SMOOTH_WAIST**2)
    phase += SMOOTH_TILT * x
    assert len(detect_vortices(np.exp(1j * phase), smoothing).charges) == 0


def linear_vortex(centre, charge, dtype=np.complex128, periodic=False):
    """Return (x - x0) + i q (y - y0) on SEAM_PLANE, nearest image if periodic."""
    rows, cols = SEAM_PLANE
    y, x = np.indices(SEAM_PLANE).astype(float)
    dx, dy = x - centre[0], y - centre[1]
    if periodic:
        dx, dy = (dx + cols / 2) % cols - cols / 2, (dy + rows / 2) % rows - rows / 2
    return (dx + 1j * charge * dy).astype(dtype)


@pytest.mark.parametrize("dtype", WIDTHS)
@pytest.mark.parametrize("charge", [1, -1])
@pytest.mark.parametrize("centre", [FIRST_CENTRE, LAST_CENTRE])
def test_a_vortex_in_the_first_or_last_plaquette_is_found_once(centre, charge, dtype):
    """The seam filter keeps the plaquettes up to the last one inside the plane."""
    got = detect_vortices(linear_vortex(centre, charge, dtype), floor=0)
    assert got.charges.tolist() == [charge]
    np.testing.assert_allclose(got.positions, [centre], rtol=0, atol=ROUND_OFF[dtype])


def vortex_at(found, position, charge):
    """Return which of the found vortices have this charge at this position."""
    near = np.abs(found.positions - position).max(axis=1) < ROUND_OFF[np.complex128]
    return near & (found.charges == charge)


@pytest.mark.parametrize("charge", [1, -1])
def test_a_vortex_across_the_seam_is_kept_only_when_periodic(charge):
    """Its plaquette's far half wraps: found at its place inside the plane."""
    A = linear_vortex(WRAP_CENTRE, charge, periodic=True)
    assert not vortex_at(detect_vortices(A, floor=0), WRAP_CENTRE, charge).any()
    got = detect_vortices(A, floor=0, periodic=True)
    assert vortex_at(got, WRAP_CENTRE, charge).sum() == 1
    assert (got.positions >= 0).all()
    assert (got.positions[:, 0] < SEAM_PLANE[1]).all()
    assert (got.positions[:, 1] < SEAM_PLANE[0]).all()


def test_a_zero_on_the_far_edge_of_the_last_plaquette_wraps_to_the_first(monkeypatch):
    """A zero at u = v = 1 of the last plaquette is at the origin's image."""
    rows, cols = SEAM_PLANE
    monkeypatch.setattr(
        vortices_module,
        "_bilinear_zeros",
        lambda corners: (np.ones(len(corners)), np.ones(len(corners))),
    )
    A = linear_vortex(WRAP_CENTRE, 1, periodic=True)
    got = detect_vortices(A, floor=0, periodic=True)
    assert (got.positions >= 0).all()
    assert (got.positions[:, 0] < cols).all()
    assert (got.positions[:, 1] < rows).all()
    assert [0.0, 0.0] in got.positions.tolist()


def test_a_plaquette_without_a_zero_is_put_at_its_centre():
    """A real field has no usable zero of its interpolant: the fallback."""
    u, v = vortices_module._bilinear_zeros(np.array(REAL_CORNERS))
    np.testing.assert_array_equal([u, v], [[CENTRE_CELLS], [CENTRE_CELLS]])
