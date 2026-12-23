"""Tests of detect_vortices: closed-form fields, masks, batches, grids.

From NLSE 2c34fb64 tests/test_vortices.py (its grid passed as spacing and
origin) and from PhaseUtils' former vortex_detection tests (test_velocity.py).
Each runs on every backend: a device computes in complex64 (MLX's positions in
float32), so its round-off is complex64's (MLX's, ROUND_OFF_MLX).
"""

import numpy as np
import pytest

from PhaseUtils.kernels import PACKAGES, kernels_of, vortices
from PhaseUtils.vortices import (
    Vortices,
    _box_half_widths,
    classify_vortices,
    detect_vortices,
)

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
# MLX's float32 positions round, besides, by half an epsilon of their size:
# relative to the largest, |x| + |y|, eps 1.2e-7, with room.
ROUND_OFF_MLX = 2.4e-7
# Unequal steps along x (columns) and y (rows), so a swap shows.
ANISOTROPIC = (0.5, 0.25)
LINEAR_GRID = 64
# Field scales for vortex placement: a plaquette's corners there (~1e-12 * 2e-6 and
# ~1e18 * 2e-6) make the quadratic's fourth-order products underflow or overflow
# float32 (Metal) without normalisation; double backends pass either way.
FIELD_SCALES = (1e-12, 1e18)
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
# Corners of (u - 1) + i (v - 1), z0 ... z3 at (u, v) = (0, 0), (1, 0), (1, 1),
# (0, 1): its zero is the plaquette's far corner, u = v = 1.
FAR_CORNER = [[-1 - 1j, -1j, 0, -1]]
# A plane dark but for its last columns, BRIGHT_COLUMNS of them, and a vortex
# by its first column, (x, y): a box about it reaches the bright columns only
# when it wraps.
EDGE_PLANE = (16, 16)
BRIGHT_COLUMNS = 4
DARK = 1e-3
EDGE_VORTEX = (0.5, 8.5)
# The box's mean of the bright columns, wrapped, is 2 x 2 x 1 / 16 of its 16
# points, half the plane's mean, 4 / 16: a floor of 0.5 is between it and the
# dark side's, 1e-6 x 4.
EDGE_FLOOR = 0.5
EDGE_SMOOTHING = 2
# A phase-only plane's box mean is its plane's, 1, wherever the box: clipped
# or not, a floor a hair under 1 keeps the vortex and a hair over masks it.
HAIR = 1e-3
# The speckle of the live frame, smaller (bench/detect_vortices.py): complex
# noise low-passed by exp(-(k SPECKLE_CELLS)^2), k in cycles per cell, seed 0.
SPECKLE_PLANE = (270, 480)
SPECKLE_CELLS = 6.0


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


def held(found, backend):
    """Return found's arrays on the host, after checking they are the backend's."""
    dev = kernels_of(PACKAGES[backend])
    kind = type(dev.from_host(np.zeros(1)))
    assert all(type(a) is kind for a in found)
    return Vortices(*(dev.to_host(a) for a in found))


def detect_on(backend, field, *args, **options):
    """Return detect_vortices of field on the backend, brought back to numpy."""
    dev = kernels_of(PACKAGES[backend])
    return held(detect_vortices(dev.from_host(field), *args, **options), backend)


def round_off(dtype, backend, extent=0.0):
    """Return how far a position of size extent may be from its closed form."""
    if backend == "numpy":
        return ROUND_OFF[dtype]
    elif backend == "cupy":
        return ROUND_OFF[np.complex64]
    else:
        return ROUND_OFF[np.complex64] + ROUND_OFF_MLX * extent


def on_grid(backend, field, smoothing, origin, **options):
    """Return detect_vortices on the SPACING grid."""
    return detect_on(
        backend, field, smoothing, spacing=(SPACING, SPACING), origin=origin, **options
    )


@pytest.mark.parametrize("dtype", WIDTHS)
def test_imprinted_vortices_are_found_and_noise_is_masked(dtype, backend):
    """The four vortices, each in its cell with its sign; none in the noise."""
    field, where, origin = imprinted_beam()
    smoothing = BOX_CELLS * SPACING
    got = on_grid(backend, field.astype(dtype), smoothing, origin)
    assert isinstance(got, Vortices)
    assert len(got.charges) == len(where)
    for x0, y0, charge in where:
        near = np.flatnonzero(
            (np.abs(got.positions[:, 0] - x0) <= SPACING)
            & (np.abs(got.positions[:, 1] - y0) <= SPACING)
        )
        assert len(near) == 1
        assert got.charges[near[0]] == charge
    unmasked = on_grid(backend, field.astype(dtype), smoothing, origin, floor=0)
    assert len(unmasked.charges) > NOISE_WINDINGS


@pytest.mark.parametrize("dtype", WIDTHS)
def test_a_linear_vortex_is_placed_to_round_off(dtype, backend):
    """(x - x0) + i (y - y0) is bilinear: its zero is (x0, y0) itself, alone."""
    xx, yy, origin = centred_grid(LINEAR_GRID, SPACING)
    x0, y0 = OFF_GRID[0] * SPACING, OFF_GRID[1] * SPACING
    field = ((xx - x0) + 1j * (yy - y0)).astype(dtype)
    got = on_grid(backend, field, SPACING, origin, floor=0)
    assert got.charges.tolist() == [1]
    extent = LINEAR_GRID / 2
    np.testing.assert_allclose(
        got.positions[0],
        (x0, y0),
        rtol=0,
        atol=round_off(dtype, backend, extent) * SPACING,
    )


@pytest.mark.parametrize("dtype", WIDTHS)
def test_vortex_placement_is_independent_of_the_field_scale(dtype, backend):
    """The linear vortex field times each FIELD_SCALES is placed as at scale 1."""
    xx, yy, origin = centred_grid(LINEAR_GRID, SPACING)
    x0, y0 = OFF_GRID[0] * SPACING, OFF_GRID[1] * SPACING
    base = (xx - x0) + 1j * (yy - y0)
    ref = on_grid(backend, base.astype(dtype), SPACING, origin, floor=0)
    atol = round_off(dtype, backend, LINEAR_GRID / 2) * SPACING
    for scale in FIELD_SCALES:
        got = on_grid(backend, (base * scale).astype(dtype), SPACING, origin, floor=0)
        assert got.charges.tolist() == [1]
        np.testing.assert_allclose(
            got.positions, ref.positions, rtol=0, atol=1e-4 * SPACING
        )
        np.testing.assert_allclose(got.positions[0], (x0, y0), rtol=0, atol=atol)


def test_unequal_steps_place_x_on_columns_and_y_on_rows(backend):
    """With dx != dy, the zero of (x - x0) + i (y - y0) is still (x0, y0)."""
    dx, dy = ANISOTROPIC
    origin = (-LINEAR_GRID / 2 * dx, -LINEAR_GRID / 2 * dy)
    xx, yy = np.meshgrid(
        origin[0] + np.arange(LINEAR_GRID) * dx,
        origin[1] + np.arange(LINEAR_GRID) * dy,
    )
    x0, y0 = OFF_GRID[0] * dx, OFF_GRID[1] * dy
    got = detect_on(
        backend, (xx - x0) + 1j * (yy - y0), dx, 0, spacing=ANISOTROPIC, origin=origin
    )
    assert got.charges.tolist() == [1]
    np.testing.assert_allclose(
        got.positions[0],
        (x0, y0),
        rtol=0,
        atol=round_off(np.complex128, backend, LINEAR_GRID / 2) * dx,
    )


@pytest.mark.parametrize("periodic", [True, 1])
def test_a_periodic_plane_keeps_the_seam_windings(periodic, backend):
    """On a torus the charges sum to 0: the lone vortex's partners are on the seams."""
    xx, yy, origin = centred_grid(LINEAR_GRID, SPACING)
    field = (xx - OFF_GRID[0] * SPACING) + 1j * (yy - OFF_GRID[1] * SPACING)
    alone = on_grid(backend, field, SPACING, origin, floor=0)
    torus = on_grid(backend, field, SPACING, origin, floor=0, periodic=periodic)
    assert len(torus.charges) > len(alone.charges) == 1
    assert torus.charges.sum() == 0
    assert (torus.positions == alone.positions[0]).all(axis=1).sum() == 1


def test_a_batch_finds_what_each_plane_finds_alone(backend):
    """Planes of a (2, 2) batch, plane by plane, the same."""
    stack = noise(STACK)
    got = detect_on(backend, stack, 2.0)
    assert len(got.charges) > 0
    for p, plane in enumerate(stack.reshape(-1, *STACK[-2:])):
        alone = detect_on(backend, plane, 2.0)
        mine = got.planes == p
        np.testing.assert_array_equal(got.positions[mine], alone.positions)
        np.testing.assert_array_equal(got.charges[mine], alone.charges)
    assert got.planes.max() < np.prod(STACK[:-2])


@pytest.mark.parametrize(
    ("field", "error", "match"),
    [
        (np.zeros(5, np.complex64), ValueError, "takes planes"),
        (np.zeros((1, 5), np.complex64), ValueError, "2 x 2 at least"),
        (np.zeros((4, 4), np.float32), TypeError, "complex64 or complex128"),
    ],
)
def test_a_field_the_kernel_cannot_take_raises(field, error, match, backend):
    """A line, a row of points, a real plane."""
    with pytest.raises(error, match=match):
        detect_vortices(kernels_of(PACKAGES[backend]).from_host(field))


@pytest.mark.parametrize(
    "spacing", [(1.0, -1.0), (0.0, 1.0), (np.nan, 1.0), (1.0, np.inf)]
)
def test_a_spacing_that_is_not_finite_and_positive_raises(spacing):
    with pytest.raises(ValueError, match="spacing"):
        detect_vortices(np.ones((4, 4), np.complex64), spacing=spacing)


@pytest.mark.parametrize(
    ("smoothing", "spacing", "half_widths"),
    [
        (4.0, (0.5, 2.0), (2, 8)),  # rows from dy, columns from dx
        (0.1, (1.0, 1.0), (1, 1)),  # at least 1 cell
        (1000.0, (1.0, 1.0), (32, 64)),  # at most half the plane's points
    ],
)
def test_the_mask_box_is_smoothing_in_cells(smoothing, spacing, half_widths):
    assert _box_half_widths((64, 128), smoothing, spacing) == half_widths


def test_a_list_over_the_capacity_is_launched_again(backend):
    """A capacity of one: the second launch brings back all of them."""
    field, _, origin = imprinted_beam()
    smoothing = BOX_CELLS * SPACING
    A = field.astype(np.complex64)
    want = on_grid(backend, A, smoothing, origin, floor=0)
    got = on_grid(backend, A, smoothing, origin, floor=0, capacity=1)
    for mine, theirs in zip(got, want, strict=True):
        np.testing.assert_array_equal(mine, theirs)


def vortex_phase(position, charge):
    """Return the phase of (x - x0) + i charge (y - y0) on the pixels."""
    y, x = np.indices((VORTEX_GRID, VORTEX_GRID))
    return np.angle((x - position[0]) + 1j * charge * (y - position[1]))


@pytest.mark.parametrize("smoothing", BOX_HALF_SIDES)
@pytest.mark.parametrize("charge", [1, -1])
def test_a_phase_map_vortex_is_at_its_plaquette_s_centre(smoothing, charge, backend):
    """No half-pixel offset: the vortex is where the phase winds about."""
    field = np.exp(1j * vortex_phase(VORTEX_POSITION, charge))
    got = detect_on(backend, field, smoothing)
    assert got.charges.tolist() == [charge]
    np.testing.assert_allclose(
        got.positions[0],
        VORTEX_POSITION,
        rtol=0,
        atol=round_off(np.complex128, backend, sum(VORTEX_POSITION)),
    )


@pytest.mark.parametrize("smoothing", BOX_HALF_SIDES)
def test_a_phase_map_dipole_is_found(smoothing, backend):
    """Both vortices, each with its sign, within DIPOLE_SHIFT of where it was put."""
    phase = vortex_phase(VORTEX_POSITION, 1) + vortex_phase(DIPOLE_PARTNER, -1)
    got = detect_on(backend, np.exp(1j * phase), smoothing)
    assert got.charges.tolist() == [1, -1]
    np.testing.assert_allclose(
        got.positions, [VORTEX_POSITION, DIPOLE_PARTNER], rtol=0, atol=DIPOLE_SHIFT
    )


@pytest.mark.parametrize("smoothing", BOX_HALF_SIDES)
def test_a_smooth_phase_has_no_vortex(smoothing, backend):
    """A bump and a tilt below pi per pixel wind round no plaquette."""
    y, x = np.indices((VORTEX_GRID, VORTEX_GRID)) - VORTEX_GRID / 2
    phase = SMOOTH_AMPLITUDE * np.exp(-(x**2 + y**2) / SMOOTH_WAIST**2)
    phase += SMOOTH_TILT * x
    assert len(detect_on(backend, np.exp(1j * phase), smoothing).charges) == 0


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
def test_a_vortex_in_the_first_or_last_plaquette_is_found_once(
    centre, charge, dtype, backend
):
    """The seam filter keeps the plaquettes up to the last one inside the plane."""
    got = detect_on(backend, linear_vortex(centre, charge, dtype), floor=0)
    assert got.charges.tolist() == [charge]
    np.testing.assert_allclose(
        got.positions, [centre], rtol=0, atol=round_off(dtype, backend, sum(centre))
    )


def vortex_at(found, position, charge, backend):
    """Return which of the found vortices have this charge at this position."""
    off = np.abs(found.positions - position).max(axis=1)
    near = off < round_off(np.complex128, backend, sum(SEAM_PLANE))
    return near & (found.charges == charge)


@pytest.mark.parametrize("charge", [1, -1])
def test_a_vortex_across_the_seam_is_kept_only_when_periodic(charge, backend):
    """Its plaquette's far half wraps: found at its place inside the plane."""
    A = linear_vortex(WRAP_CENTRE, charge, periodic=True)
    alone = detect_on(backend, A, floor=0)
    assert not vortex_at(alone, WRAP_CENTRE, charge, backend).any()
    got = detect_on(backend, A, floor=0, periodic=True)
    assert vortex_at(got, WRAP_CENTRE, charge, backend).sum() == 1
    assert (got.positions >= 0).all()
    assert (got.positions[:, 0] < SEAM_PLANE[1]).all()
    assert (got.positions[:, 1] < SEAM_PLANE[0]).all()


def place_rows(backend, found, corners, order):
    """Return host_place or device_place of the rows, on SEAM_PLANE's unit grid."""
    args = (order, *SEAM_PLANE, (1.0, 1.0), (0.0, 0.0))
    if backend == "numpy":
        return vortices.host_place(found, corners, *args)
    dev = kernels_of(PACKAGES[backend])
    pairs = dev.cast(corners, vortices.DEVICE_FIELD).view(dev.xp.float32)
    return vortices.device_place(dev, found, pairs, *args)


def place_one(backend, corners, plaquette):
    """Return the placement of one row of charge 1, plaquette's, on SEAM_PLANE's unit grid."""
    dev = kernels_of(PACKAGES[backend])
    found = dev.from_host(np.array([[0, plaquette, 1]], dtype=np.int32))
    order = dev.from_host(np.zeros(1, dtype=np.int32))
    width = np.complex128 if backend == "cupy" else np.complex64
    corners = dev.from_host(np.array(corners, dtype=width))
    return held(place_rows(backend, found, corners, order), backend)


def test_a_zero_on_the_far_edge_of_the_last_plaquette_wraps_to_the_first(backend):
    """A zero at u = v = 1 of the last plaquette is at the origin's image, (0, 0)."""
    rows, cols = SEAM_PLANE
    got = place_one(backend, FAR_CORNER, rows * cols - 1)
    assert got.positions.tolist() == [[0.0, 0.0]]
    assert got.charges.tolist() == [1] and got.planes.tolist() == [0]


def test_a_plaquette_without_a_zero_is_put_at_its_centre(backend):
    """A real field has no usable zero of its interpolant: the fallback."""
    got = place_one(backend, REAL_CORNERS, 0)
    assert got.positions.tolist() == [[CENTRE_CELLS, CENTRE_CELLS]]


def test_the_clipped_box_averages_the_plane_s_points(backend):
    """A phase-only plane's box mean is 1 by its edge: 1 - HAIR keeps, 1 + HAIR masks."""
    field = linear_vortex(FIRST_CENTRE, 1)
    field = field / np.abs(field)
    kept = detect_on(backend, field, EDGE_SMOOTHING, 1 - HAIR)
    assert kept.charges.tolist() == [1]
    assert len(detect_on(backend, field, EDGE_SMOOTHING, 1 + HAIR).charges) == 0


def test_the_box_wraps_only_on_a_periodic_plane(backend):
    """A vortex by the dark first column: masked, but for the box's wrap to the bright last."""
    cols = EDGE_PLANE[1]
    y, x = np.indices(EDGE_PLANE).astype(float)
    z = (x - EDGE_VORTEX[0]) + 1j * (y - EDGE_VORTEX[1])
    amplitude = np.where(x >= cols - BRIGHT_COLUMNS, 1.0, DARK)
    field = amplitude * z / np.abs(z)
    clipped = detect_on(backend, field, EDGE_SMOOTHING, EDGE_FLOOR)
    assert len(clipped.charges) == 0
    wrapped = detect_on(backend, field, EDGE_SMOOTHING, EDGE_FLOOR, periodic=True)
    assert vortex_at(wrapped, EDGE_VORTEX, 1, backend).sum() == 1


def speckle():
    """Return the live frame's speckle, SPECKLE_PLANE, complex64."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(SPECKLE_PLANE) + 1j * rng.standard_normal(SPECKLE_PLANE)
    ky = np.fft.fftfreq(SPECKLE_PLANE[0])[:, None]
    kx = np.fft.fftfreq(SPECKLE_PLANE[1])[None, :]
    k2 = kx**2 + ky**2
    field = np.fft.ifft2(np.fft.fft2(noise) * np.exp(-k2 * SPECKLE_CELLS**2))
    return field.astype(np.complex64)


@pytest.mark.parametrize("floor", [0.0, 0.5])
def test_a_speckle_is_numpy_s_on_every_backend(floor, backend):
    """The same vortices as numpy's, charges exactly, positions to round-off."""
    field = speckle()
    want = detect_vortices(field, 2.0, floor)
    got = detect_on(backend, field, 2.0, floor)
    assert len(want.charges) > NOISE_WINDINGS
    np.testing.assert_array_equal(got.charges, want.charges)
    np.testing.assert_array_equal(got.planes, want.planes)
    np.testing.assert_allclose(
        got.positions,
        want.positions,
        rtol=0,
        atol=round_off(np.complex64, backend, sum(SPECKLE_PLANE)),
    )


def test_detect_then_classify_stays_on_the_backend(backend):
    """The speckle's vortices go to classify_vortices as they come, numpy's classes."""
    dev = kernels_of(PACKAGES[backend])
    found = detect_vortices(dev.from_host(speckle()), 2.0, 0.1)
    got = held(classify_vortices(found.positions, found.charges), backend)
    host = held(found, backend)
    want = classify_vortices(host.positions.astype(np.float64), host.charges)
    for mine, theirs in zip(got, want, strict=True):
        np.testing.assert_array_equal(mine, theirs)
