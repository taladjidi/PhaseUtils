"""Tests that libphaseutils_cpu's plaquette windings are numpy's, bit for bit.

From NLSE 2c34fb64 tests/backends/test_plaquette_vortices.py, CPU only.
"""

import numpy as np
import pytest

from PhaseUtils.kernels import cpu, vortices

# A batch of two, two components: odd rows and columns, so no plane is a
# power of two, and the periodic seams are crossed.
STACK = (2, 2, 37, 53)
# The mask box's half-widths in rows and columns.
HALF_ROWS, HALF_COLS = 2, 3
WIDTHS = (np.complex64, np.complex128)
# The least relative gap between two box sums a threshold is put between: the
# kernel sums 2 HALF_ROWS x 2 HALF_COLS = 24 float32 terms (relative error
# under 24 x 6e-8 = 1.4e-6), numpy in float64.
GAP = 1e-4


def noise(shape, dtype=np.complex64):
    """Return complex white noise, both quadratures standard normal."""
    rng = np.random.default_rng(1)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def crossing(a, b):
    """Return the link's crossings of the positive real axis, the kernel's rule."""
    up = (a.imag <= 0) & (b.imag > 0) & (a.real * b.imag > a.imag * b.real)
    down = (b.imag <= 0) & (a.imag > 0) & (a.real * b.imag < a.imag * b.real)
    return up.astype(np.int32) - down.astype(np.int32)


def corners_and_boxes(A, half_rows=HALF_ROWS, half_cols=HALF_COLS):
    """Return each plaquette's winding, corners and float64 box sum of |A|^2."""
    planes = A.reshape(-1, *A.shape[-2:])
    z0 = planes
    z1 = np.roll(z0, -1, axis=-1)
    z2 = np.roll(z1, -1, axis=-2)
    z3 = np.roll(z0, -1, axis=-2)
    winding = crossing(z0, z1) + crossing(z1, z2) + crossing(z2, z3) + crossing(z3, z0)
    intensity = np.abs(planes.astype(np.complex128)) ** 2
    box = sum(
        np.roll(intensity, (-dr, -dc), axis=(-2, -1))
        for dr in range(1 - half_rows, half_rows + 1)
        for dc in range(1 - half_cols, half_cols + 1)
    )
    return winding, np.stack((z0, z1, z2, z3), axis=-1), box


def reference(A, threshold):
    """Return numpy's rows and corners, sorted by plane, then plaquette."""
    winding, corners, box = corners_and_boxes(A)
    least = np.asarray(threshold, dtype=np.float64)[:, None, None]
    keep = (winding != 0) & ((least <= 0) | (box >= least))
    plane, r, c = np.nonzero(keep)
    rows = np.stack((plane, r * A.shape[-1] + c, winding[keep]), axis=1)
    return rows.astype(np.int32), corners[keep]


def launch(A, threshold, capacity=vortices.CAPACITY, half=(HALF_ROWS, HALF_COLS)):
    """Return the kernel's count, and its rows and corners in numpy's order."""
    count, found, corners = vortices.plaquette_vortices(
        A, np.asarray(threshold), *half, capacity
    )
    order = np.lexsort((found[:, vortices.PLAQUETTE], found[:, vortices.PLANE]))
    return count, found[order], corners[order]


def planes_of(A):
    """Return the number of planes of a stack."""
    return int(np.prod(A.shape[:-2]))


@pytest.mark.parametrize("dtype", WIDTHS)
def test_every_winding_is_numpy_s(dtype):
    """Without a mask, the list and its corners are numpy's crossing rule's, exactly."""
    A = noise(STACK, dtype)
    threshold = np.zeros(planes_of(A))
    rows, corners = reference(A, threshold)
    count, found, got = launch(A, threshold)
    assert count == len(rows)
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)
    assert got.dtype == dtype


def wrapped_phase_windings(A):
    """Return each plaquette's winding as the wrapped phase steps' sum over 2 pi."""
    z0 = A.reshape(-1, *A.shape[-2:]).astype(np.complex128)
    z1 = np.roll(z0, -1, axis=-1)
    z2 = np.roll(z1, -1, axis=-2)
    z3 = np.roll(z0, -1, axis=-2)
    steps = sum(
        np.angle(zb * np.conj(za))
        for za, zb in ((z0, z1), (z1, z2), (z2, z3), (z3, z0))
    )
    return np.rint(steps / (2 * np.pi)).astype(np.int32)


@pytest.mark.parametrize("dtype", WIDTHS)
def test_every_winding_is_the_wrapped_phase_s(dtype):
    """Without a mask, the rows are where the wrapped phase steps sum to 2 pi n."""
    A = noise(STACK, dtype)
    plane, r, c = np.nonzero(wrapped_phase_windings(A))
    want = np.stack(
        (plane, r * A.shape[-1] + c, wrapped_phase_windings(A)[plane, r, c]), 1
    )
    count, found, _ = launch(A, np.zeros(planes_of(A)))
    assert count == len(want)
    np.testing.assert_array_equal(found, want.astype(np.int32))


def lattice_plane():
    """Return a 4 x 4 plane of x + iy on integers, with 0 + 0j at (2, 2)."""
    y, x = np.mgrid[-2:2, -2:2]
    return (x + 1j * y).astype(np.complex64)


def signed_zero_planes():
    """Return the lattice, with its 0 as -0 - 0j, and with its +x axis point's imag -0."""
    plain = lattice_plane()
    negative = plain.copy()
    negative[2, 2] = complex(-0.0, -0.0)
    axis = plain.copy()
    axis[2, 3] = complex(1.0, -0.0)
    return plain, negative, axis


@pytest.mark.parametrize("which", range(3))
def test_zero_and_signed_zero_corners(which):
    """A corner of 0, -0 or on the real axis: numpy's rows, and a total winding of 0."""
    A = signed_zero_planes()[which][None]
    threshold = np.zeros(1)
    rows, corners = reference(A, threshold)
    count, found, got = launch(A, threshold, half=(2, 2))
    assert count == len(rows)
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)
    assert found[:, vortices.CHARGE].sum() == 0


def test_a_nan_plane_is_masked():
    """A NaN in a plane makes its threshold NaN: none of its windings comes back."""
    A = noise((2, 37, 53))
    A[1, 5, 7] = np.nan
    points = 4 * HALF_ROWS * HALF_COLS
    with np.errstate(invalid="ignore"):
        threshold = np.mean(np.abs(A) ** 2, axis=(-2, -1)) * points
    assert np.isnan(threshold[1]) and threshold[0] > 0
    _, found, _ = launch(A, threshold)
    assert not (found[:, vortices.PLANE] == 1).any()
    alone = launch(A[:1], threshold[:1])[1]
    assert len(alone) > 0
    np.testing.assert_array_equal(found, alone)


def mid_gap(sums):
    """Return a threshold between two box sums, far from both, near their median."""
    s = np.sort(sums)
    middle = slice(len(s) // 4, 3 * len(s) // 4)
    gaps = np.diff(s)[middle] / s[1:][middle]
    k = middle.start + int(np.argmax(gaps))
    assert gaps.max() > GAP, "no clear gap: pick another seed"
    return (s[k] + s[k + 1]) / 2


@pytest.mark.parametrize("dtype", WIDTHS)
def test_the_mask_is_numpy_s_plane_by_plane(dtype):
    """Thresholds of 0, between two box sums, and inf keep numpy's windings."""
    A = noise(STACK, dtype)
    winding, _, box = corners_and_boxes(A)
    between = [mid_gap(box[p][winding[p] != 0]) for p in range(planes_of(A))]
    threshold = np.array([0.0, between[1], np.inf, between[3]])
    rows, corners = reference(A, threshold)
    count, found, got = launch(A, threshold)
    assert 0 < count < (winding != 0).sum()
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)


def test_a_count_over_the_capacity_is_the_true_count():
    """A list of one row: the count is all of them, the row one of numpy's."""
    A = noise(STACK)
    threshold = np.zeros(planes_of(A))
    rows, corners = reference(A, threshold)
    count, found, got = launch(A, threshold, capacity=1)
    assert count == len(rows)
    assert found.shape == (1, vortices.COLUMNS)
    match = np.flatnonzero((rows == found[0]).all(axis=1))
    assert len(match) == 1
    np.testing.assert_array_equal(got[0], corners[match[0]])


def test_a_batch_is_its_planes_alone():
    """Each plane of a stack finds what it finds alone, with its index."""
    A = noise(STACK)
    # Near the box sums of white noise, 24 x 2 = 48: each plane masks its own share.
    threshold = 40.0 + 4.0 * np.arange(planes_of(A))
    _, found, got = launch(A, threshold)
    for p, plane in enumerate(A.reshape(-1, *STACK[-2:])):
        _, alone, alone_corners = launch(plane, threshold[p : p + 1])
        mine = found[:, vortices.PLANE] == p
        assert (alone[:, vortices.PLANE] == 0).all()
        np.testing.assert_array_equal(found[mine][:, 1:], alone[:, 1:])
        np.testing.assert_array_equal(got[mine], alone_corners)


# Views of a plane with the same values: the kernel reads them as C-contiguous.
LAYOUTS = {
    "fortran": np.asfortranarray,
    "sliced": lambda A: np.pad(A, ((0, 0),) * (A.ndim - 1) + ((3, 3),))[..., ::1, 3:-3],
    "transposed": lambda A: np.swapaxes(
        np.ascontiguousarray(np.swapaxes(A, -1, -2)), -1, -2
    ),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_non_contiguous_field_is_read_as_its_values(layout):
    """Fortran order, a slice and a transposed view find what a C copy finds."""
    A = noise(STACK)
    view = LAYOUTS[layout](A)
    assert not view.flags.c_contiguous
    np.testing.assert_array_equal(view, A)
    threshold = np.full(planes_of(A), 44.0)
    _, found, got = launch(np.ascontiguousarray(A), threshold)
    _, found_view, got_view = launch(view, threshold)
    assert len(found) > 0
    np.testing.assert_array_equal(found_view, found)
    np.testing.assert_array_equal(got_view, got)


@pytest.mark.parametrize(
    ("shape", "threshold", "half", "capacity"),
    [
        ((5,), [0.0], 1, 1),  # not a plane
        ((1, 5), [0.0], 1, 1),  # a row of plaquettes
        ((0, 4, 4), [], 1, 1),  # no plane
        ((4, 4), [0.0], 3, 1),  # a box wider than the plane
        ((4, 4), [0.0], 0, 1),  # no box
        ((2, 4, 4), [0.0], 1, 1),  # a threshold short
        ((4, 4), [0.0], 1, 0),  # no room
    ],
)
def test_arguments_out_of_range_raise(shape, threshold, half, capacity):
    """stack_shape refuses what no kernel can take, before any launch."""
    with pytest.raises(ValueError):
        vortices.stack_shape(np.zeros(shape), threshold, half, half, capacity)


def test_a_real_field_is_refused():
    """The kernel takes complex64 or complex128 only."""
    with pytest.raises(TypeError, match="complex64 or complex128"):
        vortices.plaquette_vortices(np.zeros((4, 4)), np.zeros(1), 1, 1, 1)


def test_the_thread_count_is_settable_and_bounded():
    """set_threads(1) runs serially; 0 threads is refused."""
    before = cpu.threads()
    try:
        cpu.set_threads(1)
        assert cpu.threads() == 1
        with pytest.raises(ValueError, match="1 thread at least"):
            cpu.set_threads(0)
    finally:
        cpu.set_threads(before)
