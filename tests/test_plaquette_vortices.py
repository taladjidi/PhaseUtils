"""Tests that the plaquette windings are numpy's, bit for bit, on every backend.

From NLSE 2c34fb64 tests/backends/test_plaquette_vortices.py. A device
computes a complex128 field as complex64: its reference is the complex64
field's.
"""

import numpy as np
import pytest

from PhaseUtils.kernels import PACKAGES, cpu, kernels_of, vortices

# A batch of two, two components: odd rows and columns, so no plane is a
# power of two, and the periodic seams are crossed.
STACK = (2, 2, 37, 53)
# The mask box's half-widths in rows and columns.
HALF_ROWS, HALF_COLS = 2, 3
WIDTHS = (np.complex64, np.complex128)
# The least relative gap between two box means a threshold is put between: the
# kernel sums 2 HALF_ROWS x 2 HALF_COLS = 24 float32 terms (relative error
# under 24 x 6e-8 = 1.4e-6), numpy in float64.
GAP = 1e-4
PERIODIC = (False, True)


def noise(shape, dtype=np.complex64):
    """Return complex white noise, both quadratures standard normal."""
    rng = np.random.default_rng(1)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def crossing(a, b):
    """Return the link's crossings of the positive real axis, the kernel's rule."""
    up = (a.imag <= 0) & (b.imag > 0) & (a.real * b.imag > a.imag * b.real)
    down = (b.imag <= 0) & (a.imag > 0) & (a.real * b.imag < a.imag * b.real)
    return up.astype(np.int32) - down.astype(np.int32)


def shifted(x, dr, dc, periodic):
    """Return x[..., r + dr, c + dc]: wrapped if periodic, else 0 off the plane."""
    if periodic:
        return np.roll(x, (-dr, -dc), axis=(-2, -1))
    rows, cols = x.shape[-2:]
    padded = np.pad(x, ((0, 0), (rows, rows), (cols, cols)))
    return padded[:, rows + dr : 2 * rows + dr, cols + dc : 2 * cols + dc]


def corners_and_means(A, periodic, half_rows=HALF_ROWS, half_cols=HALF_COLS):
    """Return each plaquette's winding, corners, float64 box mean of |A|^2, and kept.

    The box, rows r + 1 - half_rows to r + half_rows and its columns likewise,
    wraps on a periodic plane; on any other it is clipped to the plane, the
    last row and column of plaquettes not kept.
    """
    planes = A.reshape(-1, *A.shape[-2:])
    z0 = planes
    z1 = np.roll(z0, -1, axis=-1)
    z2 = np.roll(z1, -1, axis=-2)
    z3 = np.roll(z0, -1, axis=-2)
    winding = crossing(z0, z1) + crossing(z1, z2) + crossing(z2, z3) + crossing(z3, z0)
    intensity = np.abs(planes.astype(np.complex128)) ** 2
    offsets = [
        (dr, dc)
        for dr in range(1 - half_rows, half_rows + 1)
        for dc in range(1 - half_cols, half_cols + 1)
    ]
    box = sum(shifted(intensity, dr, dc, periodic) for dr, dc in offsets)
    ones = np.ones_like(intensity)
    points = sum(shifted(ones, dr, dc, periodic) for dr, dc in offsets)
    inside = np.ones(winding.shape, dtype=bool)
    if not periodic:
        inside[:, -1, :] = inside[:, :, -1] = False
    return winding, np.stack((z0, z1, z2, z3), axis=-1), box / points, inside


def reference(A, least, periodic):
    """Return numpy's rows and corners, sorted by plane, then plaquette."""
    winding, corners, mean, inside = corners_and_means(A, periodic)
    least = np.asarray(least, dtype=np.float64)[:, None, None]
    keep = inside & (winding != 0) & ((least <= 0) | (mean >= least))
    plane, r, c = np.nonzero(keep)
    rows = np.stack((plane, r * A.shape[-1] + c, winding[keep]), axis=1)
    return rows.astype(np.int32), corners[keep]


def computed(A, backend):
    """Return the field as the backend computes it: complex64 on a device."""
    return A if backend == "numpy" else A.astype(np.complex64)


def launch(
    A,
    least,
    backend="numpy",
    periodic=True,
    capacity=vortices.CAPACITY,
    half=(HALF_ROWS, HALF_COLS),
):
    """Return the kernel's count, and its rows and corners in numpy's order."""
    dev = kernels_of(PACKAGES[backend])
    count, found, corners = windings(
        dev,
        dev.from_host(A),
        dev.from_host(np.asarray(least, dtype=np.float64)),
        *half,
        capacity,
        periodic,
    )
    kind = type(dev.from_host(np.zeros(1)))
    assert type(found) is kind and type(corners) is kind
    found, corners = dev.to_host(found), dev.to_host(corners)
    order = np.lexsort((found[:, vortices.PLAQUETTE], found[:, vortices.PLANE]))
    return count, found[order], corners[order]


def windings(dev, A, *args):
    """Return host_list's or device_list's result, the corners complex."""
    if dev is kernels_of(PACKAGES["numpy"]):
        return vortices.host_list(A, *args)
    count, found, pairs = vortices.device_list(dev, A, *args)
    return count, found, pairs.view(dev.xp.complex64)


def planes_of(A):
    """Return the number of planes of a stack."""
    return int(np.prod(A.shape[:-2]))


@pytest.mark.parametrize("periodic", PERIODIC)
@pytest.mark.parametrize("dtype", WIDTHS)
def test_every_winding_is_numpy_s(dtype, periodic, backend):
    """Without a mask, the list and its corners are numpy's crossing rule's, exactly."""
    A = noise(STACK, dtype)
    least = np.zeros(planes_of(A))
    rows, corners = reference(computed(A, backend), least, periodic)
    count, found, got = launch(A, least, backend, periodic)
    assert count == len(rows)
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)
    assert got.dtype == computed(A, backend).dtype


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
def test_every_winding_is_the_wrapped_phase_s(dtype, backend):
    """Without a mask, the rows are where the wrapped phase steps sum to 2 pi n."""
    A = noise(STACK, dtype)
    windings = wrapped_phase_windings(computed(A, backend))
    plane, r, c = np.nonzero(windings)
    want = np.stack((plane, r * A.shape[-1] + c, windings[plane, r, c]), 1)
    count, found, _ = launch(A, np.zeros(planes_of(A)), backend)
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
def test_zero_and_signed_zero_corners(which, backend):
    """A corner of 0, -0 or on the real axis: numpy's rows, and a total winding of 0."""
    A = signed_zero_planes()[which][None]
    least = np.zeros(1)
    rows, corners = reference(A, least, periodic=True)
    count, found, got = launch(A, least, backend, half=(2, 2))
    assert count == len(rows)
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)
    assert found[:, vortices.CHARGE].sum() == 0


def test_a_nan_plane_is_masked(backend):
    """A NaN in a plane makes its least NaN: none of its windings comes back."""
    A = noise((2, 37, 53))
    A[1, 5, 7] = np.nan
    with np.errstate(invalid="ignore"):
        least = np.mean(np.abs(A) ** 2, axis=(-2, -1))
    assert np.isnan(least[1]) and least[0] > 0
    _, found, _ = launch(A, least, backend)
    assert not (found[:, vortices.PLANE] == 1).any()
    alone = launch(A[:1], least[:1], backend)[1]
    assert len(alone) > 0
    np.testing.assert_array_equal(found, alone)


# Planes for host_least, |A| uniform in [0, scale]: at 1e18 its squares reach
# 1e36 and its 4096 sum (1.4e39) passes float32's 3.4e38, a 64-point row's
# (6.4e37 at most) not; at 1e20 its squares pass it; at 255 over 1080 x 1920 a
# float32 sum drifts by 3e-4 (Apple M3 Max, numpy 2.2.6); at 1e-25 the float32
# squares underflow to 0.
PLANES = {
    "sum": ((64, 64), 1e18),
    "square": ((64, 64), 1e20),
    "camera": ((1080, 1920), 255.0),
    "underflow": ((64, 64), 1e-25),
    # Its float32 total (~3e-38, uniform |A|) passes tiny while its cells underflow: 1.9% off
    # float64 before the per-cell threshold.
    "camera_underflow": ((1080, 1920), 2e-22),
}
# host_least's relative error against float64: float32 row dots summed in
# float64, 1.2e-9 measured for "camera".
LEAST_RTOL = 1e-6
# The floor host_least scales the mean intensity by.
LEAST_FLOOR = 0.5


@pytest.mark.parametrize("which", PLANES)
def test_the_least_intensity_matches_float64(which):
    """host_least of a complex64 plane whose float32 sum overflows or drifts is float64's."""
    shape, scale = PLANES[which]
    rng = np.random.default_rng(2)
    phase = np.exp(2j * np.pi * rng.random(shape))
    A = (scale * rng.random(shape) * phase).astype(np.complex64)[None]
    expected = LEAST_FLOOR * np.mean(
        np.abs(A.astype(np.complex128)) ** 2, axis=(-2, -1)
    )
    got = vortices.host_least(A, LEAST_FLOOR)
    np.testing.assert_allclose(got, expected, rtol=LEAST_RTOL, atol=0)


class CountingPlanePower:
    """plane_power, counting its calls."""

    def __init__(self):
        self.calls = 0
        self.real = vortices.plane_power

    def __call__(self, stack):
        self.calls += 1
        return self.real(stack)


def test_a_nan_plane_is_not_summed_again(monkeypatch):
    """host_least leaves a NaN plane's NaN alone: plane_power runs once."""
    counting = CountingPlanePower()
    monkeypatch.setattr(vortices, "plane_power", counting)
    A = np.ones((1, 8, 8), np.complex64)
    A[0, 3, 3] = np.nan
    assert np.isnan(vortices.host_least(A, LEAST_FLOOR)).all()
    assert counting.calls == 1


def mid_gap(sums):
    """Return a least between two box means, far from both, near their median."""
    s = np.sort(sums)
    middle = slice(len(s) // 4, 3 * len(s) // 4)
    gaps = np.diff(s)[middle] / s[1:][middle]
    k = middle.start + int(np.argmax(gaps))
    assert gaps.max() > GAP, "no clear gap: pick another seed"
    return (s[k] + s[k + 1]) / 2


@pytest.mark.parametrize("periodic", PERIODIC)
@pytest.mark.parametrize("dtype", WIDTHS)
def test_the_mask_is_numpy_s_plane_by_plane(dtype, periodic, backend):
    """Leasts of 0, between two box means, and inf keep numpy's windings."""
    A = computed(noise(STACK, dtype), backend)
    winding, _, mean, inside = corners_and_means(A, periodic)
    kept = inside & (winding != 0)
    between = [mid_gap(mean[p][kept[p]]) for p in range(planes_of(A))]
    least = np.array([0.0, between[1], np.inf, between[3]])
    rows, corners = reference(A, least, periodic)
    count, found, got = launch(A, least, backend, periodic)
    assert 0 < count < kept.sum()
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(got, corners)


def test_a_count_over_the_capacity_is_the_true_count(backend):
    """A list of one row: the count is all of them, the row one of numpy's."""
    A = noise(STACK)
    least = np.zeros(planes_of(A))
    rows, corners = reference(A, least, periodic=True)
    count, found, got = launch(A, least, backend, capacity=1)
    assert count == len(rows)
    assert found.shape == (1, vortices.COLUMNS)
    match = np.flatnonzero((rows == found[0]).all(axis=1))
    assert len(match) == 1
    np.testing.assert_array_equal(got[0], corners[match[0]])


@pytest.mark.parametrize("periodic", PERIODIC)
def test_a_batch_is_its_planes_alone(periodic, backend):
    """Each plane of a stack finds what it finds alone, with its index."""
    A = noise(STACK)
    # Near the box means of white noise, 2: each plane masks its own share.
    least = 1.6 + 0.2 * np.arange(planes_of(A))
    _, found, got = launch(A, least, backend, periodic)
    for p, plane in enumerate(A.reshape(-1, *STACK[-2:])):
        _, alone, alone_corners = launch(plane, least[p : p + 1], backend, periodic)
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
    least = np.full(planes_of(A), 1.8)
    _, found, got = launch(np.ascontiguousarray(A), least)
    _, found_view, got_view = launch(view, least)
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


def test_a_real_field_is_refused(backend):
    """The kernel takes complex64 or complex128 only."""
    dev = kernels_of(PACKAGES[backend])
    with pytest.raises(TypeError, match="complex64 or complex128"):
        windings(
            dev,
            dev.from_host(np.zeros((4, 4), np.float32)),
            dev.from_host(np.zeros(1, np.float32)),
            1,
            1,
            1,
            False,
        )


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
