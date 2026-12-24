"""Tests of PhaseUtils.live on a simulated camera ring.

The ring is a numpy buffer of uint16 slots with padded rows, as a camera
driver's. Each slot holds the closed-form interferogram of test_contrast
(COUNTS counts per |E_ref|^2) with its own phase shift, so Live's field is
im_osc_fast_t's on the same frame, itself checked against the closed form.
"""

import gc
import weakref

import numpy as np
import pytest
from conftest import BACKEND_OF, host, on_backend
from test_contrast import (
    CARRIER_08301817,
    COUNTS,
    OVERLAP_08301817,
    RADIUS_08301817,
    _interferogram,
    _overlap,
    _parabola_peak,
    _scan_08301817,
    _tilted_beam,
)

from PhaseUtils import contrast
from PhaseUtils.kernels import Backend
from PhaseUtils.kernels import contrast as contrast_kernels
from PhaseUtils.kernels.contrast import real_frame_cpu
from PhaseUtils.live import Live, Ring, Stage
from PhaseUtils.velocity import velocity
from PhaseUtils.vortices import classify_vortices, detect_vortices

SHAPE = (256, 384)
SLOTS = 3
# pixels of padding at each row's end, as a driver's aligned row stride
ROW_PADDING = 32
# a pixel pitch (m)
PITCH = 3.45e-6
# Live's rigid shift against its closed form, in bins: measured max 5.8e-5 (numpy; MLX 5.7e-5)
TOL_LIVE_RIGID_BINS = 1e-4
# slot s's beam is tilted by s TILT_STEP (column, row) bins off the carrier
TILT_STEP = (1.6, -0.9)


def _ring_buffer(shape: tuple[int, int] = SHAPE) -> np.ndarray:
    """A (SLOTS, rows, cols) uint16 view with padded rows; slot s is the
    interferogram of SHAPE shifted by s along columns."""
    rows, cols = shape
    memory = np.zeros((SLOTS, rows, cols + ROW_PADDING), dtype=np.uint16)
    buffer = memory[..., :cols]
    for slot in range(SLOTS):
        frame = np.roll(_interferogram(rows, cols), slot, axis=1)
        buffer[slot] = np.round(COUNTS * frame).astype(np.uint16)
    return buffer


def _live(backend: str, buffer: np.ndarray, **options) -> Live:
    carrier = (buffer.shape[1] // 4, buffer.shape[2] // 4)
    return Live(
        Ring.of(buffer),
        Backend(BACKEND_OF[backend]),
        center=carrier,
        radius=SHAPE[0] // 4,
        pitch=PITCH,
        **options,
    )


def test_ring_view_is_the_buffer():
    buffer = _ring_buffer()
    ring = Ring.of(buffer)
    view = ring.view()
    assert np.shares_memory(view, buffer)
    np.testing.assert_array_equal(view, buffer)
    buffer[1, 2, 3] = 7
    assert view[1, 2, 3] == 7


def test_ring_view_keeps_the_owner_alive():
    buffer = _ring_buffer()
    expected = buffer.copy()
    owner = weakref.ref(buffer)
    view = Ring.of(buffer).view()
    del buffer
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(view, expected)
    del view
    gc.collect()
    assert owner() is None


def test_ring_rejects_other_buffers():
    with pytest.raises(ValueError):
        Ring.of(np.zeros((2, 4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        Ring.of(np.zeros((2, 4, 8), dtype=np.uint16)[..., ::2])


def test_live_field_is_im_osc_fast_t(backend):
    buffer = _ring_buffer()
    live = _live(backend, buffer)
    carrier = (SHAPE[0] // 4, SHAPE[1] // 4)
    try:
        loaded = live.load(0)
        for slot in range(SLOTS):
            following = live.load((slot + 1) % SLOTS)
            out = live.process(loaded, Stage.PHASE, wavevector=True)
            expected = contrast.im_osc_fast_t(
                on_backend(backend, buffer[slot]),
                radius=SHAPE[0] // 4,
                center=carrier,
            )
            np.testing.assert_array_equal(host(out.field), host(expected))
            np.testing.assert_array_equal(
                host(out.phase), host(contrast.angle_fast(expected))
            )
            k = contrast.carrier_offset(
                on_backend(backend, buffer[slot]),
                radius=SHAPE[0] // 4,
                center=carrier,
                pitch=PITCH,
            )
            np.testing.assert_allclose(host(out.wavevector), host(k), rtol=1e-6)
            assert out.velocity is None
            loaded = following
    finally:
        live.close()


def _reference_amplitude() -> np.ndarray:
    """A smooth A_ref of SHAPE, between 0.5 and 1.5, float32."""
    rows, cols = SHAPE
    y, x = np.mgrid[:rows, :cols]
    amplitude = 1 + 0.5 * np.cos(2 * np.pi * x / cols) * np.cos(2 * np.pi * y / rows)
    return amplitude.astype(np.float32)


def test_live_rigid_shift_from_rest(backend):
    rows, cols = SHAPE
    memory = np.zeros((SLOTS, rows, cols + ROW_PADDING), dtype=np.uint16)
    buffer = memory[..., :cols]
    for slot in range(SLOTS):
        tilt = (slot * TILT_STEP[0], slot * TILT_STEP[1])
        buffer[slot] = np.round(COUNTS * _tilted_beam(SHAPE, tilt)).astype(np.uint16)
    amplitude = _reference_amplitude()
    inverse = (1 / amplitude).astype(np.float32)
    live = _live(backend, buffer, reference=amplitude, rest=buffer[0].copy())
    try:
        got = [
            host(live(slot, Stage.FIELD, wavevector=True).wavevector)
            for slot in range(SLOTS)
        ]
    finally:
        live.close()
    rest = buffer[0].astype(np.float32) * inverse
    for slot in range(SLOTS):
        k = contrast.carrier_offset(
            on_backend(backend, buffer[slot].astype(np.float32) * inverse),
            radius=rows // 4,
            center=(rows // 4, cols // 4),
            pitch=PITCH,
            rest=on_backend(backend, rest),
        )
        np.testing.assert_allclose(got[slot], host(k), rtol=1e-6)
    with pytest.raises(ValueError):
        _live(backend, buffer, rest=buffer[0, :, 1:])


def test_live_rejects_odd_frames(backend):
    with pytest.raises(ValueError, match="even rows and columns"):
        _live(backend, _ring_buffer((SHAPE[0] + 1, SHAPE[1])))


def test_live_rejects_a_disk_across_the_half_spectrum_edge(backend):
    # a carrier one column from DC: the open disk reaches at most radius 2
    with pytest.raises(ValueError, match="at most 2"):
        Live(
            Ring.of(_ring_buffer()),
            Backend(BACKEND_OF[backend]),
            center=(SHAPE[0] // 4, 1),
            radius=SHAPE[0] // 4,
            pitch=PITCH,
        )


def test_live_divides_by_the_reference(backend):
    buffer = _ring_buffer()
    rows, cols = SHAPE
    amplitude = _reference_amplitude()
    live = _live(backend, buffer, reference=amplitude)
    try:
        field = host(live(1, Stage.FIELD).field)
    finally:
        live.close()
    referenced = buffer[1].astype(np.float32) * (1 / amplitude).astype(np.float32)
    expected = contrast.im_osc_fast_t(
        on_backend(backend, referenced),
        radius=rows // 4,
        center=(rows // 4, cols // 4),
    )
    np.testing.assert_array_equal(field, host(expected))


def test_live_whole_chain_on_numpy():
    live = _live("numpy", _ring_buffer(), smoothing=4 * PITCH, floor=0.1)
    out = live(0, Stage.CLUSTERS)
    step = 2 * PITCH
    np.testing.assert_array_equal(out.velocity, velocity(out.phase, dx=step))
    found = detect_vortices(out.field, 4 * PITCH, 0.1, spacing=(step, step))
    np.testing.assert_array_equal(out.vortices.positions, found.positions)
    clusters = classify_vortices(found.positions, found.charges)
    for got, expected in zip(out.clusters, clusters, strict=True):
        np.testing.assert_array_equal(got, expected)


def test_live_08301817_frame_0(backend):
    scan, reference = _scan_08301817()
    dn = np.load(scan / "fluid_dn.npy", mmap_mode="r")
    stored = np.load(scan / "field_fluid.npy", mmap_mode="r")[0]
    intensity = np.load(reference / "ref_arm_fluid.npy", mmap_mode="r")
    live = Live(
        Ring.of(np.array(dn[:1])),
        Backend(BACKEND_OF[backend]),
        center=CARRIER_08301817,
        radius=RADIUS_08301817,
        reference=contrast.reference_amplitude(intensity),
    )
    try:
        field = host(live(0, Stage.FIELD).field)
    finally:
        live.close()
    assert _overlap(field, stored) >= OVERLAP_08301817


def _ring_of(frame: np.ndarray) -> np.ndarray:
    """A (SLOTS, rows, cols) padded ring, every slot the intensity frame in COUNTS."""
    rows, cols = frame.shape
    memory = np.zeros((SLOTS, rows, cols + ROW_PADDING), dtype=np.uint16)
    buffer = memory[..., :cols]
    buffer[:] = np.round(COUNTS * frame).astype(np.uint16)
    return buffer


def _carrier_wave() -> np.ndarray:
    """exp(-i k_c.r) on SHAPE, k_c the carrier of _interferogram."""
    rows, cols = SHAPE
    y, x = np.mgrid[:rows, :cols].astype(np.float64)
    return np.exp(-2j * np.pi * ((cols // 4) * x / cols + (rows // 4) * y / rows))


def _interferogram_of(field: np.ndarray) -> np.ndarray:
    """|exp(-i k_c.r) + field|^2 on SHAPE."""
    return np.abs(_carrier_wave() + field) ** 2


def _vortex_factor(x0: float, y0: float, charge: int) -> np.ndarray:
    """(x - x0) + i charge (y - y0) on SHAPE, in pixels."""
    rows, cols = SHAPE
    y, x = np.mgrid[:rows, :cols].astype(np.float64)
    return (x - x0) + 1j * charge * (y - y0)


def _enveloped(factor: np.ndarray) -> np.ndarray:
    """factor under a Gaussian envelope of ENVELOPE pixels, peaking at AMPLITUDE."""
    rows, cols = SHAPE
    y, x = np.mgrid[:rows, :cols].astype(np.float64)
    r2 = (x - cols / 2) ** 2 + (y - rows / 2) ** 2
    field = factor * np.exp(-r2 / (2 * ENVELOPE**2))
    return AMPLITUDE * field / np.abs(field).max()


# Gaussian envelope's 1/sqrt(e) radius (pixels), wide against the vortex core.
ENVELOPE = 60.0
# the planted fields' peak amplitude, in units of the reference arm's
AMPLITUDE = 0.5
# probe tilt of the plane wave, in bins of the frame's spectrum, along x
TILT_BINS = 3
# border dropped around the velocity's interior mean (cells)
BORDER = 4
# the tilt's relative tolerance
TILT_TOLERANCE = 0.01
# a planted dipole's separation (pixels)
DIPOLE_SEPARATION = 20
# (x, y) of a vortex (pixels) 2.2 envelope widths from the beam's centre
DIM_VORTEX = (80.0, 60.0)


def test_live_ignores_a_slot_the_camera_overwrites(backend):
    buffer = _ring_buffer()
    untouched = np.array(buffer)
    options = {"smoothing": 4 * PITCH, "floor": 0.1}
    live = _live(backend, buffer, **options)
    fresh = _live(backend, untouched, **options)
    try:
        out = live(0, Stage.CLUSTERS)
        buffer[0] = 0
        expected = fresh(0, Stage.CLUSTERS)
    finally:
        live.close()
        fresh.close()
    for name in ("field", "phase", "velocity"):
        np.testing.assert_array_equal(
            host(getattr(out, name)), host(getattr(expected, name))
        )
    np.testing.assert_array_equal(
        host(out.vortices.positions), host(expected.vortices.positions)
    )


def test_uploads_refuse_an_unprocessed_buffer(backend):
    if backend != "cupy":
        pytest.skip("CUDA uploads only")
    live = _live(backend, _ring_buffer())
    try:
        first = live.load(0)
        live.load(1)
        with pytest.raises(RuntimeError, match="buffer 0"):
            live.load(2)
        live.process(first)
        live.load(2)
    finally:
        live.close()


def test_uploads_refuse_a_processed_frame_again(backend):
    if backend != "cupy":
        pytest.skip("CUDA uploads only")
    live = _live(backend, _ring_buffer())
    try:
        first = live.load(0)
        live.process(first)
        with pytest.raises(RuntimeError, match="processed already"):
            live.process(first)
        live.load(1)
        live.load(2)
    finally:
        live.close()


def test_uploads_refuse_a_stale_handle(backend):
    if backend != "cupy":
        pytest.skip("CUDA uploads only")
    buffer = _ring_buffer()
    live = _live(backend, buffer)
    try:
        a = live.load(0)
        live.process(a)
        b = live.load(1)
        live.process(b)
        c = live.load(2)
        with pytest.raises(RuntimeError, match="stale"):
            live.process(a)
        out = live.process(c)
    finally:
        live.close()
    _assert_live_field(out, buffer, 2)


def _injected_failure(*args, **kwargs):
    raise RuntimeError("injected failure")


def _assert_live_field(out, buffer: np.ndarray, slot: int) -> None:
    expected = contrast.im_osc_fast_t(
        on_backend("cupy", buffer[slot]),
        radius=SHAPE[0] // 4,
        center=(SHAPE[0] // 4, SHAPE[1] // 4),
    )
    np.testing.assert_array_equal(host(out.field), host(expected))


def test_uploads_release_a_buffer_whose_processing_failed(backend, monkeypatch):
    if backend != "cupy":
        pytest.skip("CUDA uploads only")
    buffer = _ring_buffer()
    live = _live(backend, buffer)
    try:
        first = live.load(0)
        with monkeypatch.context() as patch:
            patch.setattr(contrast_kernels, "real_frame", _injected_failure)
            with pytest.raises(RuntimeError, match="injected failure"):
                live.process(first)
        with pytest.raises(RuntimeError, match="processing failed"):
            live.process(first)
        live.load(1)
        out = live.process(live.load(2))
    finally:
        live.close()
    _assert_live_field(out, buffer, 2)


def test_uploads_release_a_buffer_whose_copy_failed(backend, monkeypatch):
    if backend != "cupy":
        pytest.skip("CUDA uploads only")
    buffer = _ring_buffer()
    live = _live(backend, buffer)
    assert live.uploads is not None
    runtime = live.uploads.cp.cuda.runtime
    try:
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "memcpy2DAsync", _injected_failure)
            with pytest.raises(RuntimeError, match="injected failure"):
                live.load(0)
        first = live.load(0)
        live.load(1)
        out = live.process(first)
    finally:
        live.close()
    _assert_live_field(out, buffer, 0)


def test_live_rejects_a_reference_of_the_wrong_shape():
    with pytest.raises(ValueError, match="reference"):
        _live("numpy", _ring_buffer(), reference=np.ones((8, 8), np.float32))


def test_real_frame_cpu_rejects_an_inverse_of_the_wrong_shape():
    frame = np.zeros((16, 16), dtype=np.uint16)
    with pytest.raises(ValueError, match="inverse"):
        real_frame_cpu(frame, np.ones((8, 8), np.float32))


def test_reference_amplitude_ignores_negative_and_nan(backend):
    intensity = np.full((8, 8), 4.0, dtype=np.float32)
    intensity[1, 2] = -3.0
    intensity[5, 6] = np.nan
    out = host(contrast.reference_amplitude(on_backend(backend, intensity)))
    assert out[1, 2] == 1 and out[5, 6] == 1
    assert np.isfinite(out).all()
    mask = np.ones((8, 8), dtype=bool)
    mask[1, 2] = mask[5, 6] = False
    np.testing.assert_array_equal(out[mask], 2.0)


def test_live_velocity_of_a_plane_wave(backend):
    rows, cols = SHAPE
    q = 2 * np.pi * TILT_BINS / cols
    x = np.arange(cols)
    probe = np.exp(1j * q * x)[None, :] * np.ones((rows, 1))
    buffer = _ring_of(_interferogram_of(probe))
    live = _live(backend, buffer)
    try:
        velocity_ = host(live(0, Stage.VELOCITY).velocity)
    finally:
        live.close()
    inner = velocity_[:, BORDER:-BORDER, BORDER:-BORDER]
    # rad per unit of pitch, as the field's spacing is 2 pitch
    expected = q / PITCH
    assert abs(inner[0].mean() - expected) < TILT_TOLERANCE * expected
    assert abs(inner[1].mean()) < TILT_TOLERANCE * expected


def test_live_finds_a_planted_vortex(backend):
    x0, y0 = 190.37, 131.62
    field = _enveloped(_vortex_factor(x0, y0, +1))
    live = _live(
        backend,
        _ring_of(_interferogram_of(field)),
        smoothing=4 * PITCH,
        floor=0.0,
    )
    try:
        found = live(0, Stage.VORTICES).vortices
    finally:
        live.close()
    positions = host(found.positions)
    assert len(positions) == 1
    assert host(found.charges)[0] == 1
    np.testing.assert_allclose(positions[0], np.array([x0, y0]) * PITCH, atol=PITCH)


def test_live_pairs_a_planted_dipole(backend):
    cols = SHAPE[1]
    xa, xb = (cols - DIPOLE_SEPARATION) / 2 + 0.4, (cols + DIPOLE_SEPARATION) / 2 + 0.4
    y0 = SHAPE[0] / 2 + 0.3
    field = _enveloped(_vortex_factor(xa, y0, +1) * _vortex_factor(xb, y0, -1))
    live = _live(
        backend,
        _ring_of(_interferogram_of(field)),
        smoothing=4 * PITCH,
        floor=0.0,
    )
    try:
        out = live(0, Stage.CLUSTERS)
    finally:
        live.close()
    assert sorted(host(out.vortices.charges)) == [-1, 1]
    assert len(host(out.clusters.dipoles)) == 1
    assert len(host(out.clusters.members)) == 0


def test_live_rigid_shift_closed_form(backend):
    rows, cols = SHAPE
    memory = np.zeros((SLOTS, rows, cols + ROW_PADDING), dtype=np.uint16)
    buffer = memory[..., :cols]
    for slot in range(SLOTS):
        tilt = (slot * TILT_STEP[0], slot * TILT_STEP[1])
        buffer[slot] = np.round(COUNTS * _tilted_beam(SHAPE, tilt)).astype(np.uint16)
    live = _live(backend, buffer, rest=buffer[0].copy())
    try:
        got = np.stack(
            [
                host(live(slot, Stage.FIELD, wavevector=True).wavevector)
                for slot in range(SLOTS)
            ]
        )
    finally:
        live.close()
    bins = got * np.array([cols, rows]) * PITCH / (2 * np.pi)
    expected = [
        [_parabola_peak(slot * TILT_STEP[0]), _parabola_peak(slot * TILT_STEP[1])]
        for slot in range(SLOTS)
    ]
    np.testing.assert_allclose(bins, expected, atol=TOL_LIVE_RIGID_BINS)


def _vortex_count(buffer: np.ndarray, smoothing: float, floor: float) -> int:
    """The number of vortices Live finds in slot 0 with these mask settings."""
    live = _live("numpy", buffer, smoothing=smoothing, floor=floor)
    try:
        return len(live(0, Stage.VORTICES).vortices.charges)
    finally:
        live.close()


def test_live_masks_vortices_with_its_smoothing_and_floor():
    """A vortex in the beam's centre and one in its dim wing, at DIM_VORTEX."""
    factor = _vortex_factor(SHAPE[1] / 2, SHAPE[0] / 2, 1)
    field = _enveloped(factor * _vortex_factor(*DIM_VORTEX, -1))
    buffer = _ring_of(_interferogram_of(field))
    assert _vortex_count(buffer, 4 * PITCH, 0.001) == 1
    assert _vortex_count(buffer, 4 * PITCH, 0.0) == 2
    assert _vortex_count(buffer, 16 * PITCH, 0.001) == 2
