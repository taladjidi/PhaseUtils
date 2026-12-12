"""Tests of PhaseUtils.live on a simulated camera ring.

The ring is a numpy buffer of uint16 slots with padded rows, as a camera
driver's. Each slot holds the closed-form interferogram of test_contrast
(COUNTS counts per |E_ref|^2) with its own phase shift, so Live's field is
im_osc_fast_t's on the same frame, itself checked against the closed form.
"""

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
    _scan_08301817,
)

from PhaseUtils import contrast
from PhaseUtils.kernels import Backend
from PhaseUtils.live import Live, Ring, Stage
from PhaseUtils.velocity import velocity
from PhaseUtils.vortices import classify_vortices, detect_vortices

SHAPE = (256, 384)
SLOTS = 3
# pixels of padding at each row's end, as a driver's aligned row stride
ROW_PADDING = 32
# a pixel pitch (m)
PITCH = 3.45e-6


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


def test_live_divides_by_the_reference(backend):
    buffer = _ring_buffer()
    rows, cols = SHAPE
    y, x = np.mgrid[:rows, :cols]
    amplitude = 1 + 0.5 * np.cos(2 * np.pi * x / cols) * np.cos(2 * np.pi * y / rows)
    amplitude = amplitude.astype(np.float32)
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
