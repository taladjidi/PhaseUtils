"""Live phase retrieval: camera ring buffer -> field -> phase -> later stages.

A camera driver writes uint16 frames into a ring of slots. Live registers
the ring once, reads a slot without a copy on the host (a strided numpy view;
on Metal an MLX array aliasing it through DLPack; on CUDA a page-locked
upload on a copy stream overlapped with the previous frame's compute), and
recovers the field on the decimated grid of contrast.im_osc_fast_t with a
fixed carrier: its center and radius are given once, never searched.
Velocity, vortex detection and classification are plain calls to
velocity.velocity, vortices.detect_vortices and vortices.classify_vortices.
"""

import enum
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from .kernels import Backend, kernels_of
from .kernels import contrast as kernels
from .velocity import velocity
from .vortices import classify_vortices, detect_vortices

# The ring's pixels: the camera's 12- or 16-bit counts (Mono12/Mono16).
PIXEL = np.dtype(np.uint16)
# CUDA device buffers the copy stream fills in turn: one being computed on,
# one being uploaded (double buffering).
UPLOAD_BUFFERS = 2
# cudaMemcpyHostToDevice (CUDA runtime API, enum cudaMemcpyKind)
HOST_TO_DEVICE = 1
# cudaHostRegisterPortable: the pinned ring is seen by every CUDA context
HOST_REGISTER_PORTABLE = 1


class Stage(enum.IntEnum):
    """The last stage Live.process computes; each needs the ones before."""

    FRAME = 0
    FIELD = 1
    PHASE = 2
    VELOCITY = 3
    VORTICES = 4
    CLUSTERS = 5


@dataclass(frozen=True)
class Ring:
    """A camera ring buffer of uint16 frames, addressed by slot.

    Attributes:
        address (int): Address of slot 0's first pixel.
        slots (int): Number of slots.
        rows (int): Rows of a frame.
        cols (int): Columns of a frame.
        slot_stride (int): Bytes from a slot to the next.
        row_stride (int): Bytes from a row to the next.
        owner (Any): The object owning the memory, kept alive with the ring
            and its views.
    """

    address: int
    slots: int
    rows: int
    cols: int
    slot_stride: int
    row_stride: int
    owner: Any = None

    @classmethod
    def of(cls, buffer: np.ndarray) -> "Ring":
        """Return the ring of a (slots, rows, cols) uint16 numpy array."""
        if buffer.ndim != 3 or buffer.dtype != PIXEL:
            raise ValueError("a ring is a (slots, rows, cols) uint16 array")
        elif buffer.strides[2] != PIXEL.itemsize or min(buffer.strides) < 0:
            raise ValueError("a ring's pixels are contiguous along rows")
        else:
            slots, rows, cols = buffer.shape
            return cls(
                buffer.ctypes.data, slots, rows, cols, *buffer.strides[:2], buffer
            )

    @property
    def nbytes(self) -> int:
        """Bytes from the first pixel to one past the last."""
        last = (self.slots - 1) * self.slot_stride + (self.rows - 1) * self.row_stride
        return last + self.cols * PIXEL.itemsize

    @property
    def __array_interface__(self) -> dict:
        """The ring's slots as a read-only numpy array interface (version 3)."""
        return {
            "version": 3,
            "shape": (self.slots, self.rows, self.cols),
            "typestr": PIXEL.str,
            "data": (self.address, True),
            "strides": (self.slot_stride, self.row_stride, PIXEL.itemsize),
        }

    def view(self) -> np.ndarray:
        """Return the ring as a read-only (slots, rows, cols) numpy view,
        without a copy; its base is the ring, which keeps owner alive."""
        return np.asarray(self)


class Frame(NamedTuple):
    """One frame's results, None past the stage computed.

    Attributes:
        field (Any): (Ny // 2, Nx // 2) complex64 field conj(E_ref) E.
        phase (Any): Its argument, float32.
        wavevector (Any): (2,) (kx, ky) of contrast.carrier_offset, in rad
            per unit of pitch: the rigid shift from Live's rest frame if it
            has one, else the centroid; None if not asked for.
        velocity (Any): velocity.velocity(phase, dx=2 pitch).
        vortices (Any): vortices.detect_vortices of the field.
        clusters (Any): vortices.classify_vortices of the vortices.
    """

    field: Any = None
    phase: Any = None
    wavevector: Any = None
    velocity: Any = None
    vortices: Any = None
    clusters: Any = None


def host_frame(frame, ring: Ring, name: str) -> np.ndarray:
    """Return a (rows, cols) frame of any backend as numpy, or raise ValueError."""
    host = kernels_of(kernels.backend(frame)[0]).to_host(frame)
    if host.shape != (ring.rows, ring.cols):
        raise ValueError(
            f"{name} of shape {host.shape} for frames of shape {(ring.rows, ring.cols)}"
        )
    else:
        return host


def evaluate(value) -> None:
    """Evaluate every MLX array of value, an array, None or nested tuples."""
    import mlx.core as mx

    if isinstance(value, mx.array):
        mx.eval(value)
    elif isinstance(value, tuple):
        for item in value:
            evaluate(item)


class Live:
    """Frame -> field -> phase -> velocity, vortices and clusters, per slot.

    On CUDA, load the next slot before processing the current one: its
    upload runs on the copy stream while the current frame is computed.
    Each CUDA load returns a new handle; one from an earlier load of the
    same buffer is refused.
    """

    def __init__(
        self,
        ring: Ring,
        backend: Backend = Backend.CPU,
        *,
        center: tuple[int, int],
        radius: int,
        reference=None,
        rest: Any = None,
        pitch: float = 1.0,
        smoothing: float = 1.0,
        floor: float = 0.1,
    ) -> None:
        """Register the ring and fix the carrier.

        Args:
            ring (Ring): The camera's ring buffer.
            backend (Backend): Where the frames are processed.
            center (tuple): (row, column) of the carrier in the frame's rfft2
                spectrum, as contrast.im_osc_fast_t.
            radius (int): Radius in bins of the band about the carrier.
            reference (Any): The reference arm's amplitude A_ref (Ny, Nx)
                (contrast.reference_amplitude), dividing every frame, or None.
            rest (Any): A frame at rest (Ny, Nx), any backend, divided by the
                reference as the frames: the wavevector is then the rigid
                shift from it (contrast.carrier_offset's rest), else the
                centroid.
            pitch (float): The camera's pixel pitch: field cells are 2 pitch.
            smoothing (float): detect_vortices' smoothing, in the unit of pitch
                (m for pitch in m).
            floor (float): detect_vortices' floor.

        Raises:
            ValueError: If the ring's rows or columns are odd
                (kernels.checked_grid), the band crosses the edge of the rfft2
                spectrum (kernels.band), or reference or rest is not a frame.
        """
        self.ring = ring
        self.backend = backend
        self.dev = kernels_of(backend)
        self.frames = ring.view()
        self.band = kernels.checked_grid(
            kernels.band((ring.rows, ring.cols), center, radius, decimated=True)
        )
        self.pitch = pitch
        self.smoothing = smoothing
        self.floor = floor
        self.inverse = None
        if reference is not None:
            amplitude = host_frame(reference, ring, "reference")
            inverse = (1 / amplitude).astype(np.float32)
            self.inverse = self.dev.from_host(np.ascontiguousarray(inverse))
        self.rest = None
        if rest is not None:
            self.rest = self.rest_power(host_frame(rest, ring, "rest"))
        self.uploads = None
        if backend is Backend.CUDA:
            self.uploads = Uploads(ring)

    def rest_power(self, frame: np.ndarray):
        """Return a frame at rest's kernels.rest_power, for kernels.offset."""
        real = kernels.real_frame(
            self.dev.from_host(np.ascontiguousarray(frame)), self.inverse
        )
        spectrum = kernels.rfft2(real)
        power = kernels.rest_power(kernels.demodulate(spectrum, self.band))
        if self.backend is Backend.METAL:
            evaluate(power)
        return power

    def load(self, slot: int):
        """Return slot's frame on the backend: a view on the CPU and Metal,
        on CUDA a new view of a device buffer whose upload is queued on the
        copy stream (a handle from an earlier load of that buffer is refused)."""
        match self.backend:
            case Backend.CPU:
                return self.frames[slot]
            case Backend.METAL:
                return self.dev.xp.from_dlpack(self.frames[slot])
            case _ if self.uploads is not None:
                return self.uploads.load(slot)
            case _:
                raise RuntimeError("load after close")

    def process(
        self, frame, stage: Stage = Stage.PHASE, wavevector: bool = False
    ) -> Frame:
        """Return frame's results up to stage, computed (on Metal, MLX is lazy
        and the frame aliases a ring slot the camera may overwrite).

        Args:
            frame (Any): A frame of load.
            stage (Stage): The last stage computed.
            wavevector (bool): Whether the carrier offset is computed too:
                the rigid shift from rest if Live has one, else the centroid.

        Returns:
            Frame: The results, None past stage.
        """
        results = self.compute(frame, stage, wavevector)
        if self.backend is Backend.METAL:
            evaluate(results)
        return results

    def compute(self, frame, stage: Stage, wavevector: bool) -> Frame:
        """Return frame's results up to stage, possibly not yet evaluated."""
        if self.uploads is not None:
            self.uploads.check(frame)
        try:
            if self.uploads is not None:
                self.uploads.wait(frame)
            real = kernels.real_frame(frame, self.inverse)
        finally:
            # release the upload buffer even if reading it failed
            if self.uploads is not None:
                self.uploads.consumed(frame)
        if stage < Stage.FIELD:
            return Frame()
        band_spectrum = kernels.demodulate(kernels.rfft2(real), self.band)
        offset = None
        if wavevector:
            bins = kernels.offset(band_spectrum, self.rest)
            offset = kernels.wavevector(bins, self.band.image, self.pitch)
        field = kernels.band_field(band_spectrum, centre=True)
        results = Frame(field=field, wavevector=offset)
        if stage < Stage.PHASE:
            return results
        results = results._replace(phase=kernels.angle(field))
        step = 2 * self.pitch
        if stage < Stage.VELOCITY:
            return results
        results = results._replace(velocity=velocity(results.phase, dx=step))
        if stage < Stage.VORTICES:
            return results
        found = detect_vortices(field, self.smoothing, self.floor, spacing=(step, step))
        results = results._replace(vortices=found)
        if stage < Stage.CLUSTERS:
            return results
        return results._replace(
            clusters=classify_vortices(found.positions, found.charges)
        )

    def __call__(self, slot: int, stage: Stage = Stage.PHASE, wavevector: bool = False):
        """Return process(load(slot), stage, wavevector)."""
        return self.process(self.load(slot), stage, wavevector)

    def close(self) -> None:
        """Unregister the ring (CUDA)."""
        if self.uploads is not None:
            self.uploads.close()
            self.uploads = None


class Uploads:
    """CUDA uploads of a page-locked ring's slots, double-buffered.

    The copy stream fills buffer i once the compute stream has read it
    (event consumed[i]); the compute stream reads it once filled (loaded[i]).
    """

    def __init__(self, ring: Ring) -> None:
        import cupy as cp

        self.cp = cp
        self.ring = ring
        cp.cuda.runtime.hostRegister(ring.address, ring.nbytes, HOST_REGISTER_PORTABLE)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.buffers = [
            cp.empty((ring.rows, ring.cols), dtype=PIXEL) for _ in range(UPLOAD_BUFFERS)
        ]
        self.loaded = [cp.cuda.Event() for _ in range(UPLOAD_BUFFERS)]
        self.read = [cp.cuda.Event() for _ in range(UPLOAD_BUFFERS)]
        for event in self.read:
            event.record()
        self.pending = [False] * UPLOAD_BUFFERS
        self.issued = [None] * UPLOAD_BUFFERS
        self.next = 0

    def load(self, slot: int):
        """Queue slot's upload into the next buffer; return a new view of the buffer, one per load."""
        if not 0 <= slot < self.ring.slots:
            raise IndexError(f"slot {slot} of a {self.ring.slots}-slot ring")
        else:
            i = self.next
            if self.pending[i]:
                raise RuntimeError(
                    f"upload buffer {i} holds a frame not processed yet: "
                    "process the previously loaded frame first"
                )
            self.stream.wait_event(self.read[i])
            row_bytes = self.ring.cols * PIXEL.itemsize
            self.cp.cuda.runtime.memcpy2DAsync(
                self.buffers[i].data.ptr,
                row_bytes,
                self.ring.address + slot * self.ring.slot_stride,
                self.ring.row_stride,
                row_bytes,
                self.ring.rows,
                HOST_TO_DEVICE,
                self.stream.ptr,
            )
            self.loaded[i].record(self.stream)
            # only a queued upload holds the buffer: a failed one leaves it free
            self.pending[i] = True
            self.next = (i + 1) % UPLOAD_BUFFERS
            handle = self.buffers[i].view()
            self.issued[i] = handle
            return handle

    def index(self, frame) -> int | None:
        """Return the buffer frame is a view of, or None for the caller's array."""
        return next(
            (
                i
                for i, b in enumerate(self.buffers)
                if frame is b or getattr(frame, "base", None) is b
            ),
            None,
        )

    def wait(self, frame) -> None:
        """Make the compute stream wait for frame's upload."""
        i = self.index(frame)
        if i is not None:
            self.cp.cuda.get_current_stream().wait_event(self.loaded[i])

    def check(self, frame) -> None:
        """Raise if frame is an upload handle that is stale or already consumed."""
        i = self.index(frame)
        if i is None:
            return
        if frame is not self.issued[i]:
            raise RuntimeError(
                "frame is a stale upload: its buffer was loaded again since "
                "(pass the value load returned last)"
            )
        if not self.pending[i]:
            raise RuntimeError(
                "frame was processed already, or its processing failed: "
                "load its slot again"
            )

    def consumed(self, frame) -> None:
        """Let the copy stream refill frame's buffer once the compute stream read it."""
        i = self.index(frame)
        if i is not None and self.pending[i]:
            self.read[i].record(self.cp.cuda.get_current_stream())
            self.pending[i] = False

    def close(self) -> None:
        """Wait for the uploads and unregister the ring."""
        self.stream.synchronize()
        self.cp.cuda.runtime.hostUnregister(self.ring.address)
