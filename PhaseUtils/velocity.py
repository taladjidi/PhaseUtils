"""
Created on Wed Sep 14 20:45:44 2022

@author: Tangui Aladjidi

Velocities, energies and spectra of a 2D quantum fluid's field, on numpy,
cupy or MLX arrays: each function returns arrays of its input's library
(kernels/velocity.py runs the kernels). Axes: x runs along the columns, y
along the rows (row index increasing); a vector field is ``[vx, vy]`` of
shape ``(2, rows, cols)``. The velocity of exp(i (kx x + ky y)) is +(kx, ky).
The velocity, the Helmholtz decomposition and the projections compute in
float32 (complex64); sums in float64 but on MLX (float32).
"""

from types import ModuleType
from typing import Any

import numpy as np
from scipy import fft, spatial, special

from . import kernels
from .kernels import Backend
from .kernels import velocity as flow

FFT_WORKERS = -1  # threads of scipy.fft: -1 uses every CPU core


def _backend(A) -> tuple[ModuleType, Any]:
    """Return the kernels module of A's backend and A; numpy's for anything
    else, A then as a numpy array."""
    backend = kernels.find_backend(A)
    if backend is None:
        return kernels.kernels_of(Backend.CPU), np.asarray(A)
    else:
        return kernels.kernels_of(backend), A


def _on(dev: ModuleType, A):
    """Return A on dev's backend: as is if it is there, uploaded from the host.

    Raises:
        TypeError: If A is on another device.
    """
    backend = kernels.find_backend(A)
    if backend is None or backend is Backend.CPU:
        return dev.from_host(np.asarray(A))
    elif kernels.kernels_of(backend) is dev:
        return A
    else:
        raise TypeError(
            f"arrays on {backend.value} and {dev.__name__}: put them on one device"
        )


def _host(A) -> np.ndarray:
    """Return A as a numpy array."""
    backend = kernels.find_backend(A)
    if backend is None:
        return np.asarray(A)
    else:
        return kernels.kernels_of(backend).to_host(A)


def _fft_options(dev: ModuleType) -> dict:
    """Return the keywords of dev's FFTs: scipy's thread count on the CPU."""
    return {"workers": FFT_WORKERS} if dev.xp is np else {}


def _total(A) -> float:
    """Return the sum of A's elements: accumulated in float64 on numpy and
    cupy, in float32 on MLX, which has no float64 on its GPU."""
    match kernels.backend_of(A):
        case Backend.CPU | Backend.CUDA:
            return float(A.sum(dtype=np.float64))
        case Backend.METAL:
            return float(A.sum().item())


def az_avg(image, center: tuple):
    """Calculates the azimuthally averaged radial profile.

    Bin n holds the pixels whose distance to the center rounds to n (half to
    even), the distance in float64 (float32 on MLX).

    Args:
        image (Any): The real 2D image (numpy, cupy or MLX).
        center (tuple): The [x, y] pixel coordinates used as the center.

    Returns:
        Any: The radially averaged profile, one bin per pixel of radius up to
          the farthest pixel; an empty bin is 0. float64 (float32 on MLX).
    """
    dev, image = _backend(image)
    sums, counts = flow.radial_sum(image, center, counted=True)
    return dev.xp.where(counts > 0, sums / dev.xp.maximum(counts, 1), 0)


def az_sum(image, center: tuple):
    """Calculates the azimuthally summed radial profile.

    Bin n holds the pixels whose distance to the center rounds to n, so the
    profile sums to image.sum(). The numpy result is reproducible bit for
    bit; cupy's and MLX's add atomically, in an order that changes the last
    bit between calls.

    Args:
        image (Any): The real 2D image (numpy, cupy or MLX).
        center (tuple): The [x, y] pixel coordinates used as the center.

    Returns:
        Any: The radially summed profile, one bin per pixel of radius up to
          the farthest pixel, float64 (float32 on MLX).
    """
    _, image = _backend(image)
    return flow.radial_sum(image, center, counted=False)[0]


def velocity(phase, dx: float = 1):
    """Returns the velocity, the phase gradient, of a phase or a field.

    For a field psi this is the superfluid velocity ``Im(conj(psi) grad psi) /
    |psi|^2``, taken from psi's phase: the step along each link is the phase
    difference wrapped into [-pi, pi] (np.unwrap's), and a point's derivative
    the mean of its two links' (np.gradient's central difference; one link at
    an edge). A plane wave exp(i k x) gives exactly k for ``|k dx| < pi``.

    Args:
        phase (Any): The field's phase (real) or the field itself (complex),
          2D, of numpy, cupy or MLX.
        dx (float, optional): the pixel size in m. Defaults to 1 (adimensional).

    Returns:
        Any: The velocity field [vx, vy], (2, rows, cols) float32, vx along
        the columns and vy along the rows. Phase steps larger than pi per
        pixel alias.

    Raises:
        ValueError: If the input is not one plane of 2 x 2 at least, or dx
            is not > 0.
    """
    _, phase = _backend(phase)
    return flow.gradient(phase, dx, weighted=False)


def helmholtz_decomp(field, plot=False, dx: float = 1) -> tuple:
    """Decomposes a field's flow into compressible and incompressible velocities

    The velocity is weighted by the amplitude, ``|field| * grad(phase)``, and
    projected with periodic boundaries in float32. The uniform flow (k = 0)
    is both divergence and curl free: it is put in v_inc.

    Args:
        field (Any): 2D array of the field (numpy, cupy or MLX); cast to complex64.
        plot (bool, optional): Final plots (needs matplotlib). Defaults to False.
        dx (float, optional): Spatial sampling size in m. Defaults to 1.
    Returns:
        tuple: (velo, v_inc, v_comp) a tuple containing the weighted velocity
        field, the incompressible velocity and compressible velocity, in rad
        per unit of dx (rad/m for dx in m), each (2, rows, cols) float32 of
        the field's library.
    """
    dev, field = _backend(field)
    sy, sx = flow.plane_shape(field)
    velo = flow.gradient(dev.cast(field, np.complex64), dx, weighted=True)
    spectra = dev.fft.rfft2(velo, **_fft_options(dev))
    v_comp = dev.fft.irfft2(
        flow.longitudinal(spectra, sx), s=(sy, sx), **_fft_options(dev)
    )
    v_inc = velo - v_comp
    if plot:
        _plot_helmholtz(_host(velo), _host(v_inc), _host(v_comp))
    return velo, v_inc, v_comp


def _plot_helmholtz(velo: np.ndarray, v_inc: np.ndarray, v_comp: np.ndarray) -> None:
    """Show the moduli of the velocities and the streamlines of v_inc.

    Args:
        velo (np.ndarray): Velocity field [vx, vy].
        v_inc (np.ndarray): Incompressible velocity.
        v_comp (np.ndarray): Compressible velocity.
    """
    import matplotlib.pyplot as plt

    flow = np.hypot(v_inc[0], v_inc[1])
    YY, XX = np.indices(flow.shape)
    fig, ax = plt.subplots(2, 2, figsize=[12, 9])
    im0 = ax[0, 0].imshow(np.hypot(velo[0], velo[1]))
    ax[0, 0].set_title(r"$|v^{tot}|$")
    ax[0, 0].set_xlabel("x")
    ax[0, 0].set_ylabel("y")
    fig.colorbar(im0, ax=ax[0, 0])

    im1 = ax[0, 1].imshow(flow)
    ax[0, 1].set_title(r"$|v^{inc}|$")
    ax[0, 1].set_xlabel("x")
    ax[0, 1].set_ylabel("y")
    fig.colorbar(im1, ax=ax[0, 1])

    im2 = ax[1, 0].imshow(np.hypot(v_comp[0], v_comp[1]))
    ax[1, 0].set_title(r"$|v^{comp}|$")
    ax[1, 0].set_xlabel("x")
    ax[1, 0].set_ylabel("y")
    fig.colorbar(im2, ax=ax[1, 0])

    # flows are calculated by streamplot
    im3 = ax[1, 1].imshow(flow, cmap="viridis")
    ax[1, 1].streamplot(
        XX, YY, v_inc[0], v_inc[1], density=2, color="white", linewidth=0.5
    )
    ax[1, 1].set_title(r"$v^{inc}$")
    ax[1, 1].set_xlabel("x")
    ax[1, 1].set_ylabel("y")
    fig.colorbar(im3, ax=ax[1, 1], label=r"$|v^{inc}|$")
    plt.show()


def _squared_norm(u) -> float:
    """Sum of |u|^2 over every element (in float64 but on MLX).

    Args:
        u (Any): Array of any shape.

    Returns:
        float: The sum.
    """
    dev, u = _backend(u)
    return _total(dev.xp.abs(u) ** 2)


def energy(ucomp, uinc) -> tuple[float, float]:
    """Computes the total energy contained in the given compressible
    and incompressible velocities

    The energy of u is ``sum_k |FFT(u)|^2 / (pixel count)`` over the full
    spectrum and both components, which is ``sum |u|^2`` over the pixels by
    Parseval: it is computed in real space.

    Args:
        ucomp (Any): Compressible velocity field [vx, vy]
        uinc (Any): Incompressible velocity field [vx, vy]

    Returns:
        (Ucc, Uii): The total compressible and incompressible energies
    """
    return _squared_norm(ucomp), _squared_norm(uinc)


def _radial_power(u):
    """Power spectrum of a real vector field summed over rings of |k|.

    The half spectrum of rfft2, each column but k_x = 0 and the even
    Nyquist counted twice for its mirror -k, which lies on the same ring.

    Args:
        u (Any): Real velocity field [vx, vy], shape (2, ny, nx).

    Returns:
        Any: sum of |FFT(u)|^2 / (ny * nx) over each ring, the ring n holding
          the modes whose |k| rounds to n * 2 pi / (min(ny, nx) * spacing).

    Raises:
        TypeError: If u is complex.
    """
    dev, u = _backend(u)
    if flow.is_complex(u):
        raise TypeError(f"energy spectra take real velocities, not {u.dtype}")
    ny, nx = u.shape[-2:]
    spectra = dev.fft.rfft2(u, **_fft_options(dev))
    power = dev.xp.sum(dev.xp.abs(spectra) ** 2, axis=0) / (ny * nx)
    mirrored = (nx - 1) // 2 + 1  # columns 1 to here stand for their -k too
    power = dev.xp.concatenate(
        [power[:, :1], 2 * power[:, 1:mirrored], power[:, mirrored:]], axis=1
    )
    power = dev.fft.fftshift(power, axes=(0,))
    side = min(ny, nx)
    return flow.radial_sum(
        power, (0, ny // 2), counted=False, scale=(side / nx, side / ny)
    )[0]


def energy_spectrum(ucomp, uinc) -> tuple:
    """Computes the compressible and incompressible energy spectra
    using the Fourier transform of the velocity fields

    Each spectrum sums to the matching energy() (Parseval).

    Args:
        ucomp (Any): Compressible velocity field [vx, vy], real.
        uinc (Any): Incompressible velocity field [vx, vy], real.

    Returns:
        (Ucc, Uii): The compressible / incompressible energies as a function
        of the wavevector k: ring n holds the modes whose ``|k|`` rounds to
        n * 2 pi / (min(ny, nx) * spacing). On MLX ``|k|`` is rounded in float32:
        a mode half-way between two rings of a non-square grid may fall in the
        other one (30 modes of the half spectrum at 1080 x 1920).
    """
    return _radial_power(ucomp), _radial_power(uinc)


def ck(vortices, k: int) -> float:
    """Compute the correlation function.

    C_k is the fraction of same-sign vortices among the k nearest neighbors
    (0.5 for random signs), the C_B of White, Barenghi and Proukakis
    (arXiv:1204.1519); their distance cutoff is not applied. The neighbors are
    found with scipy's KDTree on the host, on every thread.

    Args:
        vortices (Any): Vortices array (x, y, l), (n, 3), of any library.
        k (int): The kth neighbor up until which to compute the correlation

    Returns:
        float: C_k the correlation coefficient

    Raises:
        ValueError: If k is not in [1, len(vortices) - 1].
    """
    vortices = np.asarray(_host(vortices), dtype=np.float64)
    if not 1 <= k < len(vortices):
        raise ValueError(f"k = {k} needs 1 <= k < {len(vortices)} vortices")
    tree = spatial.KDTree(vortices[:, 0:2])
    # the 0th neighbor is the vortex itself
    neighbors = tree.query(vortices[:, 0:2], k=k + 1, workers=FFT_WORKERS)[1][:, 1:]
    charges = vortices[:, 2]
    return float(np.mean(charges[:, None] * charges[neighbors] > 0))


def _derivative(xp: ModuleType, A, axis: int):
    """np.gradient(A, axis=axis) at unit spacing (edge_order 1), for any xp."""
    B = xp.moveaxis(A, axis, 0)
    D = xp.concatenate(
        [B[1:2] - B[0:1], (B[2:] - B[:-2]) / 2, B[-1:] - B[-2:-1]], axis=0
    )
    return xp.moveaxis(D, 0, axis)


def drag_force(psi, U):
    """Computes the drag force considering an obstacle map U(r)
    and an intensity map I(r)

    F = -sum over the pixels of I grad U, grad U per pixel (np.gradient).

    Args:
        psi (Any): Intensity map ``|psi|^2`` (real), (ny, nx) or a stack
          (..., ny, nx), of numpy, cupy or MLX.
        U (Any): Potential map (ny, nx), on psi's device or the host; a
          complex one is taken as its real part.

    Returns:
        Any: The drag force in a.u, (..., 2) = (fx, fy) per plane, of psi's
          library: shape (2,) for one plane.

    Raises:
        TypeError: If psi is complex: pass the intensity abs(psi) ** 2.
    """
    dev, psi = _backend(psi)
    if flow.is_complex(psi):
        raise TypeError(
            f"drag_force takes the intensity |psi|^2, not a {psi.dtype} field: "
            "pass abs(psi) ** 2"
        )
    xp = dev.xp
    U = _on(dev, U)
    if flow.is_complex(U):
        U = xp.real(U)
    U = U * 1.0  # an unsigned U would wrap in the differences
    fx = -xp.sum(_derivative(xp, U, -1) * psi, axis=(-2, -1))
    fy = -xp.sum(_derivative(xp, U, -2) * psi, axis=(-2, -1))
    return xp.stack([fx, fy], axis=-1)


def _linear_fft_shape(shape: tuple) -> tuple:
    """FFT shape that holds every lag of a linear correlation, per axis.

    Args:
        shape (tuple): Shape of the correlated arrays.

    Returns:
        tuple: The 5-smooth length at least 2 n - 1 for each axis length n,
          fast on pocketfft, cuFFT and MLX.
    """
    return tuple(fft.next_fast_len(2 * n - 1, real=True) for n in shape)


def _centered_lags(xp: ModuleType, corr, shape: tuple):
    """Lags -(n - 1) to n - 1 per axis of a zero-padded circular correlation.

    Args:
        xp (ModuleType): corr's array library.
        corr (Any): Circular correlation, lag r at index r mod size.
        shape (tuple): Shape (ny, nx) of the correlated arrays.

    Returns:
        Any: shape (2 ny - 1, 2 nx - 1), zero lag at (ny - 1, nx - 1).
    """
    for axis, n in enumerate(shape):
        size = corr.shape[axis]
        negative = xp.moveaxis(xp.moveaxis(corr, axis, 0)[size - (n - 1) :], 0, axis)
        positive = xp.moveaxis(xp.moveaxis(corr, axis, 0)[:n], 0, axis)
        corr = xp.concatenate([negative, positive], axis=axis)
    return corr


def _correlation(dev: ModuleType, psi, phi):
    """Linear correlation sum of conj(psi(x)) phi(x + r) over x, every lag.

    Real inputs go through rfft2 and give a real correlation.
    """
    shape = _linear_fft_shape(psi.shape)
    options = _fft_options(dev)
    if flow.is_complex(psi) or flow.is_complex(phi):
        psi_k = dev.fft.fft2(psi, s=shape, **options)
        phi_k = psi_k if phi is psi else dev.fft.fft2(phi, s=shape, **options)
        corr = dev.fft.ifft2(dev.xp.conj(psi_k) * phi_k, **options)
    else:
        psi_k = dev.fft.rfft2(psi, s=shape, **options)
        phi_k = psi_k if phi is psi else dev.fft.rfft2(phi, s=shape, **options)
        corr = dev.fft.irfft2(dev.xp.conj(psi_k) * phi_k, s=shape, **options)
    return _centered_lags(dev.xp, corr, psi.shape)


def cross_correlate(psi, phi, d: float = 1):
    """Compute the correlation function of two fields.

    C(r) = integral of conj(psi(x)) phi(x + r) d^2x, the linear (zero
    padded) correlation sampled as d^2 times the sum over pixels.

    Args:
        psi (Any): First field to correlate, shape (ny, nx), numpy, cupy or MLX.
        phi (Any): Second field to correlate, same shape, on psi's device or the host.
        d (float, optional): Pixel size in m. Defaults to 1 (pixel units).

    Returns:
        Any: The correlation function, shape (2 ny - 1, 2 nx - 1), real if
          both fields are; the lag of index (i, j) is (j - nx + 1, i - ny + 1)
          * d in (x, y).

    Raises:
        ValueError: If psi and phi have different shapes.
    """
    dev, psi = _backend(psi)
    phi = _on(dev, phi)
    if tuple(psi.shape) != tuple(phi.shape):
        raise ValueError(f"shapes differ: {psi.shape} and {phi.shape}")
    return d**2 * _correlation(dev, psi, phi)


def auto_correlate(psi, d: float = 1):
    """Compute the auto-correlation function of a field.

    C(r) = integral of conj(psi(x)) psi(x + r) d^2x, as cross_correlate(psi,
    psi, d).

    Args:
        psi (Any): Field to correlate, shape (ny, nx), numpy, cupy or MLX.
        d (float, optional): Pixel size in m. Defaults to 1 (pixel units).

    Returns:
        Any: The auto-correlation function, shape (2 ny - 1, 2 nx - 1),
          zero lag at (ny - 1, nx - 1); real for a real field.
    """
    dev, psi = _backend(psi)
    return d**2 * _correlation(dev, psi, psi)


def bessel_reduce(k, corr, d: float):
    """Do a bessel function reduction on the correlation function.

    E(k) = k / (2 pi) * integral of Re C(r) J0(k r) d^2r, the azimuthal
    average of the 2D Fourier transform of C, times k. The sum runs in
    float64 (libphaseutils_cpu, CUDA) or float32 (Metal).

    Args:
        k (Any): wavenumbers values k, in rad/m.
        corr (Any): Correlation function, zero lag at index
          (shape[0] // 2, shape[1] // 2), as from auto_correlate.
        d (float): pixel size in m.

    Returns:
        Any: The reduced correlation function as a function of k, float64,
          of corr's library.

    Raises:
        ValueError: If corr is not 2D or d is not > 0, or, on a device, corr
          or its sums (wavenumbers times chunks of lags) have more than
          2**31 - 1 points.
    """
    dev, corr = _backend(corr)
    k = np.asarray(_host(k), dtype=np.float64)
    real = dev.xp.real(corr) if flow.is_complex(corr) else corr
    sums = flow.bessel_sum(real, d, k)
    return dev.from_host((sums * d**2 * k.reshape(-1) / (2 * np.pi)).reshape(k.shape))


def _velocity_correlation(u, d: float):
    """Mean of the auto-correlations of the two velocity components.

    Args:
        u (Any): Velocity field [vx, vy].
        d (float): Pixel size in m.

    Returns:
        Any: 0.5 * (C_vx + C_vy), as from auto_correlate.
    """
    return 0.5 * (auto_correlate(u[0], d) + auto_correlate(u[1], d))


def kinetic_spectrum(k, psi, d: float):
    """Compute the kinetic energy spectrum of a field using a bessel reduce.

    The velocity is weighted by the amplitude, ``sqrt(rho) v = |psi| grad(phase)``,
    as in helmholtz_decomp: E(k) is the bessel_reduce of 0.5 (C_vx + C_vy), the
    mean auto-correlation of its two components. See Bradley & Anderson,
    Phys. Rev. X 2, 041001 (2012), https://arxiv.org/abs/1204.1103.

    Args:
        k (Any): Wavenumber array.
        psi (Any): Complex field (numpy, cupy or MLX); cast to complex64.
        d (float): Pixel size in m.

    Returns:
        Any: the kinetic energy spectrum.

    Raises:
        TypeError: If psi is real: the density weights the velocity.
    """
    dev, psi = _backend(psi)
    if not flow.is_complex(psi):
        raise TypeError(
            "kinetic_spectrum needs the complex field: the density weights the velocity"
        )
    velo = flow.gradient(dev.cast(psi, np.complex64), d, weighted=True)
    return bessel_reduce(k, _velocity_correlation(velo, d), d)


def comp_incomp_spectrum(k, psi, d: float) -> tuple:
    """Compute the energy spectrum.

    Compute the compressible and incompressible energy spectrum of a field
    using a bessel reduce.

    Args:
        k (Any): Wavenumber array.
        psi (Any): Wavefunction to compute the spectrum.
        d (float): Pixel size in m.

    Returns:
        tuple: the incompressible and compressible energy spectrum.
    """
    _, u_i, u_c = helmholtz_decomp(psi, plot=False, dx=d)
    incomp = bessel_reduce(k, _velocity_correlation(u_i, d), d)
    comp = bessel_reduce(k, _velocity_correlation(u_c, d), d)
    return incomp, comp


def corr_reduce(k, r, u, d: float):
    """Compute the correlation spectrum of a velocity field.

    g(r) = sum over j of E(k_j) J0(k_j r), the inverse Hankel transform of
    the spectrum E = bessel_reduce(k, C) of the velocity correlation C on
    the k grid, normalised to its value at r[0]: for an isotropic C and a
    uniform grid reaching the spectrum's tail, g(r) = C(r) / C(r[0]).

    Args:
        k (Any): Wavenumber array, uniform.
        r (Any): Distances, in m.
        u (Any): Velocity field [vx, vy].
        d (float): Pixel size in m.

    Returns:
        Any: the correlation spectrum g, one value per r, float64, of u's
          library.
    """
    dev, u = _backend(u)
    k = np.asarray(_host(k), dtype=np.float64).reshape(-1)
    spectrum = _host(bessel_reduce(k, _velocity_correlation(u, d), d))
    r = np.asarray(_host(r), dtype=np.float64)
    out = special.j0(np.multiply.outer(r, k)) @ spectrum
    return dev.from_host(out / out.reshape(-1)[0])


def corr_spectra(k, r, psi, d: float, debug: bool = False) -> tuple:
    """Compute the incompressible and compressible correlation spectra.

    Args:
        k (Any): Wavenumber array.
        r (Any): Distances.
        psi (Any): Wavefunction to compute the spectra.
        d (float): Pixel size in m.
        debug (bool, optional): Plot the Helmholtz decomposition. Defaults to
          False.

    Returns:
        tuple: the incompressible and compressible correlation spectra, as
          from corr_reduce.
    """
    _, u_i, u_c = helmholtz_decomp(psi, plot=debug, dx=d)
    g_i = corr_reduce(k, r, u_i, d)
    g_c = corr_reduce(k, r, u_c, d)
    return g_i, g_c
