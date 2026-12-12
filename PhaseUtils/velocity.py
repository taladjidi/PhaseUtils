# -*- coding: utf-8 -*-
"""
Created on Wed Sep 14 20:45:44 2022

@author: Tangui Aladjidi
"""

import numba
import numpy as np
from scipy import fft, spatial, special

FFT_WORKERS = -1  # threads of scipy.fft: -1 uses every CPU core
# rad^2 per unit of dx^2, added to |k|^2: the k = 0 mode divides 0 by it, not by 0
K2_REGULARIZATION = 1e-15


def _radial_bins(shape: tuple, center: tuple) -> np.ndarray:
    """Rounded distance of every pixel to the center, flattened.

    Args:
        shape (tuple): Image shape (rows, columns).
        center (tuple): The [x, y] pixel coordinates of the center.

    Returns:
        np.ndarray: Distances rounded to the nearest integer (half to even),
          shape (rows * columns,).
    """
    y2 = (np.arange(shape[0]) - center[1]) ** 2
    x2 = (np.arange(shape[1]) - center[0]) ** 2
    r = np.sqrt(y2[:, None] + x2[None, :])
    return np.rint(r, out=r).astype(np.intp).ravel()


def az_avg(image: np.ndarray, center: tuple) -> np.ndarray:
    """Calculates the azimuthally averaged radial profile.

    Bin n holds the pixels whose distance to the center rounds to n.

    Args:
        image (np.ndarray): The 2D image
        center (tuple): The [x, y] pixel coordinates used as the center.

    Returns:
        np.ndarray: The radially averaged profile, one bin per pixel of
          radius up to the farthest pixel; an empty bin is 0.
    """
    bins = _radial_bins(image.shape, center)
    sums = np.bincount(bins, weights=image.ravel())
    counts = np.bincount(bins)
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)


def az_sum(image: np.ndarray, center: tuple) -> np.ndarray:
    """Calculates the azimuthally summed radial profile.

    Bin n holds the pixels whose distance to the center rounds to n, so the
    profile sums to image.sum().

    Args:
        image (np.ndarray): The 2D image
        center (tuple): The [x, y] pixel coordinates used as the center.

    Returns:
        np.ndarray: The radially summed profile, one bin per pixel of radius
          up to the farthest pixel.
    """
    return np.bincount(_radial_bins(image.shape, center), weights=image.ravel())


def velocity(phase: np.ndarray, dx: float = 1) -> np.ndarray:
    """Returns the velocity from the phase

    Args:
        phase (np.ndarray): The field phase
        dx (float, optional): the pixel size in m. Defaults to 1 (adimensional).

    Returns:
        np.ndarray: The velocity field [vx, vy]. Phase steps larger than
        pi per pixel alias (np.unwrap).
    """
    # 1D unwrap
    phase_unwrap = np.empty((2, phase.shape[0], phase.shape[1]), dtype=np.float32)
    phase_unwrap[0, :, :] = np.unwrap(phase, axis=1)
    phase_unwrap[1, :, :] = np.unwrap(phase, axis=0)
    # gradient reconstruction
    velo = np.empty((2, phase.shape[0], phase.shape[1]), dtype=np.float32)
    velo[0, :, :] = np.gradient(phase_unwrap[0, :, :], dx, axis=1)
    velo[1, :, :] = np.gradient(phase_unwrap[1, :, :], dx, axis=0)
    return velo


def helmholtz_decomp(field: np.ndarray, plot=False, dx: float = 1) -> tuple:
    """Decomposes a phase picture into compressible and incompressible velocities

    The velocity is weighted by the amplitude, |field| * grad(phase), and
    projected with periodic boundaries. The uniform flow (k = 0) is both
    divergence and curl free: it is put in v_inc.

    Args:
        field (np.ndarray): 2D array of the field
        plot (bool, optional): Final plots (needs matplotlib). Defaults to False.
        dx (float, optional): Spatial sampling size in m. Defaults to 1.
    Returns:
        tuple: (velo, v_inc, v_comp) a tuple containing the velocity field,
        the incompressible velocity and compressible velocity, in rad per unit
        of dx (rad/m for dx in m).
    """
    sy, sx = field.shape
    # meshgrid in k space
    kx = 2 * np.pi * fft.rfftfreq(sx, d=dx)
    ky = 2 * np.pi * fft.fftfreq(sy, d=dx)
    K = np.array(np.meshgrid(kx, ky))
    velo = np.abs(field) * velocity(np.angle(field), dx)
    V_k = fft.rfft2(velo, workers=FFT_WORKERS)

    # Helmholtz decomposition for the compressible part
    V_comp = -1j * np.sum(V_k * K, axis=0) / (np.sum(K**2, axis=0) + K2_REGULARIZATION)
    v_comp = fft.irfft2(1j * V_comp * K, s=(sy, sx), workers=FFT_WORKERS)

    # Helmholtz decomposition for the incompressible part
    v_inc = velo - v_comp
    if plot:
        _plot_helmholtz(velo, v_inc, v_comp)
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


def _squared_norm(u: np.ndarray) -> float:
    """Sum of |u|^2 over every element, accumulated in float64.

    Args:
        u (np.ndarray): Array of any shape.

    Returns:
        float: The sum.
    """
    return float(np.sum(np.abs(u) ** 2, dtype=np.float64))


def energy(ucomp: np.ndarray, uinc: np.ndarray) -> tuple[float, float]:
    """Computes the total energy contained in the given compressible
    and incompressible velocities

    The energy of u is sum_k |FFT(u)|^2 / (pixel count) over the full
    spectrum and both components, which is sum |u|^2 over the pixels by
    Parseval: it is computed in real space.

    Args:
        ucomp (np.ndarray): Compressible velocity field [vx, vy]
        uinc (np.ndarray): Incompressible velocity field [vx, vy]

    Returns:
        (Ucc, Uii): The total compressible and incompressible energies
    """
    return _squared_norm(ucomp), _squared_norm(uinc)


def _radial_power(u: np.ndarray) -> np.ndarray:
    """Power spectrum of a vector field summed over rings of |k|.

    Args:
        u (np.ndarray): Velocity field [vx, vy], shape (2, ny, nx).

    Returns:
        np.ndarray: sum of |FFT(u)|^2 / (ny * nx) over each ring, the ring n
          holding the modes whose distance to k = 0 rounds to n pixels of k.
    """
    u_k = fft.fftshift(fft.fft2(u, workers=FFT_WORKERS), axes=(-2, -1))
    power = np.sum(np.abs(u_k) ** 2, axis=0) / (u.shape[-2] * u.shape[-1])
    return az_sum(power, center=(power.shape[1] // 2, power.shape[0] // 2))


def energy_spectrum(ucomp: np.ndarray, uinc: np.ndarray) -> np.ndarray:
    """Computes the compressible and incompressible energy spectra
    using the Fourier transform of the velocity fields

    Each spectrum sums to the matching energy() (Parseval).

    Args:
        ucomp (np.ndarray): Compressible velocity field [vx, vy]
        uinc (np.ndarray): Incompressible velocity field [vx, vy]

    Returns:
        (Ucc, Uii) np.ndarray: The array containing the compressible / incompressible
        energies as a function of the wavevector k
    """
    return _radial_power(ucomp), _radial_power(uinc)


@numba.njit(
    numba.float32(numba.float32[:, :], numba.int64[:, :]),
    parallel=True,
    cache=True,
    boundscheck=False,
)
def _ck(vortices: np.ndarray, neighbors: np.ndarray) -> float:
    """Fraction of same-sign vortices among the k nearest neighbors.

    C_k is 0.5 for random signs and larger for clustering, as the C_B of White,
    Barenghi and Proukakis (arXiv:1204.1519); their distance cutoff is not
    applied.

    Args:
        vortices (np.ndarray): Vortices array (x, y, l)
        neighbors (np.ndarray): Array of neighbors up to the kth neighbor

    Returns:
        float: Correlation coefficient C_k
    """
    N = neighbors.shape[0]
    k = neighbors.shape[1]
    c = 0
    for i in numba.prange(N):
        for j in range(k):
            c += (vortices[i, 2] * vortices[neighbors[i, j], 2] > 0) / (k * N)
    return c


def ck(vortices: np.ndarray, k: int) -> float:
    """Compute the correlation function.

    C_k is the fraction of same-sign vortices among the k nearest neighbors
    (0.5 for random signs), the C_B of White, Barenghi and Proukakis
    (arXiv:1204.1519); their distance cutoff is not applied. The neighbors are
    found with a KDTree.

    Args:
        vortices (np.ndarray): Vortices array (x,y,l), must be float32 (the
          compiled signature)
        k (int): The kth neighbor up until which to compute the correlation

    Returns:
        float: C_k the correlation coefficient

    Raises:
        ValueError: If k is not in [1, len(vortices) - 1].
    """
    if not 1 <= k < len(vortices):
        raise ValueError(f"k = {k} needs 1 <= k < {len(vortices)} vortices")
    tree = spatial.KDTree(vortices[:, 0:2])
    neighbors = tree.query(vortices[:, 0:2], k=k + 1)[1]
    # remove 0th neighbor
    neighbors = neighbors[:, 1:]
    c = _ck(vortices, neighbors)
    return c


def drag_force(psi: np.ndarray, U: np.ndarray) -> tuple[float, float]:
    """Computes the drag force considering an obstacle map U(r)
    and an intensity map I(r)

    Args:
        psi (np.ndarray): Intensity map
        U (np.ndarray): Potential map

    Returns:
        fx, fy (float): The drag force in a.u
    """
    if U.dtype == np.complex64:
        U = np.real(U)
    gradx = np.gradient(U, axis=-1)
    grady = np.gradient(U, axis=-2)
    fx = np.sum(-gradx * psi, axis=(-2, -1))
    fy = np.sum(-grady * psi, axis=(-2, -1))
    if psi.ndim == 3:
        f = np.zeros((psi.shape[0], 2))
        f[:, 0] = fx
        f[:, 1] = fy
        return f
    return (fx, fy)


def _linear_fft_shape(shape: tuple) -> tuple:
    """FFT shape that holds every lag of a linear correlation, per axis.

    Args:
        shape (tuple): Shape of the correlated arrays.

    Returns:
        tuple: The fast FFT length at least 2 n - 1 for each axis length n.
    """
    return tuple(fft.next_fast_len(2 * n - 1) for n in shape)


def _centered_lags(corr: np.ndarray, shape: tuple) -> np.ndarray:
    """Lags -(n - 1) to n - 1 per axis of a zero-padded circular correlation.

    Args:
        corr (np.ndarray): Circular correlation, lag r at index r mod size.
        shape (tuple): Shape (ny, nx) of the correlated arrays.

    Returns:
        np.ndarray: shape (2 ny - 1, 2 nx - 1), zero lag at (ny - 1, nx - 1).
    """
    rows = np.arange(1 - shape[0], shape[0]) % corr.shape[0]
    cols = np.arange(1 - shape[1], shape[1]) % corr.shape[1]
    return corr[np.ix_(rows, cols)]


def cross_correlate(psi: np.ndarray, phi: np.ndarray, d: float = 1) -> np.ndarray:
    """Compute the correlation function of two fields.

    C(r) = integral of conj(psi(x)) phi(x + r) d^2x, the linear (zero
    padded) correlation sampled as d^2 times the sum over pixels.

    Args:
        psi (np.ndarray): First field to correlate, shape (ny, nx).
        phi (np.ndarray): Second field to correlate, same shape.
        d (float, optional): Pixel size in m. Defaults to 1 (pixel units).

    Returns:
        np.ndarray: The correlation function, shape (2 ny - 1, 2 nx - 1); the
          lag of index (i, j) is (j - nx + 1, i - ny + 1) * d in (x, y).

    Raises:
        ValueError: If psi and phi have different shapes.
    """
    if psi.shape != phi.shape:
        raise ValueError(f"shapes differ: {psi.shape} and {phi.shape}")
    shape = _linear_fft_shape(psi.shape)
    psi_k = fft.fft2(psi, s=shape, workers=FFT_WORKERS)
    phi_k = fft.fft2(phi, s=shape, workers=FFT_WORKERS)
    corr = fft.ifft2(np.conj(psi_k) * phi_k, workers=FFT_WORKERS)
    return d**2 * _centered_lags(corr, psi.shape)


def auto_correlate(psi: np.ndarray, d: float = 1) -> np.ndarray:
    """Compute the auto-correlation function of a field.

    C(r) = integral of conj(psi(x)) psi(x + r) d^2x, as cross_correlate(psi,
    psi, d).

    Args:
        psi (np.ndarray): Field to correlate, shape (ny, nx).
        d (float, optional): Pixel size in m. Defaults to 1 (pixel units).

    Returns:
        np.ndarray: The auto-correlation function, shape (2 ny - 1, 2 nx - 1),
          zero lag at (ny - 1, nx - 1).
    """
    psi_k = fft.fft2(psi, s=_linear_fft_shape(psi.shape), workers=FFT_WORKERS)
    corr = fft.ifft2(np.abs(psi_k) ** 2, workers=FFT_WORKERS)
    return d**2 * _centered_lags(corr, psi.shape)


def bessel_reduce(
    k: np.ndarray,
    corr: np.ndarray,
    d: float,
) -> np.ndarray:
    """Do a bessel function reduction on the correlation function.

    E(k) = k / (2 pi) * integral of C(r) J0(k r) d^2r, the azimuthal average
    of the 2D Fourier transform of C, times k.

    Args:
        k (np.ndarray): wavenumbers values k, in rad/m.
        corr (np.ndarray): Correlation function, zero lag at index
          (shape[0] // 2, shape[1] // 2), as from auto_correlate.
        d (float): pixel size in m.

    Returns:
        np.ndarray: The reduced correlation function as a function of k.
    """
    yp = (np.arange(corr.shape[0]) - corr.shape[0] // 2) * d
    xp = (np.arange(corr.shape[1]) - corr.shape[1] // 2) * d
    R = np.hypot(xp[None, :], yp[:, None])
    out = np.zeros(np.shape(k), dtype=np.float64)
    for i, ki in enumerate(k):
        sum_bessel = np.sum(corr * special.j0(ki * R))
        out[i] = np.real(sum_bessel) * d**2 * ki / (2 * np.pi)
    return out


def _velocity_correlation(u: np.ndarray, d: float) -> np.ndarray:
    """Mean of the auto-correlations of the two velocity components.

    Args:
        u (np.ndarray): Velocity field [vx, vy].
        d (float): Pixel size in m.

    Returns:
        np.ndarray: 0.5 * (C_vx + C_vy), as from auto_correlate.
    """
    return 0.5 * (auto_correlate(u[0], d) + auto_correlate(u[1], d))


def kinetic_spectrum(k: np.ndarray, phase: np.ndarray, d: float) -> np.ndarray:
    """Compute the kinetic energy spectrum of a field using a bessel reduce.

    Args:
        k (np.ndarray): Wavenumber array.
        phase (np.ndarray): Phase of the field.
        d (float): Pixel size in m.

    Returns:
        np.ndarray: the kinetic energy spectrum.
    """
    return bessel_reduce(k, _velocity_correlation(velocity(phase, d), d), d)


def comp_incomp_spectrum(
    k: np.ndarray, psi: np.ndarray, d: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the energy spectrum.

    Compute the compressible and incompressible energy spectrum of a field
    using a bessel reduce.

    Args:
        k (np.ndarray): Wavenumber array.
        psi (np.ndarray): Wavefunction to compute the spectrum.
        d (float): Pixel size in m.

    Returns:
        np.ndarray: the incompressible and compressible energy spectrum.
    """
    _, u_i, u_c = helmholtz_decomp(psi, plot=False, dx=d)
    incomp = bessel_reduce(k, _velocity_correlation(u_i, d), d)
    comp = bessel_reduce(k, _velocity_correlation(u_c, d), d)
    return incomp, comp


def corr_reduce(k: np.ndarray, r: np.ndarray, u: np.ndarray, d: float) -> np.ndarray:
    """Compute the correlation spectrum of a velocity field.

    Compute the correlation spectrum of a velocity field using a bessel
    reduce, normalised to its value at r[0].

    Args:
        k (np.ndarray): Wavenumber array.
        r (np.ndarray): Distances, same size as k.
        u (np.ndarray): Velocity field [vx, vy].
        d (float): Pixel size in m.

    Returns:
        np.ndarray: the correlation spectrum.
    """
    spectrum = bessel_reduce(k, _velocity_correlation(u, d), d)
    out = np.zeros_like(k)
    for i in range(k.size):
        out[i] = np.real(np.sum(spectrum * special.j0(k[i] * r)))
    out = out / out[0]
    return out


def corr_spectra(
    k: np.ndarray,
    r: np.ndarray,
    psi: np.ndarray,
    d: float,
    debug: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the incompressible and compressible correlation spectra.

    Args:
        k (np.ndarray): Wavenumber array.
        r (np.ndarray): Distances, same size as k.
        psi (np.ndarray): Wavefunction to compute the spectra.
        d (float): Pixel size in m.
        debug (bool, optional): Plot the Helmholtz decomposition. Defaults to
          False.

    Returns:
        tuple[np.ndarray, np.ndarray]: the incompressible and compressible
          correlation spectra, as from corr_reduce.
    """
    _, u_i, u_c = helmholtz_decomp(psi, plot=debug, dx=d)
    g_i = corr_reduce(k, r, u_i, d)
    g_c = corr_reduce(k, r, u_c, d)
    return g_i, g_c
