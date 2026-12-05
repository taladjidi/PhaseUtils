# -*- coding: utf-8 -*-
"""
Created on Wed Sep 14 20:45:44 2022

@author: Tangui Aladjidi
"""

from scipy import spatial
from numba import cuda
import numba
import matplotlib.pyplot as plt
import math
import numpy as np
import pyfftw
import pickle
import networkx as nx
import multiprocessing
from matplotlib import colors
from scipy import spatial, special

# cupy available logic
try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
if CUPY_AVAILABLE:
    from numba import cuda
    import cupyx.scipy.ndimage as ndimage_cp

pyfftw.config.NUM_THREADS = multiprocessing.cpu_count()
pyfftw.config.PLANNER_EFFORT = "FFTW_ESTIMATE"
pyfftw.interfaces.cache.enable()

# try to load previous fftw wisdom
try:
    with open("fft.wisdom", "rb") as file:
        wisdom = pickle.load(file)
        pyfftw.import_wisdom(wisdom)
except FileNotFoundError:
    print("No FFT wisdom found, starting over ...")

if CUPY_AVAILABLE:
    import cupyx

    def az_avg_cp(image: cp.ndarray, center: tuple) -> cp.ndarray:
        """Calculates the azimuthally averaged radial profile.

        Args:
            image (cp.ndarray): The 2D image
            center (tuple): The [x,y] pixel coordinates used as the center.
            Defaults to None,
            which then uses the center of the image (including fractional pixels).

        Returns:
            cp.ndarray: prof the radially averaged profile
        """
        sx, sy = image.shape
        X, Y = cp.ogrid[0:sx, 0:sy]
        r = cp.hypot(X - center[1], Y - center[0])
        rbin = cp.round(r).astype(np.uint64)
        radial_mean = ndimage_cp.mean(
            image, labels=rbin, index=cp.arange(0, r.max() + 1)
        )
        return radial_mean

    @cuda.jit(fastmath=True)
    def phase_sum_cp(velo: cp.ndarray, cont: cp.ndarray, r: int) -> None:
        """Computes the phase gradient winding in place with a plaquette radius r

        Args:
            velo (cp.ndarray): Velocity array induced from the phase.
            velo[0, :, :] is d/dy phi (derivative along rows).
            cont (cp.ndarray): output array
            r (int): Radius of the plaquette circulation computation
        Returns:
            None
        """
        i, j = numba.cuda.grid(2)
        if i < velo.shape[1] and j < velo.shape[2]:
            # center of the plaquette
            ii = (i + r // 2) % velo.shape[-2]
            jj = (j + r // 2) % velo.shape[-1]
            for k in range(0, r + 1):
                cont[ii, jj] += velo[0, i, (j + k) % velo.shape[-1]]
                cont[ii, jj] -= velo[
                    0, (i + r) % velo.shape[-2], (j + k) % velo.shape[-1]
                ]
                cont[ii, jj] += velo[
                    1, (i + k) % velo.shape[-2], (j + r) % velo.shape[-1]
                ]
                cont[ii, jj] -= velo[1, (i + k) % velo.shape[-2], j]

    def velocity_cp(phase: cp.ndarray, dx: float = 1) -> cp.ndarray:
        """Returns the velocity from the phase

        Args:
            phase (np.ndarray): The field phase
            dx (float, optional): the pixel size in m. Defaults to 1 (adimensional).

        Returns:
            np.ndarray: The velocity field [vx, vy]
        """
        # 1D unwrap
        phase_unwrap = cp.empty((2, phase.shape[0], phase.shape[1]), dtype=np.float32)
        phase_unwrap[0, :, :] = cp.unwrap(phase, axis=1)
        phase_unwrap[1, :, :] = cp.unwrap(phase, axis=0)
        # gradient reconstruction
        velo = cp.empty((2, phase.shape[0], phase.shape[1]), dtype=np.float32)
        velo[0, :, :] = cp.gradient(phase_unwrap[0, :, :], dx, axis=1)
        velo[1, :, :] = cp.gradient(phase_unwrap[1, :, :], dx, axis=0)
        return velo

    def velocity_fft_cp(field: cp.ndarray, dx: float = 1) -> cp.ndarray:
        """Compute velocity from the field.

        Args:
            field (cp.ndarray): The field to compute the velocity
            dx (float, optional): pixel size in m. Defaults to 1.

        Returns:
            cp.ndarray: the velocity field [vx, vy], in rad per unit of dx
            (rad/m for dx in m)
        """
        rho = field.real * field.real + field.imag * field.imag
        # prepare K matrix
        kx = 2 * np.pi * cp.fft.fftfreq(field.shape[-1], dx)
        ky = 2 * np.pi * cp.fft.fftfreq(field.shape[-2], dx)
        K = cp.array(cp.meshgrid(kx, ky))
        K = cp.array(cp.meshgrid(kx, ky))
        # gradient reconstruction
        velo = cp.fft.ifft2(1j * K * cp.fft.fft2(field))
        velo[0, :, :] = cp.imag(cp.conj(field) * velo[0, :, :]) / rho
        velo[1, :, :] = cp.imag(cp.conj(field) * velo[1, :, :]) / rho
        velo[~cp.isfinite(velo)] = 0
        velo = velo.astype(np.float32)
        return velo

    def helmholtz_decomp_cp(
        field: np.ndarray, plot: bool = False, dx: float = 1, regularize: bool = True
    ) -> tuple:
        """Decomposes a phase picture into compressible and incompressible velocities

        Args:
            field (np.ndarray): 2D array of the field
            plot (bool, optional): Final plots. Defaults to True.
            dx (float, optional): Spatial sampling size in m. Defaults to 1.
            regularize (bool, optional): Whether to multiply speed by the amplitude or not.
        Returns:
            tuple: (velo, v_inc, v_comp) a tuple containing the velocity field,
            the incompressible velocity and compressible velocity, in rad per
            unit of dx (rad/m for dx in m).
        """
        sy, sx = field.shape
        # meshgrid in k space
        kx = 2 * np.pi * cp.fft.rfftfreq(sx, d=dx)
        ky = 2 * np.pi * cp.fft.fftfreq(sy, d=dx)
        K = cp.array(cp.meshgrid(kx, ky))
        if regularize:
            velo = cp.abs(field) * velocity_fft_cp(field, dx)
        else:
            velo = velocity_fft_cp(field, dx)
        v_tot = cp.hypot(velo[0], velo[1])
        V_k = cp.fft.rfft2(velo)
        # Helmohltz decomposition fot the compressible part
        V_comp = -1j * cp.sum(V_k * K, axis=0) / ((cp.sum(K**2, axis=0)) + 1e-15)
        v_comp = cp.fft.irfft2(1j * V_comp * K)
        # Helmohltz decomposition fot the incompressible part
        v_inc = velo - v_comp
        if plot:
            flow_inc = cp.hypot(v_inc[0], v_inc[1])
            flow_comp = cp.hypot(v_comp[0], v_comp[1])
            YY, XX = np.indices(flow_comp.shape)
            fig, ax = plt.subplots(2, 2, figsize=[12, 9])
            im0 = ax[0, 0].imshow(v_tot.get())
            ax[0, 0].set_title(r"$|v^{tot}|$")
            ax[0, 0].set_xlabel("x")
            ax[0, 0].set_ylabel("y")
            fig.colorbar(im0, ax=ax[0, 0])

            im1 = ax[0, 1].imshow(flow_inc.get())
            ax[0, 1].set_title(r"$|v^{inc}|$")
            ax[0, 1].set_xlabel("x")
            ax[0, 1].set_ylabel("y")
            fig.colorbar(im1, ax=ax[0, 1])

            im2 = ax[1, 0].imshow(flow_comp.get())
            ax[1, 0].streamplot(
                XX,
                YY,
                v_comp[0].get(),
                v_comp[1].get(),
                density=2.5,
                color="white",
                linewidth=1,
            )
            ax[1, 0].set_title(r"$|v^{comp}|$")
            ax[1, 0].set_xlabel("x")
            ax[1, 0].set_ylabel("y")
            fig.colorbar(im2, ax=ax[1, 0])

            # flows are calculated by streamplot
            im3 = ax[1, 1].imshow(flow_inc.get(), cmap="viridis")
            ax[1, 1].streamplot(
                XX,
                YY,
                v_inc[0].get(),
                v_inc[1].get(),
                density=2.5,
                color="white",
                linewidth=1,
            )
            ax[1, 1].set_title(r"$v^{inc}$")
            ax[1, 1].set_xlabel("x")
            ax[1, 1].set_ylabel("y")
            fig.colorbar(im3, ax=ax[1, 1], label=r"$|v^{inc}|$")
            plt.show()
        return velo, v_inc, v_comp

    def energy_cp(ucomp: cp.ndarray, uinc: cp.ndarray) -> tuple:
        """Computes the total energy contained in the given compressible
        and incompressible velocities

        Args:
            ucomp (np.ndarray): Compressible velocity field
            uinc (np.ndarray): Incompressible velocity field

        Returns:
            (Ucc, Uii): The total compressible and incompressible energies
        """
        # compressible
        Uc = cp.abs(cp.fft.rfft2(ucomp)) ** 2
        Ucc = cp.sum(Uc)

        # incompressible
        Ui = cp.abs(cp.fft.rfft2(uinc)) ** 2
        Uii = cp.sum(Ui)

        return Ucc, Uii

    def energy_spectrum_cp(ucomp: cp.ndarray, uinc: cp.ndarray) -> cp.ndarray:
        """Computes the compressible and incompressible energy spectra
        using the Fourier transform of the velocity fields

        Args:
            ucomp (cp.ndarray): Compressible velocity field
            uinc (cp.ndarray): Incompressible velocity field

        Returns:
            (Ucc, Uii) cp.ndarray: The array containing the compressible / incompressible
            energies as a function of the wavevector k
        """

        # compressible
        Uc = cp.fft.fftshift(cp.fft.fft2(ucomp))
        Uc = Uc.real * Uc.real + Uc.imag * Uc.imag
        Uc = Uc.sum(axis=0)
        Ucc = az_avg_cp(Uc, center=(Uc.shape[1] // 2, Uc.shape[0] // 2))

        # incompressible
        Ui = cp.fft.fftshift(cp.fft.fft2(uinc))
        Ui = Ui.real * Ui.real + Ui.imag * Ui.imag
        Ui = Ui.sum(axis=0)
        Uii = az_avg_cp(Ui, center=(Ui.shape[1] // 2, Ui.shape[0] // 2))

        return Ucc, Uii

    def vortex_detection_cp(
        phase: cp.ndarray, plot: bool = False, r: int = 1
    ) -> cp.ndarray:
        """Detects the vortex positions using circulation calculation

        Args:
            phase (np.ndarray): Phase field.
            plot (bool, optional): Whether to plot the result or not. Defaults to True.
            r (int or list, optionnal): Radius of the plaquette. Defaults to 1.
            If the radius is a list, will compute the winding for each radius and then
            compare the results for each radius by taking the logical AND between the
            vortices found at each radius.

        Returns:
            np.ndarray: A list of the vortices position and charge
        """
        velo = velocity_cp(phase)
        if isinstance(r, int):
            if r > 1:
                windings = cp.zeros(
                    (r, phase.shape[-2], phase.shape[-1]), dtype=np.float32
                )
            else:
                windings = cp.zeros_like(velo[0], dtype=np.float32)
        elif isinstance(r, list):
            windings = cp.zeros(
                (len(r), phase.shape[-2], phase.shape[-1]), dtype=np.float32
            )
        else:
            windings = cp.zeros_like(velo[0], dtype=np.float32)
        tpb = 32
        bpgx = math.ceil(phase.shape[0] / tpb)
        bpgy = math.ceil(phase.shape[1] / tpb)
        if isinstance(r, int):
            if r > 1:
                for ir in range(r):
                    phase_sum_cp[(bpgx, bpgy), (tpb, tpb)](
                        velo, windings[ir, :, :], ir + 1
                    )
                cond_plus = windings > 2 * np.pi
                cond_plus = cond_plus.all(axis=0)
                cond_minus = windings < -2 * np.pi
                cond_minus = cond_minus.all(axis=0)
            else:
                phase_sum_cp[(bpgx, bpgy), (tpb, tpb)](velo, windings, r)
                cond_plus = windings > 2 * np.pi
                cond_minus = windings < -2 * np.pi

        elif isinstance(r, list):
            for ir, rr in enumerate(r):
                phase_sum_cp[(bpgx, bpgy), (tpb, tpb)](velo, windings[ir, :, :], rr)
            cond_plus = windings > 2 * np.pi
            cond_plus = cond_plus.all(axis=0)
            cond_minus = windings < -2 * np.pi
            cond_minus = cond_minus.all(axis=0)

        else:
            phase_sum_cp[(bpgx, bpgy), (tpb, tpb)](velo, windings, r)
            cond_plus = windings > 2 * np.pi
            cond_minus = windings < -2 * np.pi
        plus_y, plus_x = cp.where(cond_plus)
        minus_y, minus_x = cp.where(cond_minus)
        vortices = cp.zeros((len(plus_x) + len(minus_x), 3), dtype=np.float32)
        vortices[0 : len(plus_x), 0] = plus_x
        vortices[0 : len(plus_x), 1] = plus_y
        vortices[0 : len(plus_x), 2] = 1
        vortices[len(plus_x) :, 0] = minus_x
        vortices[len(plus_x) :, 1] = minus_y
        vortices[len(plus_x) :, 2] = -1
        if plot:
            if windings.ndim == 3:
                windings = windings.mean(axis=0)
            fig, ax = plt.subplots(1, 2, figsize=[8, 4])
            im0 = ax[0].imshow(phase.get(), cmap="twilight_shifted")
            im1 = ax[1].imshow(
                windings.get(), cmap="seismic", norm=colors.CenteredNorm(vcenter=0)
            )
            ax[0].scatter(
                vortices[:, 0].get(),
                vortices[:, 1].get(),
                c=vortices[:, 2].get(),
                cmap="bwr",
            )
            fig.colorbar(im0, ax=ax[0], shrink=0.5, label="Vorticity")
            fig.colorbar(im1, ax=ax[1], shrink=0.5, label="Winding")
            plt.show()
        return vortices

    @cuda.jit(cache=True, fastmath=True)
    def _distance_matrix(dist: cp.ndarray, x: cp.ndarray, y: cp.ndarray) -> None:
        """Compute distance matrix using CUDA

        Args:
            x (cp.ndarray): Nd array of points
            y (cp.ndarray): Nd array of points
        """
        i, j = numba.cuda.grid(2)
        if i < x.shape[0] and j < y.shape[0]:
            if j >= i:
                dist[i, j] += math.sqrt(
                    (x[i, 0] - y[j, 0]) ** 2 + (x[i, 1] - y[j, 1]) ** 2
                )
                dist[j, i] = dist[i, j]

    @cuda.jit(cache=True, fastmath=True)
    def _build_condition(
        condition: cp.ndarray, dist: cp.ndarray, bins: cp.ndarray
    ) -> None:
        """Constructs the array that represents the vortices pair i, j to consider
        in the bin k.

        Args:
            condition (cp.ndarray): Boolean array of shape (k, i, j) where k is an index
            running in the number of bins, i and j in the number of vortices.
            dist (cp.ndarray): Distance matrix where D_ij is the distance between the
            vortex i and j.
            bins (cp.ndarray): The disk shells of radius r and width d within which we
            compute the correlations between a vortex and all vortices lying in a bin.
        """
        i, j, k = numba.cuda.grid(3)
        if i < condition.shape[0] and j < condition.shape[1] and k < len(bins):
            condition[k - 1, i, j] = dist[i, j] > bins[k - 1]
            condition[k - 1, i, j] &= dist[i, j] < bins[k]

    @cuda.jit(cache=True, fastmath=True)
    def _correlate(
        corr: cp.ndarray, vortices: cp.ndarray, bins: cp.ndarray, condition: cp.ndarray
    ) -> None:
        """Compute the actual correlation function

        Args:
            corr (cp.ndarray): Output array
            vortices (cp.ndarray): Vortices array where v_i = (x, y, l)
            bins (cp.ndarray): Disk shells in which to consider vortices for the correlation
            calculation
            condition (cp.ndarray): Which vortices to consider
        """
        d = bins[1] - bins[0]
        i, j, k = numba.cuda.grid(3)
        if i < condition.shape[0] and j < condition.shape[1] and k < len(bins):
            if condition[k - 1, i, j]:
                r = abs(bins[k] - d / 2)
                corr[k - 1] += (
                    1
                    / (2 * np.pi * r * d * vortices.shape[0])
                    * vortices[i, 2]
                    * vortices[j, 2]
                )

    def pair_correlations_cp(vortices: cp.ndarray, bins: cp.ndarray) -> cp.ndarray:
        """Computes the pair correlation function for a given vortex array.
        See PHYSICAL REVIEW E 95, 052144 (2017) eq.12

        Args:
            vortices (np.ndarray): Vortices array
            bins (np.ndarray): bins of distance in which to compute the
            correlation function

        Returns:
            np.ndarray: The correlation function of length len(bins)
        """
        corr = cp.zeros(len(bins) - 1)
        # compute distance matrix of vortices
        dist_matrix = cp.zeros((vortices.shape[0], vortices.shape[0]), dtype=np.float32)
        tpb = 32
        bpgx = math.ceil(dist_matrix.shape[0] / tpb)
        bpgy = math.ceil(dist_matrix.shape[1] / tpb)
        _distance_matrix[(bpgx, bpgy), (tpb, tpb)](
            dist_matrix, vortices[:, 0:2], vortices[:, 0:2]
        )
        condition = cp.zeros(
            (len(bins), dist_matrix.shape[0], dist_matrix.shape[1]), dtype=np.bool8
        )
        tpb = 16
        tpbz = 4
        bpgx = math.ceil(dist_matrix.shape[0] / tpb)
        bpgy = math.ceil(dist_matrix.shape[1] / tpb)
        bpgz = math.ceil(len(bins / tpb))
        _build_condition[(bpgx, bpgy, bpgz), (tpb, tpb, tpbz)](
            condition, dist_matrix, bins
        )
        _correlate[(bpgx, bpgy, bpgz), (tpb, tpb, tpbz)](
            corr, vortices, bins, condition
        )
        return corr

    def drag_force_cp(psi: cp.ndarray, U: cp.ndarray) -> np.ndarray:
        """Computes the drag force considering an obstacle map U(r)
        and an intensity map I(r)

        Args:
            psi (cp.ndarray): Intensity map
            U (cp.ndarray): Potential map

        Returns:
            fx, fy (np.ndarray): The drag force in a.u
        """
        if U.dtype == np.complex64:
            U = cp.real(U)
        gradx = cp.gradient(U, axis=-1)
        grady = cp.gradient(U, axis=-2)
        fx = cp.sum(-gradx * psi, axis=(-2, -1))
        fy = cp.sum(-grady * psi, axis=(-2, -1))
        if psi.ndim == 3:
            f = np.zeros((psi.shape[0], 2))
            f[:, 0] = fx.get()
            f[:, 1] = fy.get()
            return f
        else:
            return np.array([fx.get(), fy.get()])


@numba.njit(parallel=True, cache=True, fastmath=True, boundscheck=False)
def az_avg(image: np.ndarray, center: tuple) -> np.ndarray:
    """Calculates the azimuthally averaged radial profile.

    Args:
        image (np.ndarray): The 2D image
        center (tuple): The [x,y] pixel coordinates used as the center. Defaults to None,
        which then uses the center of the image (including fractional pixels).

    Returns:
        np.ndarray: prof the radially averaged profile
    """
    # Calculate the indices from the image
    max_r = max(
        [
            np.hypot(center[0], center[1]),
            np.hypot(center[0] - image.shape[1], center[1]),
            np.hypot(center[0] - image.shape[1], center[1] - image.shape[0]),
            np.hypot(center[0], center[1] - image.shape[0]),
        ]
    )
    r = np.arange(1, int(max_r) + 1, 1)
    prof = np.zeros_like(r, dtype=np.float64)
    prof_counts = np.zeros_like(r, dtype=np.uint64)
    for i in numba.prange(image.shape[0]):
        for j in range(image.shape[1]):
            dist = round(np.hypot(i - center[1], j - center[0]))
            prof[dist] += image[i, j]
            prof_counts[dist] += 1
    prof /= prof_counts
    return prof


@numba.njit(parallel=True, cache=True, fastmath=True, boundscheck=False)
def az_sum(image: np.ndarray, center: tuple) -> np.ndarray:
    """Calculates the azimuthally sum radial profile.

    Args:
        image (np.ndarray): The 2D image
        center (tuple): The [x,y] pixel coordinates used as the center. Defaults to None,
        which then uses the center of the image (including fractional pixels).

    Returns:
        np.ndarray: prof the radially averaged profile
    """
    # Calculate the indices from the image
    max_r = max(
        [
            np.hypot(center[0], center[1]),
            np.hypot(center[0] - image.shape[1], center[1]),
            np.hypot(center[0] - image.shape[1], center[1] - image.shape[0]),
            np.hypot(center[0], center[1] - image.shape[0]),
        ]
    )
    r = np.arange(1, int(max_r) + 1, 1)
    prof = np.zeros_like(r, dtype=np.float64)
    prof_counts = np.zeros_like(r, dtype=np.uint64)
    for i in numba.prange(image.shape[0]):
        for j in range(image.shape[1]):
            dist = round(np.hypot(i - center[1], j - center[0]))
            prof[dist] += image[i, j]
            prof_counts[dist] += 1
    # prof /= prof_counts
    return prof


@numba.njit(
    numba.float32[:, :](numba.float32[:, :, :], numba.int64),
    fastmath=True,
    cache=True,
    parallel=True,
    boundscheck=False,
)
def phase_sum(velo: np.ndarray, r: int = 1) -> np.ndarray:
    """Computes the phase gradient winding with a plaquette radius r

    Args:
        velo (np.ndarray): Velocity array induced from the phase.
        velo[0, :, :] is d/dy phi (derivative along rows).
        r (int): Radius of the plaquette circulation computation
    Returns:
        cont (np.ndarray): output array containing the winding computation
    """
    cont = np.zeros((velo.shape[1], velo.shape[2]), dtype=np.float32)
    for i in numba.prange(velo.shape[1]):
        for j in range(velo.shape[2]):
            # center of the plaquette
            ii = (i + r // 2) % velo.shape[-2]
            jj = (j + r // 2) % velo.shape[-1]
            for k in range(0, r + 1):
                cont[ii, jj] += velo[0, i, (j + k) % velo.shape[-1]]
                cont[ii, jj] -= velo[
                    0, (i + r) % velo.shape[-2], (j + k) % velo.shape[-1]
                ]
                cont[ii, jj] += velo[
                    1, (i + k) % velo.shape[-2], (j + r) % velo.shape[-1]
                ]
                cont[ii, jj] -= velo[1, (i + k) % velo.shape[-2], j]
    return cont


def velocity(phase: np.ndarray, dx: float = 1) -> np.ndarray:
    """Returns the velocity from the phase

    Args:
        phase (np.ndarray): The field phase
        dx (float, optional): the pixel size in m. Defaults to 1 (adimensional).

    Returns:
        np.ndarray: The velocity field [vx, vy]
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


def velocity_fft(phase: np.ndarray, dx: float = 1) -> np.ndarray:
    """Returns the velocity from the phase using an fft to compute
    the gradient

    Args:
        phase (np.ndarray): The field phase
        dx (float, optional): the pixel size in m. Defaults to 1 (adimensional).

    Returns:
        np.ndarray: The velocity field [vx, vy]
    """
    # 1D unwrap
    phase_unwrap = np.empty((2, phase.shape[-2], phase.shape[-1]), dtype=np.float32)
    phase_unwrap[0, :, :] = np.unwrap(phase, axis=-1)
    phase_unwrap[1, :, :] = np.unwrap(phase, axis=-2)
    # prepare K matrix
    kx = np.fft.fftfreq(phase.shape[-1], dx)
    ky = np.fft.fftfreq(phase.shape[-2], dx)
    Kx, Ky = np.meshgrid(kx, ky)
    # gradient reconstruction
    velo = np.empty((2, phase.shape[-2], phase.shape[-1]), dtype=np.float32)
    velo[0, :, :] = np.fft.ifft2(Kx * np.fft.fft2(phase_unwrap[0, :, :]))
    velo[1, :, :] = np.fft.ifft2(Ky * np.fft.fft2(phase_unwrap[1, :, :]))
    return velo


def helmholtz_decomp(field: np.ndarray, plot=False, dx: float = 1) -> tuple:
    """Decomposes a phase picture into compressible and incompressible velocities

    Args:
        field (np.ndarray): 2D array of the field
        plot (bool, optional): Final plots. Defaults to True.
        dx (float, optional): Spatial sampling size in m. Defaults to 1.
    Returns:
        tuple: (velo, v_inc, v_comp) a tuple containing the velocity field,
        the incompressible velocity and compressible velocity, in rad per unit
        of dx (rad/m for dx in m).
    """
    sy, sx = field.shape
    # meshgrid in k space
    kx = 2 * np.pi * np.fft.rfftfreq(sx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(sy, d=dx)
    K = np.array(np.meshgrid(kx, ky))
    phase = np.angle(field)
    velo = np.abs(field) * velocity(phase, dx)

    v_tot = np.hypot(velo[0], velo[1])
    V_k = pyfftw.interfaces.numpy_fft.rfft2(velo)

    # Helmholtz decomposition fot the compressible part
    V_comp = -1j * np.sum(V_k * K, axis=0) / ((np.sum(K**2, axis=0)) + 1e-15)
    v_comp = pyfftw.interfaces.numpy_fft.irfft2(1j * V_comp * K)

    # Helmholtz decomposition fot the incompressible part
    v_inc = velo - v_comp
    # save FFT wisdom
    with open("fft.wisdom", "wb") as file:
        wisdom = pyfftw.export_wisdom()
        pickle.dump(wisdom, file)
    if plot:
        flow = np.hypot(v_inc[0], v_inc[1])
        YY, XX = np.indices(flow.shape)
        fig, ax = plt.subplots(2, 2, figsize=[12, 9])
        im0 = ax[0, 0].imshow(v_tot)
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

    return velo, v_inc, v_comp


def energy(ucomp: np.ndarray, uinc: np.ndarray) -> tuple:
    """Computes the total energy contained in the given compressible
    and incompressible velocities

    Args:
        ucomp (np.ndarray): Compressible velocity field
        uinc (np.ndarray): Incompressible velocity field

    Returns:
        (Ucc, Uii): The total compressible and incompressible energies
    """
    # compressible
    Uc = np.abs(pyfftw.interfaces.numpy_fft.rfft2(ucomp)) ** 2
    Ucc = np.sum(Uc)

    # incompressible
    Ui = np.abs(pyfftw.interfaces.numpy_fft.rfft2(uinc)) ** 2
    Uii = np.sum(Ui)

    return Ucc, Uii


def energy_spectrum(ucomp: np.ndarray, uinc: np.ndarray) -> np.ndarray:
    """Computes the compressible and incompressible energy spectra
    using the Fourier transform of the velocity fields

    Args:
        ucomp (np.ndarray): Compressible velocity field
        uinc (np.ndarray): Incompressible velocity field

    Returns:
        (Ucc, Uii) np.ndarray: The array containing the compressible / incompressible
        energies as a function of the wavevector k
    """

    # compressible
    Uc = np.fft.fftshift(np.fft.fft2(ucomp))
    Uc = Uc.real * Uc.real + Uc.imag * Uc.imag
    Uc = Uc.sum(axis=0)
    Ucc = az_sum(Uc, center=(Uc.shape[1] // 2, Uc.shape[0] // 2))

    # incompressible
    Ui = np.fft.fftshift(np.fft.fft2(uinc))
    Ui = Ui.real * Ui.real + Ui.imag * Ui.imag
    Ui = Ui.sum(axis=0)
    Uii = az_sum(Ui, center=(Ui.shape[1] // 2, Ui.shape[0] // 2))

    return Ucc, Uii


def vortex_detection(phase: np.ndarray, plot: bool = False, r: int = 1) -> np.ndarray:
    """Detects the vortex positions using circulation calculation

    Args:
        phase (np.ndarray): Phase field.
        plot (bool, optional): Whether to plot the result or not. Defaults to True.

    Returns:
        np.ndarray: A list of the vortices position and charge
    """
    velo = velocity(phase)
    if r == 1:
        windings = phase_sum(velo, r)
        cond_plus = windings > 2 * np.pi
        cond_minus = windings < -2 * np.pi
    else:
        windings = np.zeros((r, phase.shape[0], phase.shape[1]), dtype=np.float32)
        for ir in range(r):
            windings[ir, :, :] = phase_sum(velo, ir + 1)
        cond_plus = windings > 2 * np.pi
        cond_plus = cond_plus.all(axis=0)
        cond_minus = windings < -2 * np.pi
        cond_minus = cond_minus.all(axis=0)
    plus_y, plus_x = np.where(cond_plus)
    minus_y, minus_x = np.where(cond_minus)
    vortices = np.zeros((len(plus_x) + len(minus_x), 3), dtype=np.float32)
    vortices[0 : len(plus_x), 0] = plus_x
    vortices[0 : len(plus_x), 1] = plus_y
    vortices[0 : len(plus_x), 2] = 1
    vortices[len(plus_x) :, 0] = minus_x
    vortices[len(plus_x) :, 1] = minus_y
    vortices[len(plus_x) :, 2] = -1
    if plot:
        if windings.ndim == 3:
            windings = windings.mean(axis=0)
        fig, ax = plt.subplots(1, 2, figsize=[8, 4])
        im0 = ax[0].imshow(phase, cmap="twilight_shifted")
        im1 = ax[1].imshow(
            windings, cmap="seismic", norm=colors.CenteredNorm(vcenter=0)
        )
        ax[0].scatter(vortices[:, 0], vortices[:, 1], c=vortices[:, 2], cmap="bwr")
        fig.colorbar(im0, ax=ax[0], shrink=0.5, label="Vorticity")
        fig.colorbar(im1, ax=ax[1], shrink=0.5, label="Winding")
        plt.show()
    return vortices


def _pair_distances(positions: np.ndarray) -> np.ndarray:
    """Compute the distance between every pair of vortices.

    Args:
        positions (np.ndarray): Vortex positions, shape (n, 2).

    Returns:
        np.ndarray: Distances, shape (n, n), infinite on the diagonal.
    """
    # shortcut: dense pair distances, O(n^2) memory; use a KD-tree with an explicit tie rule above ~10^4 vortices
    dist = np.hypot(
        positions[:, None, 0] - positions[None, :, 0],
        positions[:, None, 1] - positions[None, :, 1],
    ).astype(np.float64)
    np.fill_diagonal(dist, np.inf)
    return dist


def _mutual_opposite_pairs(dist: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """Find the opposite-sign vortices that are mutual nearest neighbors.

    Equal distances are settled in favor of the lowest indices.

    Args:
        dist (np.ndarray): Pair distances of the vortices considered, (n, n).
        charges (np.ndarray): Their charges, shape (n,).

    Returns:
        np.ndarray: Index pairs (i, j) with i < j, shape (m, 2).
    """
    if len(charges) < 2:
        return np.empty((0, 2), dtype=np.int64)
    nearest = dist.min(axis=1)
    tied = (
        (dist == nearest[:, None])
        & (dist == nearest[None, :])
        & (charges[:, None] * charges[None, :] < 0)
    )
    used = np.zeros(len(charges), dtype=bool)
    pairs = []
    for i, j in np.argwhere(np.triu(tied, k=1)):
        if not (used[i] or used[j]):
            used[i] = used[j] = True
            pairs.append((i, j))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def _dipoles(dist: np.ndarray, charges: np.ndarray) -> tuple:
    """Apply rule 1 of Reeves et al. until no dipole is left.

    Args:
        dist (np.ndarray): Pair distances of all the vortices, (n, n).
        charges (np.ndarray): Vortex charges, shape (n,).

    Returns:
        tuple: dipoles (index pairs, shape (n_dipoles, 2)) and the indices of
          the vortices that are not in a dipole.
    """
    alive = np.arange(len(charges))
    found = []
    while True:
        pairs = _mutual_opposite_pairs(dist[np.ix_(alive, alive)], charges[alive])
        if len(pairs) == 0:
            return np.array(found, dtype=np.int64).reshape(-1, 2), alive
        found.extend(alive[pairs].tolist())
        alive = np.delete(alive, pairs.ravel())


def _same_sign_edges(
    dist: np.ndarray, charges: np.ndarray, alive: np.ndarray
) -> np.ndarray:
    """Apply rule 2 of Reeves et al. to the vortices that are not in a dipole.

    Two same-sign vortices are linked when they are closer to each other than
    either is to an opposite-sign vortex.

    Args:
        dist (np.ndarray): Pair distances of all the vortices, (n, n).
        charges (np.ndarray): Vortex charges, shape (n,).
        alive (np.ndarray): Indices of the vortices still under consideration.

    Returns:
        np.ndarray: Index pairs (i, j) with i < j into the full vortex array,
          shape (m, 2).
    """
    d, q = dist[np.ix_(alive, alive)], charges[alive]
    same = q[:, None] * q[None, :] > 0
    opposite = np.where(same, np.inf, d).min(axis=1, initial=np.inf)
    linked = same & (d < np.minimum(opposite[:, None], opposite[None, :]))
    i, j = np.nonzero(np.triu(linked, k=1))
    return np.stack([alive[i], alive[j]], axis=1).astype(np.int64)


def cluster_vortices(vortices: np.ndarray) -> list:
    """Cluster the vortices into dipoles and same-sign clusters.

    Follows the two rules of Reeves et al., arXiv:1209.5824. (1) Opposite-sign
    vortices that are mutual nearest neighbors form a dipole and leave the
    algorithm; (2) same-sign vortices closer to each other than either is to
    an opposite-sign vortex are in the same cluster. Rule 1 is applied first,
    until no dipole is left, then rule 2. Equal distances are settled in favor
    of the lowest indices; a same-sign pair exactly as far apart as one of them
    is from an opposite-sign vortex is not linked.

    Args:
        vortices (np.ndarray): Array of vortices [[x, y, l], ...]

    Returns:
        list: dipoles (index pairs, shape (n_dipoles, 2)), clusters (one index
          array per connected component, clusters of one vortex included) and
          the graph of the vortices that are not in a dipole.
    """
    dist = _pair_distances(vortices[:, 0:2])
    charges = vortices[:, 2]
    dipoles, alive = _dipoles(dist, charges)
    cluster_graph = nx.Graph()
    cluster_graph.add_nodes_from(alive.tolist())
    cluster_graph.add_edges_from(_same_sign_edges(dist, charges, alive).tolist())
    cluster_graph = nx.minimum_spanning_tree(cluster_graph)
    clusters = nx.connected_components(cluster_graph)
    clusters = np.array([np.array(list(c)) for c in clusters], dtype=object)
    return dipoles, clusters, cluster_graph


def cluster_histogram(clusters, plot: bool = True) -> np.ndarray:
    """Returns a histogram of the number of members in the clusters

    Args:
        clusters (np.ndarray): A set generator comprising of the vortices clustered in connected components
        plot (bool): Wether to plot the histogram
    Returns:
        hist, bin_edges (np.ndarray): Returns an histogram of the size of the clusters
    """
    lengths = np.array([len(c) for c in clusters])
    hist, bin_edges = np.histogram(lengths, bins=np.max(lengths))
    if plot:
        plt.hist(lengths, bins=np.max(lengths))
        plt.yscale("log")
        plt.xlabel("Size of the cluster")
        plt.ylabel("Number of clusters")
        plt.xlim(1, np.max(lengths))
        plt.title("Histogram of cluster size")
        plt.show()
    return hist, bin_edges


def cluster_barycenters(vortices: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Returns an array of barycenters from a list of clusters

    Args:
        vortices (np.ndarray): Vortices array (x, y, l)
        clusters (np.ndarray): Array of vortex indices [[cluster0], [cluster1], ...]

    Returns:
        np.ndarray: The array of barycenters
    """
    barys = np.zeros((len(clusters), 2), dtype=np.float32)
    for k, c in enumerate(clusters):
        length = len(c)
        barys[k, 0] = np.sum(vortices[c, 0]) / length
        barys[k, 1] = np.sum(vortices[c, 1]) / length
    return barys


def cluster_radii(
    vortices: np.ndarray, clusters: np.ndarray, barys: np.ndarray
) -> np.ndarray:
    """Computes the cluster radius

    Args:
        vortices (np.ndarray): Vortices array (x, y, l)
        clusters (np.ndarray): Array of vortex indices [[cluster0], [cluster1], ...]
        barys (np.ndarray): array of barycenters

    Returns:
        np.ndarray: The array of radii
    """
    radii = np.zeros(barys.shape[0], dtype=np.float32)
    for k, c in enumerate(clusters):
        length = len(c)
        radii[k] = (
            np.sum(np.hypot(vortices[c, 0] - barys[k, 0], vortices[c, 1] - barys[k, 1]))
            / length
        )
    return radii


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


def cross_correlate(psi: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Compute the correlation function of two fields.

    Args:
        psi (np.ndarray): First field to correlate.
        phi (np.ndarray): Second field to correlate.

    Returns:
        np.ndarray: The correlation function
    """
    psi = np.pad(psi, (psi.shape[0] // 2, psi.shape[1] // 2), mode="constant")
    phi = np.pad(phi, (phi.shape[0] // 2, phi.shape[1] // 2), mode="constant")
    psi_k = pyfftw.interfaces.numpy_fft.fft2(psi, norm="ortho")
    phi_k = pyfftw.interfaces.numpy_fft.fft2(phi, norm="ortho")
    corr = np.conj(psi_k) * phi_k
    corr = pyfftw.interfaces.numpy_fft.ifft2(corr, norm="ortho")
    corr = np.fft.fftshift(corr)
    return corr


def auto_correlate(psi: np.ndarray) -> np.ndarray:
    """Compute the auto-correlation function of a field.

    Args:
        psi (np.ndarray): Field to correlate.

    Returns:
        np.ndarray: The auto-correlation function
    """
    psi = np.pad(psi, (psi.shape[0] // 2, psi.shape[1] // 2), mode="constant")
    psi_k = pyfftw.interfaces.numpy_fft.fft2(psi, norm="ortho")
    corr = psi_k.real * psi_k.real + psi_k.imag * psi_k.imag
    corr = pyfftw.interfaces.numpy_fft.ifft2(corr, norm="ortho")
    corr = np.fft.fftshift(corr)
    return corr


def bessel_reduce(
    k: np.ndarray,
    corr: np.ndarray,
    d: float,
) -> np.ndarray:
    """Do a bessel function reduction on the correlation function.

    Args:
        k (np.ndarray): wavenumbers values k.
        corr (np.ndarray): Correlation function.
        d (float): pixel size in m.

    Returns:
        np.ndarray: The reduced correlation function as a function of k.
    """
    xp = np.linspace(-corr.shape[1] / 2, corr.shape[1] / 2, corr.shape[1]) * d
    yp = np.linspace(-corr.shape[0] / 2, corr.shape[0] / 2, corr.shape[0]) * d
    X, Y = np.meshgrid(xp, yp)
    R = np.sqrt(X**2 + Y**2)

    out = np.zeros_like(k)
    for i in range(k.size):
        print(rf"Summing bessel: {i/k.size * 100 :.0f} %", end="\r")
        sum_bessel = np.sum(corr * special.j0(k[i] * R))
        out[i] = np.real(sum_bessel) * d**2 * k[i] / (2 * np.pi)
    return out


def bessel_reduce_cp(
    k: np.ndarray,
    corr: np.ndarray,
    d: float,
) -> np.ndarray:
    """Do a bessel function reduction on the correlation function.

    Args:
        k (np.ndarray): wavenumbers values k.
        corr (np.ndarray): Correlation function.
        d (float): pixel size in m.

    Returns:
        np.ndarray: The reduced correlation function as a function of k.
    """
    k = cp.asarray(k)
    corr = cp.asarray(corr)
    xp = cp.linspace(-corr.shape[1] / 2, corr.shape[1] / 2, corr.shape[1]) * d
    yp = cp.linspace(-corr.shape[0] / 2, corr.shape[0] / 2, corr.shape[0]) * d
    X, Y = cp.meshgrid(xp, yp)
    R = cp.sqrt(X**2 + Y**2)

    out = cp.zeros_like(k)
    for i in range(k.size):
        print(rf"Summing bessel: {i/k.size * 100 :.0f} %", end="\r")
        sum_bessel = cp.sum(corr * cupyx.scipy.special.j0(k[i] * R))
        out[i] = cp.real(sum_bessel) * d**2 * k[i] / (2 * cp.pi)
    out = out.get()
    return out


def kinetic_spectrum(k: np.ndarray, phase: np.ndarray, d: float) -> np.ndarray:
    """Compute the kinetic energy spectrum of a field using a bessel reduce.

    Args:
        k (np.ndarray): Wavenumber array.
        psi (np.ndarray): Wavefunction to compute the spectrum.
        d (float): Pixel size in m.

    Returns:
        np.ndarray: the kinetic energy spectrum.
    """
    vx, vy = velocity(phase, d)
    corrx = auto_correlate(vx)
    corry = auto_correlate(vy)
    corr = 0.5 * (corrx + corry)
    return bessel_reduce(k, corr, d)


def comp_incomp_spectrum(
    k: np.ndarray, psi: np.ndarray, d: float, cp: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the energy spectrum.

    Compute the compressible and incompressible energy spectrum of a field
    using a bessel reduce.

    Args:
        k (np.ndarray): Wavenumber array.
        psi (np.ndarray): Wavefunction to compute the spectrum.
        d (float): Pixel size in m.

    Returns:
        np.ndarray: the compressible and incompressible energy spectrum.
    """
    _, u_i, u_c = helmholtz_decomp(psi, plot=False, dx=d)
    corrx_i = auto_correlate(u_i[0])
    corry_i = auto_correlate(u_i[1])
    corr_i = 0.5 * (corrx_i + corry_i)
    if cp:
        incomp = bessel_reduce_cp(k, corr_i, d)
    else:
        incomp = bessel_reduce(k, corr_i, d)
    corrx_c = auto_correlate(u_c[0])
    corry_c = auto_correlate(u_c[1])
    corr_c = 0.5 * (corrx_c + corry_c)
    if cp:
        comp = bessel_reduce_cp(k, corr_c, d)
    else:
        comp = bessel_reduce(k, corr_c, d)
    return incomp, comp


def corr_reduce(
    k: np.ndarray, r: np.ndarray, u: np.ndarray, d: float, cp: bool = False
) -> np.ndarray:
    """Compute the incompressible correlation spectrum.

    Compute the incompressible correlation spectrum of a field
    using a bessel reduce.

    Args:
        k (np.ndarray): Wavenumber array.
        psi (np.ndarray): Wavefunction to compute the spectrum.
        d (float): Pixel size in m.

    Returns:
        np.ndarray: the incompressible correlation spectrum.
    """
    corrx_i = auto_correlate(u[0])
    corry_i = auto_correlate(u[1])
    corr_i = 0.5 * (corrx_i + corry_i)
    if cp:
        incomp = bessel_reduce_cp(k, corr_i, d)
    else:
        incomp = bessel_reduce(k, corr_i, d)
    out = np.zeros_like(k)
    for i in range(k.size):
        out[i] = np.real(np.sum(incomp * special.j0(k[i] * r)))
    out = out / out[0]
    return out


def corr_spectra(
    k: np.ndarray,
    r: np.ndarray,
    psi: np.ndarray,
    d: float,
    debug: bool = False,
    cp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    _, u_i, u_c = helmholtz_decomp(psi, plot=debug, dx=d)
    g_i = corr_reduce(k, r, u_i, d, cp=cp)
    g_c = corr_reduce(k, r, u_c, d, cp=cp)
    return g_i, g_c
