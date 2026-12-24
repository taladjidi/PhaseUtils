"""Field and phase of off-axis interferograms, on numpy, cupy and MLX arrays.

Every per-frame function takes a numpy, cupy or MLX array and returns arrays
of the same library (kernels.backend_of). The fast recoveries (im_osc_fast,
im_osc_fast_t, phase_fast, contr_fast, angle_fast, carrier_offset) compute in
float32 / complex64 on every backend through kernels/contrast.py:
libphaseutils_cpu and scipy.fft on the CPU, shared_source/contrast.h and the
array library's FFT on CUDA and Metal. centre and waist fit with scipy on the
host: centre returns ints (floats with truncate=False), waist floats.
"""

import functools
from typing import Any

import numpy as np
from scipy import optimize

from .kernels import Backend, backend_of, find_backend, kernels_of
from .kernels import contrast as kernels

# The reference arm's amplitude below this fraction of its maximum is set to
# 1, so that the frame is not divided by its dark edges (Superfluidity
# super_git/scan_k_tur_setup.py compute_phase, the owner's convention).
REFERENCE_FLOOR = 1e-2


def gauss_fit(x, waist, mean) -> Any:
    """Gaussian BEAM intensity fitting
    Attention !!! Different convention as for a regular gaussian

    Args:
        x (float): Position
        waist (float): Waist
        mean (float): center

    Returns:
        float: Gaussian
    """
    return np.exp(-2 * (x - mean) ** 2 / waist**2)


def _array(A):
    """Return A if it is a numpy, cupy or MLX array, else A as a numpy array."""
    return A if find_backend(A) is not None else np.asarray(A)


def angle_fast(x) -> Any:
    """Return the argument of a complex field, float32, on its backend.

    Args:
        x (Any): The complex field, any shape.

    Returns:
        Any: Its argument in (-pi, pi], float32.
    """
    return kernels.angle(_array(x))


def exp_angle_fast_scalar(x, y) -> Any:
    """Multiply x by exp(-1j * angle(y)): in place on numpy and cupy.

    Args:
        x (Any): The complex64 array.
        y (complex): The value whose phase is removed.

    Returns:
        Any: x times exp(-1j * angle(y)): x itself on numpy and cupy, a new
            array on MLX (immutable).
    """
    found, dev = kernels.backend(x)
    value = y if find_backend(y) is found else dev.from_host(np.asarray(y))
    turn = kernels.unit_conjugate(dev.cast(value, np.complex64))
    if found is Backend.METAL:
        return x * turn
    x *= turn
    return x


def _profiles(im) -> tuple[np.ndarray, np.ndarray]:
    """Return an image's column and row sums, each over its maximum, on the host."""
    found, dev = kernels.backend(_array(im))
    real = im if found is Backend.CPU else dev.cast(im, np.float32)
    out_x = dev.to_host(dev.xp.sum(real, axis=0)).astype(np.float64)
    out_y = dev.to_host(dev.xp.sum(real, axis=1)).astype(np.float64)
    return out_x / np.max(out_x), out_y / np.max(out_y)


def _fit_profile(profile: np.ndarray) -> tuple[tuple[float, float], float]:
    """Fit gauss_fit to a profile of maximum 1.

    Args:
        profile (np.ndarray): The 1D profile.

    Returns:
        tuple: ((waist, centre), standard error of the waist), in px.
    """
    # exp(-2 x^2 / w^2) > exp(-1/2) for |x| < w / 2: w pixels
    start = [np.sum(profile > np.exp(-0.5)), np.argmax(profile)]
    popt, pcov = optimize.curve_fit(
        gauss_fit, np.arange(profile.size), profile, p0=start, maxfev=3200
    )
    return (abs(popt[0]), popt[1]), np.sqrt(pcov[0, 0])


def centre(im, truncate: bool = True) -> tuple:
    """Fits the center of the image using gaussian fitting

    The fit has no offset term, so a camera pedestal biases it: subtract the
    pedestal first.

    Args:
        im (Any): The image to fit, any backend; the fit runs on the host

    Returns:
        Tuple(int): The coordinates of the fitted center.
    """
    out_x, out_y = _profiles(im)
    (_, centre_x), _ = _fit_profile(out_x)
    (_, centre_y), _ = _fit_profile(out_y)
    if truncate:
        centre_x = int(centre_x)
        centre_y = int(centre_y)
    return centre_x, centre_y


def waist(im, plot=False) -> tuple[float, float]:
    """Fits the waist of the image using gaussian fitting

    The fit has no offset term, so a camera pedestal biases it: subtract the
    pedestal first.

    Args:
        im (Any): The image to fit, any backend; the fit runs on the host

    Returns:
        Tuple(float): The fitted waists along x and y.
    """
    out_x, out_y = _profiles(im)
    (waist_x, centre_x), perrx = _fit_profile(out_x)
    (waist_y, centre_y), perry = _fit_profile(out_y)
    if plot:
        import matplotlib.pyplot as plt

        absc, ordo = np.arange(out_x.size), np.arange(out_y.size)
        _, ax = plt.subplots(1, 2)
        ax[0].plot(absc, out_x)
        tex = r"$w_x$"
        pm = r"$\pm$"
        lab = f"{tex} = {waist_x:.1f} {pm} {perrx:.1f}"
        ax[0].plot(absc, gauss_fit(absc, waist_x, centre_x), ls="--", label=lab)
        ax[1].plot(ordo, out_y)
        tex = r"$w_y$"
        lab = f"{tex} = {waist_y:.1f} {pm} {perry:.1f}"
        ax[1].plot(ordo, gauss_fit(ordo, waist_y, centre_y), ls="--", label=lab)
        ax[0].legend()
        ax[1].legend()
        plt.show(block=False)
    return waist_x, waist_y


def cache(
    radius: float,
    center: tuple = (1024, 1024),
    out: bool = True,
    nb_pix: tuple = (2048, 2048),
) -> np.ndarray:
    """Defines a circular mask

    Args:
        radius (float): Radius of the mask
        center (tuple, optional): Center of the mask. Defaults to (1024, 1024).
        out (bool, optional): Masks the outside of the disk. Defaults to True.
        nb_pix (tuple, optional): Shape of the mask. Defaults to (2048, 2048).

    Returns:
        np.ndarray: The array of booleans defining the mask
    """
    Y, X = np.ogrid[: nb_pix[0], : nb_pix[1]]
    dist_from_center = np.hypot(X - center[0], Y - center[1])

    if out:
        mask = dist_from_center <= radius
    else:
        mask = dist_from_center > radius

    return mask


def _dc_disk_mask(shape: tuple[int, int], radius: float) -> np.ndarray:
    """Disk of radius `radius` around DC in an rfft2 spectrum.

    The rfft2 layout has DC at row 0 and the negative row frequencies at the
    bottom, so the disk is the union of the disks centred on (0, 0) and on the
    row just past the last one.

    Args:
        shape (tuple): Shape (rows, columns) of the rfft2 spectrum.
        radius (float): Radius of the disk in frequency bins.

    Returns:
        np.ndarray: Boolean mask, True inside the disk.
    """
    return np.logical_or(
        cache(radius, out=True, center=(0, 0), nb_pix=shape),
        cache(radius, out=True, center=(0, shape[0]), nb_pix=shape),
    )


@functools.cache
def _dc_disk(backend: Backend, shape: tuple[int, int], radius: float):
    """_dc_disk_mask as float32 on a backend, built once per shape and radius."""
    return kernels_of(backend).from_host(
        _dc_disk_mask(shape, radius).astype(np.float32)
    )


def _low_pass_decimated(im_fft, shape: tuple[int, int], radius: float):
    """Low-pass part of an image, sampled at its even pixels.

    Args:
        im_fft (Any): rfft2 spectrum of the image, shape
            (..., Ny, Nx // 2 + 1), complex64.
        shape (tuple): Shape (Ny, Nx) of the image.
        radius (float): Radius in frequency bins of the disk kept around DC.

    Returns:
        Any: Real array of shape (..., Ny // 2, Nx // 2) equal to the
            low-pass part of the image at pixels (2i, 2j), float32.
    """
    found, dev = kernels.backend(im_fft)
    ny, nx = shape[0] // 2, shape[1] // 2
    top = (ny + 1) // 2
    bottom = ny - top
    cols = nx // 2 + 1
    spec = dev.xp.concatenate(
        [im_fft[..., :top, :cols], im_fft[..., im_fft.shape[-2] - bottom :, :cols]],
        axis=-2,
    )
    spec = spec * _dc_disk(found, (ny, cols), radius)
    scale = ny * nx / (shape[0] * shape[1])
    return scale * kernels.irfft2(spec, (ny, nx))


def _continuous(im_fft, shape: tuple[int, int], radius: float):
    """The low-pass part |E_ref|^2 + |E|^2 of an image, from its rfft2 spectrum."""
    found = find_backend(im_fft)
    return kernels.irfft2(im_fft * _dc_disk(found, im_fft.shape[-2:], radius), shape)


def _real_spectrum(im, inverse=None):
    """Return the image as float32 (times inverse) and its rfft2 spectrum."""
    real = kernels.real_frame(_array(im), inverse)
    return kernels.rfft2(real)


def im_osc_fast(
    im,
    radius: int = 0,
    cont: bool = False,
    center: tuple[int, int] | None = None,
) -> Any:
    """Return the field.

    Fast field recovery assuming ideal reference angle i.e minimum fringe
    size of sqrt(2) pixels: the fringe peak sits at `center` in the rfft2
    spectrum. For an interferogram ``I = |E_ref exp(-i k_c.r) + E|^2`` whose
    carrier k_c points to `center`, the field is conj(E_ref) * E: the bins
    of the open disk of radius `radius` about `center`, moved to frequency
    0. For a 2D image its global phase is set to zero at the image centre
    (Ny // 2, Nx // 2). Computes in float32 / complex64 on every backend.

    Args:
        im (Any): Interferogram, shape (..., Ny, Nx), numpy, cupy or MLX.
        radius (int, optional): Radius of the Fourier filter in px.
            0 selects min(Ny, Nx) // 4. Defaults to 0.
        cont (bool, optional): Also returns the continuous part of the
            interferogram. Defaults to False.
        center (tuple, optional): (row, column) of the fringe peak in the
            rfft2 spectrum. Defaults to (Ny // 4, Nx // 4).

    Returns:
        Any: Recovered field, complex64, shape (..., Ny, Nx), or
            (im_cont, field) if cont, where im_cont is the real low-pass part
            ``|E_ref|^2 + |E|^2`` of the interferogram; arrays of im's backend.

    Raises:
        ValueError: If radius (or its default) is over
            min(column, Nx // 2 - column) + 1 of the fringe peak: the open disk
            would cross the edge of the rfft2 spectrum.
    """
    image = tuple(im.shape[-2:])
    if radius == 0:
        radius = default_band(image)[1]
    if center is None:
        center = (image[0] // 4, image[1] // 4)
    im_fft = _real_spectrum(im)
    where = kernels.band(image, center, radius, decimated=False)
    field = kernels.field(im_fft, where, centre=len(im.shape) == 2)
    if cont:
        cont_size = int((np.sqrt(2) - 1) * radius)
        return _continuous(im_fft, image, cont_size), field
    return field


def default_band(image: tuple[int, int]) -> tuple[tuple[int, int], int]:
    """im_osc_fast_t's default carrier (row, column) in rfft2 bins and default filter radius in bins."""
    return (image[0] // 4, (image[1] // 2 + 1) // 2), min(image) // 4


def _decimated_band(image: tuple, radius: int, center: tuple | None) -> kernels.Band:
    """im_osc_fast_t's band: its defaults filled in."""
    default_center, default_radius = default_band(image)
    if radius == 0:
        radius = default_radius
    if center is None:
        center = default_center
    return kernels.band(image, center, radius, decimated=True)


def im_osc_fast_t(
    im,
    radius: int = 0,
    center: tuple[int, int] | None = None,
    cont: bool = False,
) -> Any:
    """Return the field.

    Fast field recovery assuming ideal reference angle i.e minimum fringe
    size of sqrt(2) pixels, see im_osc_fast for the field convention.

    Truncated for optimal speed: returns an array with size (Ny//2, Nx//2)
    since the recovery process has a resolution of 2px. Element (i, j) is
    the field at pixel (2i, 2j) of the interferogram.

    Args:
        im (Any): Interferogram, shape (..., Ny, Nx), numpy, cupy or MLX.
        radius (int, optional): Radius of the Fourier filter in px.
            0 selects min(Ny, Nx) // 4. Defaults to 0.
        center (tuple, optional): (row, column) of the fringe peak in the
            rfft2 spectrum. Defaults to (Ny // 4, (Nx // 2 + 1) // 2).
        cont (bool, optional): Also returns the continuous part of the
            interferogram. Defaults to False.

    Returns:
        Any: Recovered field, complex64, shape (..., Ny // 2, Nx // 2), or
            (im_cont, field) if cont, where im_cont is the real low-pass part
            ``|E_ref|^2 + |E|^2`` on the same grid; arrays of im's backend.

    Raises:
        ValueError: If Ny or Nx is odd: the (Ny // 2, Nx // 2) inverse DFT
            then samples pixels i Ny / (Ny // 2), not 2 i (im_osc_fast takes
            any size). If the filter disk, cut to the output's band
            (Nx // 4 columns about the peak), crosses the edge of the rfft2
            spectrum; a radius that im_osc_fast takes always fits.
    """
    image = tuple(im.shape[-2:])
    where = kernels.checked_grid(_decimated_band(image, radius, center))
    im_fft = _real_spectrum(im)
    field = kernels.field(im_fft, where, centre=len(im.shape) == 2)
    if cont:
        radius = int(np.sqrt(where.limit))
        cont_size = int((np.sqrt(2) - 1) * radius)
        return _low_pass_decimated(im_fft, image, cont_size), field
    return field


def carrier_offset(
    im,
    radius: int = 0,
    center: tuple[int, int] | None = None,
    pitch: float = 1.0,
    rest: Any = None,
) -> Any:
    """Return the wavevector of the field about the fixed carrier, (kx, ky).

    Without `rest`: the centroid of ``|rfft2(im)|`` over im_osc_fast_t's band
    (the open disk of `radius` bins about `center`), minus `center`. A probe
    tilted by (kx, ky) off the reference's carrier gives (kx, ky), clipped to
    the band.

    With `rest`, an interferogram taken at rest: the rigid shift of the
    band's power ``|D|^2`` from rest's, the tilt from rest. The peak of their
    circular cross-correlation, refined on each axis by the parabola through
    it and its two neighbours. Exact for a band power that translates
    rigidly by whole bins; insensitive to a part that stays put (a static
    floor) only as far as that part is small against the moving disc.

    Both in rad per unit of `pitch`: kx = 2 pi d_col / (Nx pitch) along
    columns, ky = 2 pi d_row / (Ny pitch) along rows.

    Args:
        im (Any): Interferogram, shape (..., Ny, Nx), numpy, cupy or MLX.
        radius (int, optional): As im_osc_fast_t. Defaults to 0.
        center (tuple, optional): As im_osc_fast_t. Defaults to None.
        pitch (float, optional): The camera's pixel pitch (m: rad/m out).
            Defaults to 1.
        rest (Any, optional): The interferogram at rest, (Ny, Nx), any
            backend, or None for the centroid. Defaults to None.

    Returns:
        Any: (..., 2) (kx, ky) of im's backend: float64 on numpy, float32 on
            a device. With rest, NaN for a frame whose band power, or rest's,
            is all zero.

    Raises:
        ValueError: If rest is not (Ny, Nx), or the filter disk crosses the
            edge of the rfft2 spectrum, as im_osc_fast_t.
    """
    image = tuple(im.shape[-2:])
    where = _decimated_band(image, radius, center)
    band_spectrum = kernels.demodulate(_real_spectrum(im), where)
    reference = None
    if rest is not None:
        reference = _rest_power(_like(rest, backend_of(band_spectrum)), where)
    return kernels.wavevector(kernels.offset(band_spectrum, reference), image, pitch)


def _like(A, found: Backend):
    """Return A as an array of backend found, through the host if of another."""
    A = _array(A)
    source = backend_of(A)
    if source is found:
        return A
    return kernels_of(found).from_host(kernels_of(source).to_host(A))


def _rest_power(rest, where: kernels.Band):
    """Return kernels.rest_power of a frame at rest's band, for kernels.offset."""
    if tuple(rest.shape) != where.image:
        raise ValueError(f"rest of shape {tuple(rest.shape)} for frames {where.image}")
    else:
        return kernels.rest_power(kernels.demodulate(_real_spectrum(rest), where))


def reference_amplitude(intensity, floor: float = REFERENCE_FLOOR) -> Any:
    """Return the reference arm's amplitude A_ref, by which a frame is divided.

    A_ref = sqrt(intensity), set to 1 where it is at most floor times its
    maximum. Intensities below 0 or NaN count as 0: A_ref is 1 there and the
    maximum ignores them (the owner's convention: compute_phase of Superfluidity
    super_git/scan_k_tur_setup.py).

    Args:
        intensity (Any): The reference arm's intensity alone, (Ny, Nx).
        floor (float, optional): The fraction of the maximum amplitude below
            which A_ref is 1. Defaults to REFERENCE_FLOOR.

    Returns:
        Any: float32 A_ref, of intensity's backend.
    """
    intensity = _array(intensity)
    dev = kernels_of(backend_of(intensity))
    intensity = dev.cast(intensity, np.float32)
    bad = dev.xp.isnan(intensity) | (intensity < 0)
    amplitude = dev.xp.sqrt(dev.xp.where(bad, 0, intensity))
    return dev.xp.where(
        amplitude <= floor * dev.xp.max(amplitude), 1, amplitude
    ).astype(amplitude.dtype)


def phase_fast(im, radius: int = 0, cont: bool = False) -> Any:
    """Fast phase recovery assuming ideal reference angle

    The phase of the field of im_osc_fast (full resolution) in both modes.

    Args:
        im (Any): 2D interferogram, shape (Ny, Nx), numpy, cupy or MLX.
        radius (int, optional): Radius of filter in px. 0 selects
            min(Ny, Nx) // 4. Defaults to 0.
        cont (bool, optional): Also returns the continuous part of the
            interferogram. Defaults to False.

    Returns:
        Any: Recovered phase (float32, shape (Ny, Nx)), or (phase, im_cont)
            if cont; arrays of im's backend.

    Raises:
        ValueError: If radius is over Nx // 4 + 1, as im_osc_fast.
    """
    if cont:
        im_cont, im_ifft = im_osc_fast(im, radius=radius, cont=True)
        return angle_fast(im_ifft), im_cont
    return angle_fast(im_osc_fast(im, radius=radius))


def contr_fast(im) -> Any:
    """Computes the contrast of an interferogram assuming proper alignment
    i.e minimum fringe size of sqrt(2) pixels

    Args:
        im (Any): The interferogram, numpy, cupy or MLX.

    Returns:
        Any: The contrast map, float32, of im's backend.
    """
    im_cont, im_fringe = im_osc_fast(im, cont=True)
    xp = kernels_of(backend_of(im_fringe)).xp
    return 2 * xp.abs(im_fringe) / xp.abs(im_cont)
