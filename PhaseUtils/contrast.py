from functools import lru_cache
from typing import Any

import numba
import numpy as np
from scipy import fft, optimize
from scipy.ndimage import gaussian_filter

# scipy.fft worker threads: -1 uses every CPU core (scipy.fft docs, `workers`)
FFT_WORKERS = -1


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


@numba.njit(fastmath=True, cache=True, parallel=True, boundscheck=False)
def angle_fast(x: np.ndarray) -> np.ndarray:
    """Accelerates a smidge angle by using fastmath

    Args:
        x (np.ndarray): The complex field

    Returns:
        np.ndarray: the argument of the complex field
    """
    out = np.empty_like(x, dtype=np.float32)
    for i in numba.prange(x.shape[0]):
        for j in range(x.shape[1]):
            out[i, j] = np.angle(x[i, j])
    return out


@numba.njit(fastmath=True, nogil=True, cache=True, parallel=True, boundscheck=False)
def exp_angle_fast_scalar(x: np.ndarray, y: complex) -> None:
    """Fast multiplication by exp(-1j*y)

    Args:
        x (np.ndarray): The input array
        y (complex): the scalar to multiply
    Returns:
        None
    """
    for i in numba.prange(x.shape[0]):
        for j in range(x.shape[1]):
            x[i, j] *= np.exp(-1j * np.angle(y))


@lru_cache(maxsize=10)
@numba.njit(fastmath=True, nogil=True, cache=True, parallel=True, boundscheck=False)
def disk(m: int, n: int, center: tuple, radius: int) -> np.ndarray:
    """Numba compatible mgrid in i,j indexing style

    Args:
        m (int) : size along i axis
        n (int) : size along j axis
    Returns:
        np.ndarray: xx, yy like numpy's meshgrid
    """
    out = np.zeros((m, n), dtype=np.uint8)
    for i in numba.prange(m):
        for j in numba.prange(n):
            r = (i - center[0]) * (i - center[0]) + (j - center[1]) * (j - center[1])
            out[i, j] = r < radius * radius
    return out


def centre(im, truncate: bool = True) -> tuple:
    """Fits the center of the image using gaussian fitting

    Args:
        im (np.ndarray): The image to fit

    Returns:
        Tuple(int): The coordinates of the fitted center.
    """
    out_x = np.sum(im, axis=0)
    out_x = out_x / np.max(out_x)
    out_y = np.sum(im, axis=1)
    out_y = out_y / np.max(out_y)

    absc = np.linspace(0, im.shape[1] - 1, im.shape[1])
    ordo = np.linspace(0, im.shape[0] - 1, im.shape[0])
    p0x = np.argmax(out_x)
    p0y = np.argmax(out_y)
    ptot, pcov = optimize.curve_fit(
        gauss_fit, absc, out_x, p0=[p0x, len(absc) // 2], maxfev=3200
    )
    centre_x = ptot[1]
    ptot, pcov = optimize.curve_fit(
        gauss_fit, ordo, out_y, p0=[p0y, len(ordo) // 2], maxfev=3200
    )
    centre_y = ptot[1]
    if truncate:
        centre_x = int(centre_x)
        centre_y = int(centre_y)
    return centre_x, centre_y


def waist(im, plot=False) -> tuple[float, float]:
    """Fits the waist of the image using gaussian fitting

    Args:
        im (np.ndarray): The image to fit

    Returns:
        Tuple(float): The fitted waists along x and y.
    """
    out_x = np.sum(im, axis=0)
    out_x = out_x / np.max(out_x)
    out_y = np.sum(im, axis=1)
    out_y = out_y / np.max(out_y)

    absc = np.linspace(0, im.shape[1] - 1, im.shape[1])
    ordo = np.linspace(0, im.shape[0] - 1, im.shape[0])
    poptx, pcov = optimize.curve_fit(
        gauss_fit, absc, out_x, p0=[100, len(absc) // 2], maxfev=3200
    )
    waist_x = poptx[0]
    perrx = np.sqrt(np.diag(pcov))[0]
    popty, pcov = optimize.curve_fit(
        gauss_fit, ordo, out_y, p0=[100, len(ordo) // 2], maxfev=3200
    )
    waist_y = popty[0]
    perry = np.sqrt(np.diag(pcov))[0]
    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2)
        ax[0].plot(absc, out_x)
        tex = r"$w_x$"
        pm = r"$\pm$"
        lab = f"{tex} = {waist_x:.1f} {pm} {perrx:.1f}"
        ax[0].plot(absc, gauss_fit(absc, *poptx), ls="--", label=lab)
        ax[1].plot(ordo, out_y)
        tex = r"$w_y$"
        lab = f"{tex} = {waist_y:.1f} {pm} {perry:.1f}"
        ax[1].plot(ordo, gauss_fit(ordo, *popty), ls="--", label=lab)
        ax[0].legend()
        ax[1].legend()
        plt.show(block=False)
    return waist_x, waist_y


def cache(
    radius: int,
    center: tuple = (1024, 1024),
    out: bool = True,
    nb_pix: tuple = (2048, 2048),
) -> np.ndarray:
    """Defines a circular mask

    Args:
        radius (int): Radius of the mask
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


def _low_pass_decimated(
    im_fft: np.ndarray, shape: tuple[int, int], radius: float
) -> np.ndarray:
    """Low-pass part of an image, sampled at its even pixels.

    Args:
        im_fft (np.ndarray): rfft2 spectrum of the image, shape
            (..., Ny, Nx // 2 + 1).
        shape (tuple): Shape (Ny, Nx) of the image.
        radius (float): Radius in frequency bins of the disk kept around DC.

    Returns:
        np.ndarray: Real array of shape (..., Ny // 2, Nx // 2) equal to the
            low-pass part of the image at pixels (2i, 2j).
    """
    ny, nx = shape[0] // 2, shape[1] // 2
    top = (ny + 1) // 2
    bottom = ny - top
    cols = nx // 2 + 1
    spec = np.empty(im_fft.shape[:-2] + (ny, cols), dtype=im_fft.dtype)
    spec[..., :top, :] = im_fft[..., :top, :cols]
    spec[..., top:, :] = im_fft[..., im_fft.shape[-2] - bottom :, :cols]
    spec *= _dc_disk_mask((ny, cols), radius)
    scale = ny * nx / (shape[0] * shape[1])
    return scale * fft.irfft2(spec, s=(ny, nx), workers=FFT_WORKERS)


def im_osc(
    im: np.ndarray,
    cont: bool = False,
    plot: bool = False,
    return_mask: bool = False,
    big: bool = False,
) -> tuple:
    """Separates the continuous and oscillating components of an image using
    Fourier filtering.
    Automatically detects the oscillating component in Fourier space: the
    fringe peak must lie outside the disk of radius Ny // 4 around DC.

    For an interferogram I = |E_ref exp(-i k_c.r) + E|^2 with k_c in the
    upper half of the rfft2 spectrum, the oscillating component is
    conj(E_ref) * E, with its global phase set to zero at the image centre
    (Ny // 2, Nx // 2). Needs scikit-image (extra `contrast`), and matplotlib
    (extra `plot`) for plot=True.

    :param np.ndarray im: Description of parameter `im`.
    :param bool cont: Returns or not the continuons component
    :param bool plot: Plots a visualization of the analysis result
    :return np.ndarray: The oscillating component of the image, or both
    components

    """
    from skimage import filters, measure, morphology
    from skimage.segmentation import clear_border, flood

    im = im.astype(np.float32)
    im_fft = fft.rfft2(im, workers=FFT_WORKERS)
    im_fft_orig = im_fft.copy()
    im_fft_fringe = np.zeros(im.shape, dtype=np.complex64)
    fft_filt = gaussian_filter(np.abs(im_fft), 1e-3 * im_fft.shape[0])
    mask_cont = _dc_disk_mask(im_fft.shape, im.shape[0] // 4)
    im_cont = fft.irfft2(im_fft * mask_cont, s=im.shape, workers=FFT_WORKERS)
    dbl_gradient = np.log(
        np.abs(np.gradient(fft_filt, axis=0)) + np.abs(np.gradient(fft_filt, axis=1))
    )
    m_value = np.nanmean(dbl_gradient[dbl_gradient != -np.inf])
    dbl_gradient[mask_cont] = m_value
    dbl_gradient_int = (2**16 * (dbl_gradient / np.nanmax(dbl_gradient))).astype(
        np.uint16
    )
    threshold = filters.threshold_otsu(dbl_gradient_int)
    mask = dbl_gradient_int > threshold
    mask = morphology.remove_small_objects(mask, 1)
    mask = morphology.remove_small_holes(mask, 1)
    mask = clear_border(mask)
    mask = morphology.remove_small_holes(mask, 1, connectivity=2)
    labels = measure.label(mask)
    props = measure.regionprops(labels, dbl_gradient_int)
    # takes the spot with the maximum area
    areas = [prop.area for prop in props]
    maxi_area = np.where(areas == max(areas))[0][0]
    label_osc = props[maxi_area].label
    center_osc = np.round(props[maxi_area].centroid).astype(int)
    contour_osc = measure.find_contours(labels == label_osc, 0.5)[0]
    y, x = contour_osc.T
    y = y.astype(int)
    x = x.astype(int)
    mask_osc = np.zeros(im_fft.shape)
    mask_osc[y, x] = 1
    mask_osc_flood = flood(mask_osc, (y[0] + 1, x[0] + 1), connectivity=1)
    r_osc = None
    if big:
        # r_osc = min(center_osc)
        r_osc = 1.9 * np.max(
            [
                [np.hypot(x[i] - x[j], y[i] - y[j]) for j in range(len(x))]
                for i in range(len(x))
            ]
        )
        mask_osc_flood = cache(
            r_osc, out=False, center=(center_osc[1], center_osc[0]), nb_pix=im_fft.shape
        )
    im_fft[mask_osc_flood] = 0

    # bring osc part to center to remove tilt
    im_fft = np.roll(
        im_fft,
        (im_fft.shape[0] // 2 - center_osc[0], im_fft.shape[1] // 2 - center_osc[1]),
        axis=(-2, -1),
    )
    im_fft_fringe[
        :, im_fft.shape[1] // 2 : im_fft_fringe.shape[1] // 2 + im_fft.shape[1] // 2 + 1
    ] = im_fft
    im_fringe = fft.ifft2(np.fft.fftshift(im_fft_fringe), workers=FFT_WORKERS)
    exp_angle_fast_scalar(im_fringe, im_fringe[im.shape[0] // 2, im.shape[1] // 2])
    if plot:
        _plot_im_osc(im, im_fft_orig, im_fft, im_fringe, (x, y), center_osc, r_osc)
    if cont:
        if return_mask:
            return im_cont, im_fringe, mask_osc_flood, center_osc
        return im_cont, im_fringe
    if return_mask:
        return im_fringe, mask_osc_flood, center_osc
    return im_fringe


def _plot_im_osc(
    im: np.ndarray,
    im_fft_orig: np.ndarray,
    im_fft: np.ndarray,
    im_fringe: np.ndarray,
    contour: tuple[np.ndarray, np.ndarray],
    center_osc: np.ndarray,
    r_osc: float | None,
) -> None:
    """Plots the steps of im_osc.

    Args:
        im (np.ndarray): The interferogram.
        im_fft_orig (np.ndarray): Its rfft2 spectrum.
        im_fft (np.ndarray): The filtered spectrum, fringe peak at the centre.
        im_fringe (np.ndarray): The recovered field.
        contour (tuple): (x, y) pixel coordinates of the fringe peak contour.
        center_osc (np.ndarray): (row, column) of the fringe peak.
        r_osc (float | None): Radius of the big filter, None when not used.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4)
    im0 = ax[0].imshow(im, cmap="gray")
    ax[0].set_title("Real space")
    fig.colorbar(im0, ax=ax[0])
    im1 = ax[1].imshow(np.log10(np.abs(im_fft_orig) + 1e-15))
    fig.colorbar(im1, ax=ax[1])
    ax[1].plot(*contour, color="r", ls="--", label="Oscillating")
    if r_osc is not None:
        circle_big = plt.Circle(
            (center_osc[1], center_osc[0]), r_osc, color="r", fill=False
        )
        ax[1].add_patch(circle_big)
    ax[1].set_title("Fourier space")
    ax[1].legend()
    im2 = ax[2].imshow(np.log10(np.abs(im_fft) + 1e-15))
    fig.colorbar(im2, ax=ax[2])
    ax[2].set_title("Filtered Fourier signal")
    im3 = ax[3].imshow(np.angle(im_fringe), cmap="twilight_shifted")
    fig.colorbar(im3, ax=ax[3])
    ax[3].set_title("Phase of filtered signal")
    plt.show()


def contr(im: np.ndarray) -> np.ndarray:
    """Computes the contrast of an interferogram

    Args:
        im (np.ndarray): The interferogram

    Returns:
        np.ndarray: The contrast map
    """
    im_cont, im_fringe = im_osc(im, cont=True)
    analytic = np.abs(im_fringe)
    cont = np.abs(im_cont)
    return 2 * analytic / cont


def phase(
    im: np.ndarray, plot: bool = False, masks: tuple = None, big: bool = False
) -> np.ndarray:
    """Returns the phase from an interfogram

    Needs scikit-image (extra `contrast`).

    Args:
        im (np.ndarray): The interferogram
        plot (bool) : whether to plot something

    Returns:
        np.ndarray: The unwrapped phase
    """
    from skimage.restoration import unwrap_phase

    im_fringe = im_osc(im, cont=False, plot=plot, big=big)
    return unwrap_phase(np.angle(im_fringe))


def im_osc_fast(
    im: np.ndarray,
    radius: int = 0,
    cont: bool = False,
    center: tuple[int, int] | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return the field.

    Fast field recovery assuming ideal reference angle i.e minimum fringe
    size of sqrt(2) pixels: the fringe peak sits at `center` in the rfft2
    spectrum. For an interferogram I = |E_ref exp(-i k_c.r) + E|^2 whose
    carrier k_c points to `center`, the field is conj(E_ref) * E. For a 2D
    image its global phase is set to zero at the image centre
    (Ny // 2, Nx // 2).

    Args:
        im (np.ndarray): Interferogram, shape (..., Ny, Nx).
        radius (int, optional): Radius of the Fourier filter in px.
            0 selects min(Ny, Nx) // 4. Defaults to 0.
        cont (bool, optional): Also returns the continuous part of the
            interferogram. Defaults to False.
        center (tuple, optional): (row, column) of the fringe peak in the
            rfft2 spectrum. Defaults to (Ny // 4, Nx // 4).

    Returns:
        np.ndarray: Recovered field, shape (..., Ny, Nx), or
            (im_cont, field) if cont, where im_cont is the real low-pass part
            |E_ref|^2 + |E|^2 of the interferogram.
    """
    if radius == 0:
        radius = min(im.shape[-2:]) // 4
    if center is None:
        center = (im.shape[-2] // 4, im.shape[-1] // 4)
    im_ifft = np.empty(im.shape, dtype=np.complex64)
    im_fft = fft.rfft2(im, workers=FFT_WORKERS)
    if cont:
        cont_size = int((np.sqrt(2) - 1) * radius)
        mask_cont = _dc_disk_mask(im_fft.shape[-2:], cont_size)
        im_cont = fft.irfft2(im_fft * mask_cont, s=im.shape[-2:], workers=FFT_WORKERS)
    if center is not None:
        offset = (
            -center[0] + im_fft.shape[-2] // 2,
            -center[1] + im_fft.shape[-1] // 2,
        )
        im_fft = np.roll(im_fft, offset, axis=(-2, -1))
    mask = disk(
        *im_fft.shape[-2:],
        center=(im_fft.shape[-2] // 2, im_fft.shape[-1] // 2),
        radius=radius,
    )
    im_fft *= mask
    # upper left quadran
    im_ifft[..., :radius, :radius] = im_fft[
        ...,
        im_fft.shape[-2] // 2 : im_fft.shape[-2] // 2 + radius,
        im_fft.shape[-1] // 2 : im_fft.shape[-1] // 2 + radius,
    ]
    # bottom left quadran
    im_ifft[..., -radius:, :radius] = im_fft[
        ...,
        im_fft.shape[-2] // 2 - radius : im_fft.shape[-2] // 2,
        im_fft.shape[-1] // 2 : im_fft.shape[-1] // 2 + radius,
    ]
    # upper right quadran
    im_ifft[..., :radius, -radius:] = im_fft[
        ...,
        im_fft.shape[-2] // 2 : im_fft.shape[-2] // 2 + radius,
        im_fft.shape[-1] // 2 - radius : im_fft.shape[-1] // 2,
    ]
    # bottom right quadran
    im_ifft[..., -radius:, -radius:] = im_fft[
        ...,
        im_fft.shape[-2] // 2 - radius : im_fft.shape[-2] // 2,
        im_fft.shape[-1] // 2 - radius : im_fft.shape[-1] // 2,
    ]
    # set the rest to 0 bc np.empty does not instantiate an actual empty array
    im_ifft[..., radius:-radius, radius:-radius] = 0
    im_ifft[..., radius:-radius, :radius] = 0
    im_ifft[..., radius:-radius, -radius:] = 0
    im_ifft[..., -radius:, radius:-radius] = 0
    im_ifft[..., :radius, radius:-radius] = 0
    im_ifft = fft.ifft2(im_ifft, workers=FFT_WORKERS)
    if im.ndim == 2:
        exp_angle_fast_scalar(
            im_ifft, im_ifft[im_ifft.shape[0] // 2, im_ifft.shape[1] // 2]
        )
    if cont:
        return im_cont, im_ifft
    return im_ifft


def im_osc_fast_t(
    im: np.ndarray,
    radius: int = 0,
    center: tuple[int, int] | None = None,
    cont: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return the field.

    Fast field recovery assuming ideal reference angle i.e minimum fringe
    size of sqrt(2) pixels, see im_osc_fast for the field convention.

    Truncated for optimal speed: returns an array with size (Ny//2, Nx//2)
    since the recovery process has a resolution of 2px. For even Ny and Nx,
    element (i, j) is the field at pixel (2i, 2j) of the interferogram.

    Args:
        im (np.ndarray): Interferogram, shape (..., Ny, Nx).
        radius (int, optional): Radius of the Fourier filter in px.
            0 selects min(Ny, Nx // 2 + 1) // 2. Defaults to 0.
        center (tuple, optional): (row, column) of the fringe peak in the
            rfft2 spectrum. Defaults to (Ny // 4, (Nx // 2 + 1) // 2).
        cont (bool, optional): Also returns the continuous part of the
            interferogram. Defaults to False.

    Returns:
        np.ndarray: Recovered field, shape (..., Ny // 2, Nx // 2), or
            (im_cont, field) if cont, where im_cont is the real low-pass part
            |E_ref|^2 + |E|^2 on the same grid.
    """
    im_fft = fft.rfft2(im, workers=FFT_WORKERS)
    if radius == 0:
        radius = min(im_fft.shape[-2:]) // 2
    if center is None:
        center = (im_fft.shape[-2] // 4, im_fft.shape[-1] // 2)
    if cont:
        cont_size = int((np.sqrt(2) - 1) * radius)
        im_cont = _low_pass_decimated(im_fft, im.shape[-2:], cont_size)
    if center is not None:
        offset = (
            -center[0] + im_fft.shape[-2] // 2,
            -center[1] + im_fft.shape[-1] // 2,
        )
        im_fft = np.roll(im_fft, offset, axis=(-2, -1))
    im_fft = im_fft[
        ...,
        im_fft.shape[-2] // 4 : -im_fft.shape[-2] // 4,
        : im_fft.shape[-1] - 1,
    ]
    mask = disk(
        *im_fft.shape[-2:],
        center=(im_fft.shape[-2] // 2, im_fft.shape[-1] // 2),
        radius=radius,
    )
    im_fft *= mask
    im_ifft = fft.ifft2(np.fft.fftshift(im_fft, axes=(-2, -1)), workers=FFT_WORKERS)
    # the inverse FFT on the decimated grid normalises by its own size
    im_ifft *= im_ifft.shape[-2] * im_ifft.shape[-1] / (im.shape[-2] * im.shape[-1])
    if im.ndim == 2:
        exp_angle_fast_scalar(
            im_ifft, im_ifft[im_ifft.shape[0] // 2, im_ifft.shape[1] // 2]
        )
    if cont:
        return im_cont, im_ifft
    return im_ifft


def phase_fast(
    im: np.ndarray, radius: int = 0, cont: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fast phase recovery assuming ideal reference angle

    The phase of the field of im_osc_fast (full resolution) in both modes.

    Args:
        im (np.ndarray): 2D interferogram, shape (Ny, Nx).
        radius (int, optional): Radius of filter in px. 0 selects
            min(Ny, Nx) // 4. Defaults to 0.
        cont (bool, optional): Also returns the continuous part of the
            interferogram. Defaults to False.

    Returns:
        np.ndarray: Recovered phase (float32, shape (Ny, Nx)), or
            (phase, im_cont) if cont.
    """
    if cont:
        im_cont, im_ifft = im_osc_fast(im, radius=radius, cont=True)
        return angle_fast(im_ifft), im_cont
    return angle_fast(im_osc_fast(im, radius=radius))


def contr_fast(im: np.ndarray) -> np.ndarray:
    """Computes the contrast of an interferogram assuming proper alignment
    i.e minimum fringe size of sqrt(2) pixels

    Args:
        im (np.ndarray): The interferogram

    Returns:
        np.ndarray: The contrast map
    """
    im_cont, im_fringe = im_osc_fast(im, cont=True)
    analytic = np.abs(im_fringe)
    cont = np.abs(im_cont)
    return 2 * analytic / cont
