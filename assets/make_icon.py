"""PhaseUtils icon: a cartoon phi over the off-axis fork of a charge-1 vortex.

The fork is in banded twilight phase; the phi (varphi, U+03C6) is DejaVu Sans
Bold Oblique (free licence, embedded as outlines), white with a dark outline.

Usage: python make_icon.py <out_dir>. Writes icon.svg, icon.png (512 px) and
favicon.png (64 px).
"""

import sys

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# Grid points per side of the raster embedded in the SVG.
N = 1024
# Fringes across the disc diameter, the vortex charge, the phase bands per 2 pi.
FRINGES, CHARGE, BANDS = 3.0, 1, 12
# Disc radius in the [-1, 1] frame (a small margin for antialiasing).
RADIUS = 0.98
# The phi: font, size and outline width in points on the 1-inch figure,
# outline colour (twilight's darkest purple), and its centre's height in the
# [-1, 1] frame (the glyph sits a little low otherwise).
PHI_FONT, PHI_SIZE, PHI_OUTLINE = "DejaVu Sans", 48, 4
PHI_INK, PHI_FILL, PHI_Y = "#2a1838", "white", 0.02
# Output sizes, px.
ICON_PX, FAVICON_PX = 512, 64


def banded_phase() -> np.ndarray:
    """Return the fork's phase in [0, 1), quantised into BANDS bands."""
    y, x = np.mgrid[1 : -1 : N * 1j, -1 : 1 : N * 1j]
    phi = np.mod(np.pi * FRINGES * x + CHARGE * np.arctan2(y, x), 2 * np.pi)
    return np.floor(phi / (2 * np.pi) * BANDS) / BANDS


def save(path: str, px: int, image: np.ndarray) -> None:
    """Draw the disc-clipped image and save it at px pixels."""
    fig = plt.figure(figsize=(1, 1), dpi=px)
    ax = fig.add_axes((0, 0, 1, 1))
    im = ax.imshow(
        image,
        cmap="twilight",
        vmin=0,
        vmax=1,
        extent=(-1, 1, -1, 1),
        interpolation="antialiased",
    )
    im.set_clip_path(Circle((0, 0), RADIUS, transform=ax.transData))
    ax.text(
        0,
        PHI_Y,
        "\u03c6",
        fontsize=PHI_SIZE,
        fontfamily=PHI_FONT,
        fontweight="bold",
        fontstyle="oblique",
        ha="center",
        va="center",
        color=PHI_FILL,
        path_effects=[pe.withStroke(linewidth=PHI_OUTLINE, foreground=PHI_INK)],
    )
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    fig.savefig(path, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    out, image = sys.argv[1], banded_phase()
    save(f"{out}/icon.svg", ICON_PX, image)
    save(f"{out}/icon.png", ICON_PX, image)
    save(f"{out}/favicon.png", FAVICON_PX, image)
