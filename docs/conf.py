"""Sphinx configuration for the PhaseUtils documentation.

The NLSE documentation's choices: MyST markdown pages, sphinx-book-theme,
Google docstrings through napoleon, a sphinx-gallery of examples run at every
build, and MathJax served from _static rather than a CDN. The gallery's
examples are synthetic and run on the CPU in a second or so each; each one
checks its numbers against a closed form, so a build that runs them tests the
package too.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The commit the maths pages' code links point to: a line number only means
# something at one commit. Move it when the code they cite changes.
PINNED_COMMIT = "7a9f277694007369bfe62dd7b16b1833d3be5775"
REPOSITORY = "https://github.com/taladjidi/PhaseUtils"

project = "PhaseUtils"
author = "Tangui Aladjidi"
copyright = "2026, Tangui Aladjidi"

# Read from pyproject.toml rather than the installed package's metadata,
# which may be an older build's.
_version = re.search(
    r'^version\s*=\s*"([^"]+)"',
    (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
    re.MULTILINE,
)
release = version = _version.group(1) if _version else "unknown"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",  # the package's docstrings are Google style
    "sphinx.ext.intersphinx",
    "sphinx.ext.extlinks",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
]

sphinx_gallery_conf = {
    "examples_dirs": "../examples/gallery",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "ignore_pattern": r"noisy_camera\.py",  # shared helper, not an example
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    "thumbnail_size": (400, 280),
    # An example whose check fails stops the build, under -W or not.
    "abort_on_example_error": True,
}

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# {src}`text <path#L1-L9>` links to a file's lines at PINNED_COMMIT.
extlinks = {"src": (f"{REPOSITORY}/blob/{PINNED_COMMIT}/%s", "%s")}

autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_preserve_defaults = True
autodoc_typehints = "description"
napoleon_numpy_docstring = False
# Attributes as :ivar: fields: as attribute entries they would describe the
# NamedTuples' fields a second time, beside autodoc's own.
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    # A second inventory: one unreachable inventory is a warning, which -W
    # makes the build's failure (NLSE's CI saw docs.scipy.org time out).
    "scipy": (
        "https://docs.scipy.org/doc/scipy/",
        (None, "https://scipy.github.io/devdocs/objects.inv"),
    ),
}

# GitHub draws a file's lines with script: linkcheck finds no "L26" anchor.
linkcheck_anchors_ignore_for_url = [r"https://github\.com/[^/]+/[^/]+/blob/"]

exclude_patterns = ["_build", "auto_examples/*.ipynb"]

html_theme = "sphinx_book_theme"
html_title = f"PhaseUtils {version}"
html_static_path = ["_static"]
# The fork of a vortex in an off-axis hologram (assets/make_icon.py).
html_logo = "_static/icon.svg"
html_favicon = "_static/favicon.png"
# Served from here, not a CDN: see _static/mathjax/VENDORED.md.
mathjax_path = "mathjax/tex-mml-chtml.js"
html_theme_options = {
    "repository_url": REPOSITORY,
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "show_toc_level": 2,
}
