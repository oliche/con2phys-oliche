"""Plotting helpers shared across question scripts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from ibl_style.style import figure_style
from ibl_style.utils import MM_TO_INCH
from matplotlib.colors import ListedColormap

from con2phys.config import load_config

# colorblind-friendly colors for brain areas 1, 2, 3
AREA_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#009E73"}


def set_style() -> None:
    """Apply the IBL figure style (``ibl_style.style.figure_style``)."""
    figure_style()


def figsize_mm(width: float = 180, height: float = 60) -> tuple[float, float]:
    """Convert a figure size in millimeters to inches.

    Parameters
    ----------
    width : float
        Figure width in mm: 90 for single column, 180 for double column (IBL guidelines).
    height : float
        Figure height in mm, at most 170.

    Returns
    -------
    tuple[float, float]
        Figure size in inches, to pass as ``figsize``.
    """
    return width * MM_TO_INCH, height * MM_TO_INCH


def mirrored_cmap(name: str = "rocket_r") -> ListedColormap:
    """Diverging colormap with the same colors on both sides of zero, so that color encodes |value|.

    Parameters
    ----------
    name : str
        Sequential seaborn / matplotlib colormap, light for small values.

    Returns
    -------
    ListedColormap
        Colormap to use with symmetric ``vmin=-vmax`` limits.
    """
    colors = sns.color_palette(name, as_cmap=True)(np.linspace(0, 1, 128))
    return ListedColormap(np.vstack([colors[::-1], colors]))


def save_figure(fig: plt.Figure, name: str, folder: str | Path | None = None, **kwargs) -> Path:
    """Save a figure as png and pdf.

    Parameters
    ----------
    fig : plt.Figure
        Figure to save.
    name : str
        File name without extension, e.g. ``"2026-11-29_q01_firing_rates"``.
    folder : str | Path | None
        Output folder, defaults to ``report_path/figures`` from ``config.yaml``.
    **kwargs
        Passed to :meth:`matplotlib.figure.Figure.savefig`.

    Returns
    -------
    Path
        Path of the saved png file.
    """
    folder = Path(folder or load_config().figures_path)
    folder.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("bbox_inches", "tight")
    for ext in ("png", "pdf"):
        fig.savefig(folder.joinpath(f"{name}.{ext}"), **kwargs)
    return folder.joinpath(f"{name}.png")
