"""Plotting helpers shared across question scripts."""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from con2phys.config import load_config

# colorblind-friendly colors for brain areas 1, 2, 3
AREA_COLORS = {1: "#0072B2", 2: "#E69F00", 3: "#000000"}


def set_style() -> None:
    """Apply the project seaborn theme."""
    sns.set_theme(context="notebook", style="ticks")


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
