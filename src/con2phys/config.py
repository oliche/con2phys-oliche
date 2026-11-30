"""Project configuration loaded from ``config.yaml``."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

# src/con2phys/config.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT.joinpath("config.yaml")


@dataclass(frozen=True)
class Config:
    """Project parameters.

    Attributes
    ----------
    data_path : Path
        Root dataset folder containing one sub-folder per mouse.
    report_path : Path
        Quarto report folder; figures are written to its ``figures`` sub-folder.
    cache_path : Path
        Folder of the cached intermediate tables (parquet), see :func:`con2phys.cache.cached`.
    n_mice : int
        Number of mice (sub-folders ``1`` to ``n_mice``).
    fs_lfp : float
        LFP sampling rate in Hz.
    fs_ap : float
        Sampling rate of the mean unit waveforms in Hz.
    presence_ratio_bin_s : float
        Bin duration in seconds used to compute the unit presence ratio.
    """

    data_path: Path
    report_path: Path
    cache_path: Path
    n_mice: int = 18
    fs_lfp: float = 500.0
    fs_ap: float = 30000.0
    presence_ratio_bin_s: float = 60.0

    @property
    def figures_path(self) -> Path:
        """Folder where figures are saved, ``report_path/figures``."""
        return self.report_path.joinpath("figures")

    @property
    def mouse_ids(self) -> list[int]:
        """List of mouse identifiers, ``[1, ..., n_mice]``."""
        return list(range(1, self.n_mice + 1))


def load_config(path: str | Path | None = None) -> Config:
    """Load the project configuration.

    Parameters
    ----------
    path : str | Path | None
        Path to a YAML config file. Defaults to the ``CON2PHYS_CONFIG`` environment
        variable if set, otherwise ``config.yaml`` at the project root.

    Returns
    -------
    Config
        Parsed configuration.
    """
    path = Path(path or os.environ.get("CON2PHYS_CONFIG", DEFAULT_CONFIG))
    with path.open() as f:
        cfg = yaml.safe_load(f)
    data_path = Path(cfg.pop("data_path"))
    # relative report and cache paths are resolved against the project root
    report_path = PROJECT_ROOT.joinpath(cfg.pop("report_path", "report"))
    cache_path = PROJECT_ROOT.joinpath(cfg.pop("cache_path", "cache"))
    return Config(data_path=data_path, report_path=report_path, cache_path=cache_path, **cfg)
