"""Loading functions for the con2phys dataset.

Each mouse folder contains:

- ``spikes.npy``: spike times (s), shape ``(n_spikes,)``
- ``clusters.npy``: cluster id of each spike, shape ``(n_spikes,)``
- ``brain_area.npy``: pickled dict with ``cluster_id`` and ``brain_area`` arrays, shape ``(n_units,)``
- ``waveforms.npy``: mean waveform of each unit, shape ``(n_units, n_samples)``,
  ordered as ``brain_area['cluster_id']``
- ``lfp_{1,2,3}.npy``: LFP per brain area, shape ``(n_channels, n_samples)``
- ``trial_data.csv``: one row per trial
"""

from pathlib import Path

import numpy as np
import pandas as pd

from con2phys.config import Config, load_config
from con2phys.qc import presence_ratio

BRAIN_AREAS = (1, 2, 3)


def _mouse_folder(mouse_id: int, config: Config | None = None) -> Path:
    config = config or load_config()
    return config.data_path.joinpath(str(mouse_id))


def _concat_mice(loader, config: Config | None = None, **kwargs) -> pd.DataFrame:
    """Apply a per-mouse loader to all mice and concatenate the resulting dataframes."""
    config = config or load_config()
    return pd.concat([loader(mid, config=config, **kwargs) for mid in config.mouse_ids], ignore_index=True)


def load_units(mouse_id: int, config: Config | None = None) -> pd.DataFrame:
    """Load the unit (cluster) table of one mouse.

    Parameters
    ----------
    mouse_id : int
        Mouse identifier (folder name).
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.

    Returns
    -------
    pd.DataFrame
        One row per unit with columns ``mouse_id``, ``cluster_id``, ``brain_area``,
        ``n_spikes``, ``firing_rate`` (Hz, over the recording span), ``presence_ratio``
        (see :func:`con2phys.qc.presence_ratio`, bins of ``config.presence_ratio_bin_s``)
        and ``waveform`` (1-D array per unit).
    """
    config = config or load_config()
    folder = _mouse_folder(mouse_id, config)
    ba = np.load(folder.joinpath("brain_area.npy"), allow_pickle=True).item()
    waveforms = np.load(folder.joinpath("waveforms.npy"))
    spikes, clusters = load_spike_times(mouse_id, config)
    cids, counts = np.unique(clusters, return_counts=True)
    n_spikes = pd.Series(counts, index=cids).reindex(ba["cluster_id"], fill_value=0).to_numpy()
    duration = spikes[-1] - spikes[0]
    return pd.DataFrame(
        {
            "mouse_id": mouse_id,
            "cluster_id": ba["cluster_id"],
            "brain_area": ba["brain_area"],
            "n_spikes": n_spikes,
            "firing_rate": n_spikes / duration,
            "presence_ratio": presence_ratio(
                spikes, clusters, ba["cluster_id"], bin_size=config.presence_ratio_bin_s
            ),
            "waveform": list(waveforms),
        }
    )


def load_spike_times(mouse_id: int, config: Config | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load raw spike times and cluster ids of one mouse.

    Parameters
    ----------
    mouse_id : int
        Mouse identifier (folder name).
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.

    Returns
    -------
    spikes : np.ndarray
        Spike times in seconds, shape ``(n_spikes,)``.
    clusters : np.ndarray
        Cluster id of each spike, shape ``(n_spikes,)``.
    """
    folder = _mouse_folder(mouse_id, config)
    return np.load(folder.joinpath("spikes.npy")), np.load(folder.joinpath("clusters.npy"))


def load_spikes(mouse_id: int, config: Config | None = None) -> pd.DataFrame:
    """Load the spike table of one mouse, with the brain area of each spike.

    Parameters
    ----------
    mouse_id : int
        Mouse identifier (folder name).
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.

    Returns
    -------
    pd.DataFrame
        One row per spike with columns ``mouse_id``, ``time`` (s), ``cluster_id``
        and ``brain_area``.
    """
    folder = _mouse_folder(mouse_id, config)
    spikes, clusters = load_spike_times(mouse_id, config)
    ba = np.load(folder.joinpath("brain_area.npy"), allow_pickle=True).item()
    area_map = pd.Series(ba["brain_area"], index=ba["cluster_id"])
    return pd.DataFrame(
        {
            "mouse_id": mouse_id,
            "time": spikes,
            "cluster_id": clusters,
            "brain_area": area_map.reindex(clusters).to_numpy(),
        }
    )


def load_trials(mouse_id: int, config: Config | None = None) -> pd.DataFrame:
    """Load the trial table of one mouse.

    Parameters
    ----------
    mouse_id : int
        Mouse identifier (folder name).
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.

    Returns
    -------
    pd.DataFrame
        One row per trial with columns ``mouse_id``, ``trial``, ``variable_A``,
        ``variable_B``, ``variable_C``, ``trial_start``, ``stim_start``, ``outcome``,
        ``trial_end`` (times in s) and ``trial_duration`` (s).
    """
    file = _mouse_folder(mouse_id, config).joinpath("trial_data.csv")
    # utf-8-sig strips the byte-order mark present in the csv headers
    df = pd.read_csv(file, index_col=0, encoding="utf-8-sig")
    df.index.name = "trial"
    df = df.reset_index()
    df["trial_duration"] = df["trial_end"] - df["trial_start"]
    df.insert(0, "mouse_id", mouse_id)
    return df


def load_lfp(mouse_id: int, brain_area: int, config: Config | None = None, mmap: bool = True) -> np.ndarray:
    """Load the LFP of one brain area of one mouse.

    Parameters
    ----------
    mouse_id : int
        Mouse identifier (folder name).
    brain_area : int
        Brain area (1, 2 or 3).
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.
    mmap : bool
        If True, memory-map the file instead of reading it into RAM (files are ~0.5 GB).

    Returns
    -------
    np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``, sampled at ``config.fs_lfp``.
    """
    file = _mouse_folder(mouse_id, config).joinpath(f"lfp_{brain_area}.npy")
    return np.load(file, mmap_mode="r" if mmap else None)


def load_all_units(config: Config | None = None) -> pd.DataFrame:
    """Load and concatenate the unit tables of all mice, see :func:`load_units`."""
    return _concat_mice(load_units, config)


def load_all_spikes(config: Config | None = None) -> pd.DataFrame:
    """Load and concatenate the spike tables of all mice, see :func:`load_spikes`."""
    return _concat_mice(load_spikes, config)


def load_all_trials(config: Config | None = None) -> pd.DataFrame:
    """Load and concatenate the trial tables of all mice, see :func:`load_trials`."""
    return _concat_mice(load_trials, config)
