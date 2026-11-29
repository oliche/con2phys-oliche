"""Single-unit quality metrics."""

import numpy as np
import pandas as pd


def presence_ratio(
    spikes: np.ndarray, clusters: np.ndarray, cluster_ids: np.ndarray, bin_size: float = 60.0
) -> np.ndarray:
    """Compute the presence ratio of each unit.

    The recording span (first to last spike across all units) is split into bins of
    ``bin_size`` seconds; the presence ratio is the fraction of bins containing at least
    one spike of the unit. Same definition as SpikeInterface ``compute_presence_ratios``.

    Parameters
    ----------
    spikes : np.ndarray
        Spike times in seconds, shape ``(n_spikes,)``.
    clusters : np.ndarray
        Cluster id of each spike, shape ``(n_spikes,)``.
    cluster_ids : np.ndarray
        Cluster ids for which to compute the metric, shape ``(n_units,)``.
    bin_size : float
        Bin duration in seconds. The last incomplete bin is merged into the previous one.

    Returns
    -------
    np.ndarray
        Presence ratio in [0, 1] of each unit, shape ``(n_units,)``.
    """
    t0 = spikes.min()
    n_bins = max(int((spikes.max() - t0) // bin_size), 1)
    ibin = np.minimum(((spikes - t0) // bin_size).astype(int), n_bins - 1)
    iunit = pd.Index(cluster_ids).get_indexer(clusters)
    valid = iunit >= 0  # spikes from clusters absent from cluster_ids
    occupied = np.zeros((len(cluster_ids), n_bins), dtype=bool)
    occupied[iunit[valid], ibin[valid]] = True
    return occupied.mean(axis=1)
