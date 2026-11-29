"""Pairwise cross-correlograms and rate-controlled spike interaction strength."""

import numpy as np
import pandas as pd
import spikeinterface as si
from scipy.stats import poisson
from spikeinterface.postprocessing import compute_correlograms

FS_SPIKES = 30_000  # Hz, sampling rate used to convert spike times (s) to samples for spikeinterface


def correlograms(
    spikes: np.ndarray, clusters: np.ndarray, cluster_ids: np.ndarray, window_ms: float, bin_ms: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute all auto- and cross-correlograms of a set of units with spikeinterface.

    Parameters
    ----------
    spikes : np.ndarray
        Spike times (s), shape ``(n_spikes,)``.
    clusters : np.ndarray
        Cluster id of each spike, shape ``(n_spikes,)``.
    cluster_ids : np.ndarray
        Units to include, defines the order of the output axes.
    window_ms : float
        Full CCG width (ms), lags span ``-window_ms / 2`` to ``window_ms / 2``.
    bin_ms : float
        Bin size (ms).

    Returns
    -------
    ccg : np.ndarray
        Spike counts, shape ``(n_units, n_units, n_bins)``; ``ccg[i, j]`` counts spikes of j
        at lag ``t_j - t_i`` around spikes of i.
    lags : np.ndarray
        Bin centers (ms), shape ``(n_bins,)``.
    """
    sel = np.isin(clusters, cluster_ids)
    sorting = si.NumpySorting.from_samples_and_labels(
        [np.round(spikes[sel] * FS_SPIKES).astype(np.int64)], [clusters[sel]], FS_SPIKES, unit_ids=cluster_ids
    )
    ccg, edges = compute_correlograms(sorting, window_ms=window_ms, bin_ms=bin_ms)
    return ccg, (edges[:-1] + edges[1:]) / 2


def pair_interactions(
    ccg: np.ndarray, lags: np.ndarray, window_ms: float, flank_ms: tuple[float, float]
) -> pd.DataFrame:
    """Rate-controlled interaction of each unit pair: CCG count within ``±window_ms`` vs. flank baseline.

    The expected count in the window is the mean count per bin at ``flank_ms[0] <= |lag| < flank_ms[1]``
    (both sides) times the number of window bins: this controls for firing rates and for co-modulation
    slower than the flanks.

    Parameters
    ----------
    ccg : np.ndarray
        Correlograms from :func:`correlograms`, shape ``(n_units, n_units, n_bins)``.
    lags : np.ndarray
        Bin centers (ms).
    window_ms : float
        Half-width of the interaction window (ms).
    flank_ms : tuple[float, float]
        Inner and outer absolute lags (ms) of the baseline flanks.

    Returns
    -------
    pd.DataFrame
        One row per unordered pair (``i < j``, indices into the units axis) with columns ``i``, ``j``,
        ``observed``, ``expected``, ``excess`` (observed / expected - 1) and ``p`` (two-sided Poisson).
    """
    i, j = np.triu_indices(ccg.shape[0], k=1)
    in_window = np.abs(lags) < window_ms
    in_flank = (np.abs(lags) >= flank_ms[0]) & (np.abs(lags) < flank_ms[1])
    observed = ccg[i, j][:, in_window].sum(axis=1)
    expected = ccg[i, j][:, in_flank].mean(axis=1) * in_window.sum()
    p = 2 * np.minimum(poisson.sf(observed - 1, expected), poisson.cdf(observed, expected))
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = observed / expected - 1
    return pd.DataFrame(
        {"i": i, "j": j, "observed": observed, "expected": expected, "excess": excess, "p": np.minimum(p, 1)}
    )
