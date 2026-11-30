"""Spike-triggered population coupling across brain areas."""

import numpy as np
import scipy.signal


def population_coupling(
    spikes: np.ndarray,
    clusters: np.ndarray,
    cluster_ids: np.ndarray,
    population_ids: np.ndarray,
    lags: float = 0.08,
    bin_s: float = 0.001,
    lowpass_hz: float | None = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Spike-triggered average of a population rate, for each unit (Okun et al. 2015; Bimbard et al. 2025).

    Same definition as ``ephysatlas.cells.spike_triggered_population_coupling`` (ibleatools), except that the
    population is an arbitrary set of units (e.g. another brain area) rather than the units within a radius
    on the probe. With :math:`g(t)` the mean over population units of the mean-centred spike counts in bins
    of ``bin_s``, the coupling of unit :math:`i` at lag :math:`\tau` is
    :math:`100 \sum_{t \in spikes_i} g(t + \tau) / n_i`.

    Parameters
    ----------
    spikes : np.ndarray
        Spike times (s), shape ``(n_spikes,)``.
    clusters : np.ndarray
        Cluster id of each spike, shape ``(n_spikes,)``.
    cluster_ids : np.ndarray
        Units for which the coupling is computed, defines the order of the output rows.
    population_ids : np.ndarray
        Units forming the population. Should not overlap ``cluster_ids`` (a unit would be coupled to itself).
    lags : float
        Half-width of the lag window (s).
    bin_s : float
        Bin size (s).
    lowpass_hz : float | None
        Cutoff (Hz) of the zero-phase 3rd-order Butterworth low-pass applied to each coupling curve.

    Returns
    -------
    stpc : np.ndarray
        Coupling (%), shape ``(n_units, n_lags)``, NaN for units without spikes.
    tscale : np.ndarray
        Lags (s), shape ``(n_lags,)``: positive lags are population activity after the unit's spikes.
    """
    t0 = spikes.min()
    bins = ((spikes - t0) / bin_s).astype(np.int64)
    n_bins, n_lags = bins.max() + 1, int(round(lags / bin_s))
    in_pop = np.isin(clusters, population_ids)
    g = np.bincount(bins[in_pop], minlength=n_bins) / len(population_ids)
    g = (g - g.mean()).astype(np.float32)
    k = np.arange(-n_lags, n_lags + 1)
    stpc = np.full((len(cluster_ids), k.size), np.nan)
    for c, cid in enumerate(cluster_ids):
        b = bins[clusters == cid]
        b = b[(b >= n_lags) & (b < n_bins - n_lags)]
        if b.size:
            sta = sum(g[b[s : s + 100_000, np.newaxis] + k].sum(axis=0, dtype=np.float64)
                      for s in range(0, b.size, 100_000))  # fmt: skip
            stpc[c] = 100 * sta / b.size
    if lowpass_hz is not None:
        sos = scipy.signal.butter(3, lowpass_hz, "lp", fs=1 / bin_s, output="sos")
        ok = np.all(np.isfinite(stpc), axis=1)
        stpc[ok] = scipy.signal.sosfiltfilt(sos, stpc[ok], axis=1)
    return stpc, k * bin_s
