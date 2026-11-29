"""Long autocorrelograms with log-spaced lags and intrinsic timescale fits.

``log_acg`` is adapted from ``ephysatlas.cells.compute_log_acg`` (ibleatools), vendored to avoid its
dependency footprint, and extended to restrict the ACG to epochs.
"""

import numpy as np
import phylib.stats
from scipy.optimize import curve_fit

FS_SPIKES = 30_000  # Hz, sampling rate used by phylib to discretise spike times (s)


def log_acg(
    spikes: np.ndarray,
    clusters: np.ndarray,
    cluster_ids: np.ndarray,
    epochs: np.ndarray | None = None,
    bin_size: float = 1 / FS_SPIKES,
    win_size: float = 2.0,
    n_log_bins: int = 64,
    log_trim: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalised one-sided autocorrelograms on log-spaced lags, one per unit.

    The ACG is computed with phylib on a linear grid of ``bin_size`` within each epoch (no pair spans two
    epochs), summed over epochs, then summed into log-spaced bins between ``log_trim`` and ``win_size``.
    It is normalised by the pair count expected at lag ``t`` for a Poisson process of the same rate,
    ``rate ** 2 * sum_e max(T_e - t, 0)`` per unit lag, which corrects for the epoch edges:
    1 means no temporal correlation.

    Parameters
    ----------
    spikes : np.ndarray
        Spike times (s), shape ``(n_spikes,)``.
    clusters : np.ndarray
        Cluster id of each spike, shape ``(n_spikes,)``.
    cluster_ids : np.ndarray
        Units to include, defines the order of the output rows.
    epochs : np.ndarray | None
        Start and end times (s), shape ``(n_epochs, 2)``; the recording span (first to last spike) if None.
    bin_size : float
        Linear bin resolution (s), one sample by default; log bins must span several linear bins.
    win_size : float
        Maximum lag (s).
    n_log_bins : int
        Number of log-spaced output bins between ``log_trim`` and ``win_size``.
    log_trim : float
        First lag (s) of the output, excludes the refractory period.

    Returns
    -------
    acg : np.ndarray
        Normalised ACG, shape ``(n_units, n_log_bins)``; NaN rows for units with < 2 spikes in the epochs.
    counts : np.ndarray
        Spike pair counts per log bin, shape ``(n_units, n_log_bins)``, for Poisson error estimates.
    lags : np.ndarray
        Geometric centres of the log bins (s), shape ``(n_log_bins,)``.
    """
    epochs = np.array([[spikes[0], spikes[-1]]]) if epochs is None else np.atleast_2d(epochs)
    t_lin = np.arange(int(win_size / bin_size) + 1) * bin_size
    edges = np.geomspace(log_trim, win_size, n_log_bins + 1)
    lags = np.sqrt(edges[:-1] * edges[1:])
    idx = np.searchsorted(edges, t_lin, side="right") - 1
    valid = (idx >= 0) & (idx < n_log_bins)
    durations = np.diff(epochs, axis=1)[:, 0]
    exposure = np.clip(durations[:, np.newaxis] - lags, 0, None).sum(axis=0)  # sum_e max(T_e - t, 0)
    acg, counts = np.full((2, len(cluster_ids), n_log_bins), np.nan)
    for k, cid in enumerate(cluster_ids):
        st = spikes[clusters == cid]
        lin, n = np.zeros(t_lin.size), 0
        for t0, t1 in epochs:
            s = st[(st >= t0) & (st <= t1)]
            n += s.size
            if s.size > 1:
                lin += phylib.stats.correlograms(
                    s, np.zeros(s.size, dtype=int), np.array([0]), sample_rate=FS_SPIKES,
                    bin_size=bin_size, window_size=2 * win_size, symmetrize=False,
                ).squeeze()[: t_lin.size]  # fmt: skip
        if n < 2:
            continue
        counts[k] = np.bincount(idx[valid], weights=lin[valid], minlength=n_log_bins)
        acg[k] = counts[k] / np.diff(edges) / ((n / durations.sum()) ** 2 * exposure)
    return acg, counts, lags


def fit_timescale(
    acg: np.ndarray, counts: np.ndarray, lags: np.ndarray, peak_max: float = 0.1
) -> tuple[float, float, float, float]:
    """Fit an exponential decay ``a * exp(-(t - t_peak) / tau) + b`` to an ACG from its peak onwards.

    The peak is searched at lags ``<= peak_max``; the fit is weighted by Poisson errors of the pair counts.

    Parameters
    ----------
    acg : np.ndarray
        Normalised ACG from :func:`log_acg`, shape ``(n_log_bins,)``.
    counts : np.ndarray
        Spike pair counts per log bin, shape ``(n_log_bins,)``.
    lags : np.ndarray
        Lags (s), shape ``(n_log_bins,)``.
    peak_max : float
        Maximum lag (s) of the peak.

    Returns
    -------
    tau : float
        Decay timescale (s); NaN if the fit fails.
    a, b : float
        Amplitude and offset of the fit.
    t_peak : float
        Lag of the peak (s).
    """
    ipk = np.nanargmax(np.where(lags <= peak_max, acg, -np.inf))
    t, y = lags[ipk:] - lags[ipk], acg[ipk:]
    sigma = np.maximum(y, 1e-3) / np.sqrt(np.maximum(counts[ipk:], 1))  # Poisson: sd / y = 1 / sqrt(counts)
    try:
        (a, tau, b), _ = curve_fit(
            lambda t, a, tau, b: a * np.exp(-t / tau) + b, t, y, p0=(max(y[0] - y[-1], 1e-3), 0.05, y[-1]),
            sigma=sigma, bounds=([0, 1e-4, 0], [np.inf, 10, np.inf]),
        )  # fmt: skip
    except RuntimeError:
        return np.nan, np.nan, np.nan, lags[ipk]
    return tau, a, b, lags[ipk]
