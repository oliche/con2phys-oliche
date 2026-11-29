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
        Spike counts, shape ``(n_units, n_units, n_bins)``; ``ccg[i, j]`` counts spike pairs at lag
        ``t_i - t_j`` (spikeinterface convention): positive lags are spikes of j preceding spikes of i.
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


def hollowed_baseline(
    ccg: np.ndarray, bin_ms: float, sigma_ms: float = 10, hollow: float = 0.6
) -> np.ndarray:
    """Slow CCG baseline: convolution with a partially hollowed Gaussian (Stark & Abeles 2009).

    The central kernel weight is reduced by ``hollow`` so that a sharp peak or trough does not inflate
    its own baseline. Edges are reflected.

    Parameters
    ----------
    ccg : np.ndarray
        Correlograms, lags along the last axis.
    bin_ms : float
        Bin size (ms).
    sigma_ms : float
        Standard deviation of the Gaussian kernel (ms).
    hollow : float
        Fraction removed from the central kernel weight.

    Returns
    -------
    np.ndarray
        Expected counts, same shape as ``ccg``.
    """
    half = int(np.ceil(3 * sigma_ms / bin_ms))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) * bin_ms / sigma_ms) ** 2)
    kernel[half] *= 1 - hollow
    kernel /= kernel.sum()
    padded = np.concatenate([ccg[..., half:0:-1], ccg, ccg[..., -2 : -half - 2 : -1]], axis=-1)
    return np.apply_along_axis(np.convolve, -1, padded, kernel, mode="valid")


def _poisson_excess(n: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """P(N >= n) for N ~ Poisson(lam), with continuity correction (half weight on N = n)."""
    return poisson.sf(n, lam) + 0.5 * poisson.pmf(n, lam)


def monosynaptic_connections(
    ccg: np.ndarray,
    lags: np.ndarray,
    window_ms: tuple[float, float],
    alpha: float,
    zero_ms: float = 0.5,
    **kwargs,
) -> pd.DataFrame:
    """Detect putative excitatory and inhibitory monosynaptic connections from cross-correlograms.

    For each ordered pair ``i -> j`` (spikes of j after spikes of i), the causal window
    ``window_ms[0] <= lag <= window_ms[1]`` is tested bin by bin (Stark & Abeles 2009; English et al. 2017):

    - against the slow baseline of :func:`hollowed_baseline` (``p_fast``, Poisson with continuity correction);
    - against the anti-causal side (``p_causal``): the max (excitation) or min (inhibition) count of the
      mirror window ``-window_ms``, which rejects symmetric co-modulation such as shared input.

    A bin is significant when both p values are below ``alpha`` Bonferroni-corrected over the window bins.
    A pair is excitatory (inhibitory) if any bin shows a significant excess (deficit); if both, the
    strongest deviation wins. The effect must also be transient: its extreme relative deviation from baseline
    must exceed any deviation of the same sign in the following window of equal width, which rejects slow
    asymmetric modulation (a deficit or excess that keeps growing past the window).

    Parameters
    ----------
    ccg : np.ndarray
        Correlograms from :func:`correlograms` (spikeinterface lag convention), shape
        ``(n_units, n_units, n_bins)``, lags symmetric.
    lags : np.ndarray
        Bin centers (ms).
    window_ms : tuple[float, float]
        Causal lag window (ms) where a monosynaptic effect is expected.
    alpha : float
        Family-wise error rate per ordered pair and per sign of the effect.
    zero_ms : float
        Half-width (ms) of the zero-lag window used for the ``sync`` column.
    **kwargs
        Passed to :func:`hollowed_baseline`.

    Returns
    -------
    pd.DataFrame
        One row per ordered pair ``i != j`` (indices into the units axis) with columns ``i`` (presynaptic),
        ``j`` (postsynaptic), ``observed`` and ``expected`` counts in the window, ``effect``
        (observed / expected - 1 at the most deviant bin), ``connection`` ("E", "I" or "") and ``sync``
        (zero-lag count / baseline: large values flag the same neuron split into two units).
    """
    i, j = np.where(~np.eye(ccg.shape[0], dtype=bool))
    width = window_ms[1] - window_ms[0]
    ccg = ccg.swapaxes(0, 1)  # now ccg[i, j] at lag t_j - t_i: positive lags = spikes of j after spikes of i
    bin_ms = lags[1] - lags[0]
    causal = (lags >= window_ms[0]) & (lags <= window_ms[1])
    anti = (lags <= -window_ms[0]) & (lags >= -window_ms[1])
    after = (lags > window_ms[1]) & (lags <= window_ms[1] + width)
    x, baseline = ccg[i, j], hollowed_baseline(ccg[i, j], bin_ms, **kwargs)
    zero = np.abs(lags) < zero_ms
    with np.errstate(divide="ignore", invalid="ignore"):
        sync = x[:, zero].sum(axis=1) / baseline[:, zero].sum(axis=1)
        deviation_after = x[:, after] / baseline[:, after] - 1
    counts, baseline, mirror = x[:, causal], baseline[:, causal], x[:, anti]
    threshold = alpha / causal.sum()
    p_fast = _poisson_excess(counts, baseline)
    p_causal_exc = _poisson_excess(counts, mirror.max(axis=1, keepdims=True))
    p_causal_inh = 1 - _poisson_excess(counts, mirror.min(axis=1, keepdims=True))
    exc = (p_fast < threshold) & (p_causal_exc < threshold)
    inh = (1 - p_fast < threshold) & (p_causal_inh < threshold)
    with np.errstate(divide="ignore", invalid="ignore"):
        deviation = counts / baseline - 1
    k = np.abs(np.where(exc | inh, deviation, 0)).argmax(axis=1)
    effect = np.take_along_axis(deviation, k[:, np.newaxis], axis=1)[:, 0]
    is_exc = exc.any(axis=1) & (effect > 0) & (effect > deviation_after.max(axis=1))
    is_inh = inh.any(axis=1) & (effect < 0) & (effect < deviation_after.min(axis=1))
    connection = np.where(is_exc, "E", np.where(is_inh, "I", ""))
    return pd.DataFrame({
        "i": i, "j": j, "observed": counts.sum(axis=1), "expected": baseline.sum(axis=1),
        "effect": effect, "connection": connection, "sync": sync,
    })  # fmt: skip
