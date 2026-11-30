"""Sharp-wave ripple (SWR) detection on multichannel LFP."""

import numpy as np
import pandas as pd
import scipy.fft
from scipy.ndimage import find_objects, gaussian_filter1d, label
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import poisson


def ripple_band(
    lfp: np.ndarray, fs: float, band: tuple[float, float] = (120, 220), order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``.
    fs : float
        Sampling rate in Hz.
    band : tuple[float, float]
        Pass band in Hz.
    order : int
        Filter order (doubled by the forward-backward pass).

    Returns
    -------
    np.ndarray
        Band-passed traces (float32), same shape as ``lfp``.
    """
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(lfp, dtype=np.float32), axis=-1).astype(np.float32)


def ripple_zscore(filtered: np.ndarray, fs: float, smooth_s: float = 0.004) -> np.ndarray:
    """Robust z-score of the smoothed Hilbert envelope, per channel.

    z = (envelope - median) / (1.4826 * MAD), so that 1 unit is one standard deviation for
    Gaussian noise and the ripples themselves barely bias the scale.

    Parameters
    ----------
    filtered : np.ndarray
        Band-passed traces, shape ``(n_channels, n_samples)``.
    fs : float
        Sampling rate in Hz.
    smooth_s : float
        Standard deviation of the Gaussian smoothing kernel of the envelope (s).

    Returns
    -------
    np.ndarray
        Robust z-scored envelope (float32), same shape as ``filtered``.
    """
    n = filtered.shape[-1]
    env = np.abs(hilbert(filtered, N=scipy.fft.next_fast_len(n), axis=-1)[..., :n]).astype(np.float32)
    env = gaussian_filter1d(env, smooth_s * fs, axis=-1)
    med = np.median(env, axis=-1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(env - med), axis=-1, keepdims=True)
    return (env - med) / mad


def _intervals(mask: np.ndarray) -> np.ndarray:
    """Start (inclusive) and stop (exclusive) indices of the True runs of a 1-D boolean array."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.c_[np.flatnonzero(d == 1), np.flatnonzero(d == -1)]


def detect_ripples(
    z: np.ndarray,
    fs: float,
    low: float = 3.0,
    high: float = 5.0,
    min_duration: float = 0.02,
    max_duration: float = 0.3,
    merge_gap: float = 0.015,
    min_channels: int = 3,
) -> pd.DataFrame:
    """Detect ripple events by hysteresis thresholding of a multichannel z-scored envelope.

    On each channel, candidate segments are runs above ``low`` that reach ``high``. Segments overlapping
    in time on adjacent channels are connected (2-D connected components, channels x time), and only
    components spanning at least ``min_channels`` contiguous channels are kept. Kept components
    overlapping in time form one event, and events separated by less than ``merge_gap`` are merged.
    Events are then kept if their duration lies within ``[min_duration, max_duration]``. Channels to
    exclude (e.g. bad channels) can be given a z of 0: they never pass and break the contiguity.

    Parameters
    ----------
    z : np.ndarray
        Robust z-scored envelope, see :func:`ripple_zscore`, shape ``(n_channels, n_samples)``.
    fs : float
        Sampling rate in Hz.
    low : float
        Edge threshold (robust SD).
    high : float
        Peak threshold (robust SD).
    min_duration, max_duration : float
        Accepted event duration range (s).
    merge_gap : float
        Events separated by less than this gap (s) are merged.
    min_channels : int
        Minimum number of contiguous channels spanned by an event.

    Returns
    -------
    pd.DataFrame
        One row per event with columns ``start``, ``stop``, ``peak`` (s), ``duration`` (s),
        ``peak_z``, ``peak_channel`` and ``n_channels`` (number of channels within the event).
    """
    accepted = np.zeros(z.shape, dtype=bool)
    for ch, zc in enumerate(z):
        for i0, i1 in _intervals(zc > low):
            if zc[i0:i1].max() > high:
                accepted[ch, i0:i1] = True
    labels, _ = label(accepted, structure=np.ones((3, 3)))
    for i, sl in enumerate(find_objects(labels), start=1):
        if sl[0].stop - sl[0].start < min_channels:
            accepted[sl][labels[sl] == i] = False
    columns = ["start", "stop", "peak", "duration", "peak_z", "peak_channel", "n_channels"]
    events = _intervals(accepted.any(axis=0))
    if events.size == 0:
        return pd.DataFrame(columns=columns)
    # merge events closer than merge_gap
    gaps = events[1:, 0] - events[:-1, 1]
    new = np.r_[True, gaps >= merge_gap * fs]
    events = np.c_[events[new, 0], events[np.r_[new[1:], True], 1]]
    rows = []
    for i0, i1 in events:
        zz = z[:, i0:i1]
        ch, imax = np.unravel_index(np.argmax(zz), zz.shape)
        rows.append(dict(
            start=i0 / fs, stop=i1 / fs, peak=(i0 + imax) / fs, duration=(i1 - i0) / fs,
            peak_z=zz[ch, imax], peak_channel=ch, n_channels=int(accepted[:, i0:i1].any(axis=1).sum()),
        ))  # fmt: skip
    df = pd.DataFrame(rows)
    return df[df.duration.between(min_duration, max_duration)].reset_index(drop=True)


def event_spike_modulation(
    peaks: np.ndarray,
    spike_times: np.ndarray,
    center: float = 0.025,
    flanks: tuple[float, float] = (0.25, 0.5),
) -> pd.DataFrame:
    """Test the increase of (multi-unit) spiking at each event against the event's own flanks.

    Spikes within ``|t| < center`` of the event peak are compared to the count expected from the
    rate in the flanks ``flanks[0] < |t| < flanks[1]``, with a one-sided Poisson test.

    Parameters
    ----------
    peaks : np.ndarray
        Event peak times (s), shape ``(n_events,)``.
    spike_times : np.ndarray
        Spike times (s) of the pooled units, shape ``(n_spikes,)``.
    center : float
        Half-width of the central window (s).
    flanks : tuple[float, float]
        Inner and outer distance of the flank windows to the peak (s).

    Returns
    -------
    pd.DataFrame
        One row per event with ``n_center`` (spike count in the central window), ``expected``
        (count expected from the flank rate) and ``p`` (Poisson probability of at least ``n_center``).
    """
    st = np.sort(spike_times)

    def count(a, b):
        return np.searchsorted(st, peaks + b) - np.searchsorted(st, peaks + a)

    n_center = count(-center, center)
    n_flanks = count(-flanks[1], -flanks[0]) + count(flanks[0], flanks[1])
    expected = n_flanks * center / (flanks[1] - flanks[0])
    return pd.DataFrame(dict(n_center=n_center, expected=expected, p=poisson.sf(n_center - 1, expected)))
