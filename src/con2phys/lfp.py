"""LFP processing helpers."""

import numpy as np
from scipy.signal import welch


def power_spectrum(
    lfp: np.ndarray, fs: float, nperseg: int | None = None, reduce: str | None = "median"
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Welch power spectral density of an LFP.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)`` or ``(n_samples,)``.
    fs : float
        Sampling rate in Hz.
    nperseg : int | None
        Welch segment length in samples, defaults to 2 seconds.
    reduce : str | None
        If ``"median"`` or ``"mean"``, the channels are collapsed into a single trace
        before computing the spectrum. If None, one spectrum is returned per channel.

    Returns
    -------
    freqs : np.ndarray
        Frequencies in Hz, shape ``(n_freqs,)``.
    psd : np.ndarray
        Power spectral density, shape ``(n_freqs,)`` or ``(n_channels, n_freqs)``.
    """
    sig = np.asarray(lfp)
    if reduce is not None and sig.ndim == 2:
        sig = getattr(np, reduce)(sig, axis=0)
    return welch(sig, fs=fs, nperseg=nperseg or int(2 * fs), axis=-1)
