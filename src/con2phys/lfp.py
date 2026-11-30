"""LFP processing helpers."""

import numpy as np
import scipy.fft
from ibldsp.fourier import fshift
from scipy.signal import butter, sosfreqz, welch

ADC_PERIOD = 12  # number of channels sampled sequentially by the same ADC
NP1_LFP_FILTER = (0.5, 500)  # Hz, NP1 LFP band analog filters: first-order high-pass and low-pass corners
NP1_LFP_DELAY = 572.4e-6  # s, average hardware delay of the NP1 LFP band (the LFP is late by this amount)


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


def channel_delays(
    lfp: np.ndarray, fs: float, band: tuple[float, float] = (10, 80), ns: int = 1000, nseg: int = 300
) -> np.ndarray:
    """Estimate the time delay between adjacent channels from the phase of their cross-spectrum.

    The cross-spectrum of each pair of adjacent channels is averaged over ``nseg`` Hanning-tapered
    segments spread over the recording. The delay is the slope of a phase regression through the
    origin, weighted by ``coherence / (1 - coherence)``, within ``band``.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``, may be a memmap.
    fs : float
        Sampling rate in Hz.
    band : tuple[float, float]
        Frequency band (Hz) used for the phase regression.
    ns : int
        Segment length in samples.
    nseg : int
        Number of segments.

    Returns
    -------
    np.ndarray
        Delay of channel ``i + 1`` relative to channel ``i`` in samples (positive: lagging),
        shape ``(n_channels - 1,)``.
    """
    f = scipy.fft.rfftfreq(ns, 1 / fs)
    ib = (f >= band[0]) & (f <= band[1])
    sxy, pxx = 0, 0
    for s in np.linspace(0, lfp.shape[1] - ns, nseg).astype(int):
        x = scipy.fft.rfft(np.asarray(lfp[:, s : s + ns]) * np.hanning(ns), axis=-1)[:, ib]
        sxy = sxy + x[1:] * np.conj(x[:-1])
        pxx = pxx + np.abs(x) ** 2
    coh = np.abs(sxy) ** 2 / (pxx[1:] * pxx[:-1])
    w, omega = coh / (1 - coh), 2 * np.pi * f[ib] / fs
    return -np.sum(w * omega * np.angle(sxy), axis=1) / np.sum(w * omega**2, axis=1)


def adc_cycle(delays: np.ndarray, period: int = ADC_PERIOD) -> np.ndarray:
    """Infer the position of each channel in the ADC sampling cycle from adjacent-channel delays.

    The expected delay pattern is a sawtooth: +1 step between consecutive channels of a cycle and
    ``-(period - 1)`` steps at each cycle reset. The cycle offset best correlated with the measured
    delays is selected.

    Parameters
    ----------
    delays : np.ndarray
        Adjacent-channel delays, see :func:`channel_delays`, shape ``(n_channels - 1,)``.
    period : int
        Number of channels per ADC cycle.

    Returns
    -------
    np.ndarray
        Position of each channel in the sampling cycle (0 to ``period - 1``), shape ``(n_channels,)``.
    """
    k = np.arange(delays.size + 1)
    cycles = [(k + o) % period for o in range(period)]
    return cycles[np.argmax([np.dot(np.diff(c), delays) for c in cycles])]


def adc_step(delays: np.ndarray, cycle: np.ndarray) -> float:
    """Estimate the delay between consecutive channels of an ADC cycle.

    Least-squares fit of the adjacent-channel delays with a sawtooth (``np.diff(cycle)``: +1 within
    a cycle, ``-(period - 1)`` at resets) plus a constant absorbing the spatial propagation delay.

    Parameters
    ----------
    delays : np.ndarray
        Adjacent-channel delays in samples, see :func:`channel_delays`, shape ``(n_channels - 1,)``.
    cycle : np.ndarray
        Position of each channel in the sampling cycle, see :func:`adc_cycle`.

    Returns
    -------
    float
        Delay step in samples.
    """
    design = np.c_[np.ones(delays.size), np.diff(cycle)]
    return np.linalg.lstsq(design, delays, rcond=None)[0][1]


def adc_correct(lfp: np.ndarray, cycle: np.ndarray, step: float) -> np.ndarray:
    """Realign channels sampled sequentially, by a fractional shift in the frequency domain.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``.
    cycle : np.ndarray
        Position of each channel in the sampling cycle, see :func:`adc_cycle`.
    step : float
        Delay between consecutive channels of a cycle, in samples.

    Returns
    -------
    np.ndarray
        Realigned LFP, same shape as ``lfp``.
    """
    return fshift(np.asarray(lfp), -cycle * step, axis=-1)


def bipolar(lfp: np.ndarray, fs: float) -> np.ndarray:
    """Bipolar derivation (difference of adjacent channels) after correction of the ADC sampling shift.

    The ADC step is fitted on the dataset itself, see :func:`channel_delays`, :func:`adc_cycle` and
    :func:`adc_step`.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``.
    fs : float
        Sampling rate in Hz.

    Returns
    -------
    np.ndarray
        Bipolar traces, shape ``(n_channels - 1, n_samples)``.
    """
    delays = channel_delays(lfp, fs)
    cycle = adc_cycle(delays)
    return np.diff(adc_correct(lfp, cycle, adc_step(delays, cycle)), axis=0)


def epoch_spectra(lfp: np.ndarray, fs: float, n_epochs: int, ns: int) -> tuple[np.ndarray, np.ndarray]:
    """Hanning-tapered Fourier transform of epochs evenly spread over the recording.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``.
    fs : float
        Sampling rate in Hz.
    n_epochs : int
        Number of epochs.
    ns : int
        Epoch length in samples.

    Returns
    -------
    freqs : np.ndarray
        Frequencies in Hz, shape ``(n_freqs,)``.
    x : np.ndarray
        Fourier coefficients, shape ``(n_epochs, n_channels, n_freqs)``, complex64.
    """
    starts = np.linspace(0, lfp.shape[1] - ns, n_epochs).astype(int)
    epochs = np.stack([lfp[:, s : s + ns] for s in starts])
    epochs = epochs - epochs.mean(axis=-1, keepdims=True)
    x = scipy.fft.rfft(epochs * np.hanning(ns), axis=-1).astype(np.complex64)
    return scipy.fft.rfftfreq(ns, 1 / fs), x


def coherence(xa: np.ndarray, xb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude-squared coherence and weighted phase lag index between two sets of channels.

    The weighted phase lag index (wPLI, Vinck et al. 2011) only uses the imaginary part of the
    cross-spectrum: it is insensitive to zero-lag coupling (volume conduction, common reference).

    Parameters
    ----------
    xa, xb : np.ndarray
        Fourier coefficients from :func:`epoch_spectra`, shapes ``(n_epochs, n_a, n_freqs)`` and
        ``(n_epochs, n_b, n_freqs)``.

    Returns
    -------
    coh : np.ndarray
        Coherence of every channel pair, shape ``(n_a, n_b, n_freqs)``.
    wpli : np.ndarray
        wPLI of every channel pair, shape ``(n_a, n_b, n_freqs)``.
    """
    paa, pbb = np.mean(np.abs(xa) ** 2, axis=0), np.mean(np.abs(xb) ** 2, axis=0)
    coh = np.zeros((xa.shape[1], *pbb.shape))
    wpli = np.zeros_like(coh)
    for k in range(xa.shape[1]):
        s = xa[:, k, np.newaxis, :] * np.conj(xb)  # (n_epochs, n_b, n_freqs)
        coh[k] = np.abs(s.mean(axis=0)) ** 2 / (paa[k] * pbb)
        with np.errstate(invalid="ignore"):  # 0 / 0 at DC and Nyquist, where the cross-spectrum is real
            wpli[k] = np.abs(s.imag.mean(axis=0)) / np.abs(s.imag).mean(axis=0)
    return coh, wpli


def np1_lfp_response(
    freqs: np.ndarray,
    hp: float = NP1_LFP_FILTER[0],
    lp: float = NP1_LFP_FILTER[1],
    delay: float = NP1_LFP_DELAY,
) -> np.ndarray:
    """Complex frequency response of the NP1 LFP band hardware.

    Cascade of a first-order (RC) high-pass at ``hp`` (design 0.5 Hz, tolerance 0.1-1 Hz), a first-order
    low-pass at ``lp`` and a pure delay. At theta the high-pass advances the phase by ``arctan(hp / f)``
    (7 deg at 4 Hz) and the delay retards it by ``360 f delay`` (1.4 deg at 7 Hz).

    Parameters
    ----------
    freqs : np.ndarray
        Frequencies in Hz.
    hp, lp : float
        High-pass and low-pass corner frequencies in Hz.
    delay : float
        Delay of the LFP in s.

    Returns
    -------
    np.ndarray
        Complex response, same shape as ``freqs``.
    """
    jf = 1j * np.asarray(freqs)
    return jf / (jf + hp) / (1 + jf / lp) * np.exp(-2j * np.pi * np.asarray(freqs) * delay)


def band_phase(
    lfp: np.ndarray, fs: float, band: tuple[float, float], hardware: bool = False, order: int = 3
) -> np.ndarray:
    """Instantaneous phase in a frequency band: angle of the analytic signal of the band-passed LFP.

    Everything is done with one FFT per channel: zero-phase Butterworth band-pass (squared magnitude,
    equivalent to ``sosfiltfilt``), optional removal of the phase of the NP1 hardware (all-pass
    inverse of :func:`np1_lfp_response`, the gain is left untouched) and Hilbert transform.

    Parameters
    ----------
    lfp : np.ndarray
        LFP traces, shape ``(n_channels, n_samples)``.
    fs : float
        Sampling rate in Hz.
    band : tuple[float, float]
        Band-pass corners in Hz.
    hardware : bool
        If True, undo the phase shift of the NP1 LFP band hardware (filters and delay).
    order : int
        Butterworth order (applied forward and backward).

    Returns
    -------
    np.ndarray
        Phase in radians, shape ``(n_channels, n_samples)``, float32.
    """
    ns = lfp.shape[-1]
    freqs = scipy.fft.rfftfreq(ns, 1 / fs)
    _, h = sosfreqz(butter(order, band, btype="bandpass", fs=fs, output="sos"), worN=freqs, fs=fs)
    gain = np.abs(h) ** 2
    if hardware:
        gain = gain * np.exp(-1j * np.angle(np1_lfp_response(freqs)))
    gain[1:] *= 2  # analytic signal: positive frequencies doubled, negative ones zeroed
    phase = np.zeros(lfp.shape, dtype=np.float32)
    for k in range(lfp.shape[0]):
        x = scipy.fft.rfft(lfp[k]) * gain
        phase[k] = np.angle(scipy.fft.ifft(x, n=ns))  # rfft bins only = positive half of the spectrum
    return phase
