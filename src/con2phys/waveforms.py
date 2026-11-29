"""Spike waveform features."""

import numpy as np
import pandas as pd
from ibldsp.waveforms import compute_spike_features


def waveform_features(units: pd.DataFrame, fs: float = 30000) -> pd.DataFrame:
    """Compute single-channel waveform features of each unit with ``ibldsp.waveforms``.

    Parameters
    ----------
    units : pd.DataFrame
        Unit table with a ``waveform`` column (1-D mean waveform per unit), see
        :func:`con2phys.io.load_units`.
    fs : float
        Waveform sampling rate in Hz.

    Returns
    -------
    pd.DataFrame
        ``units`` with the ``ibldsp`` features appended (same index). In ``ibldsp`` naming, the
        ``peak`` is the main (negative) deflection and the ``trough`` the following repolarisation
        maximum, so the spike width is ``peak_to_trough_duration`` (s).
    """
    # ibldsp expects (n_waveforms, n_samples, n_channels)
    wav = np.stack(units["waveform"].to_numpy())[:, :, np.newaxis]
    features = compute_spike_features(wav, fs=fs).drop(columns="peak_trace_idx")
    return pd.concat([units, features.set_index(units.index)], axis=1)
