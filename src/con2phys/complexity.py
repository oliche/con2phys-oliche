"""Lempel-Ziv complexity of binarised signals."""

import numpy as np
from numba import njit, prange
from scipy.signal import detrend, hilbert


@njit(cache=True)
def lz76(s: np.ndarray) -> int:
    """Lempel-Ziv (1976) complexity: number of distinct patterns in a binary sequence.

    Kaspar & Schuster (1987) algorithm.

    Parameters
    ----------
    s : np.ndarray
        Binary sequence (bool or int), shape ``(n,)``.

    Returns
    -------
    int
        Number of patterns met by an exhaustive left to right parsing.
    """
    n = s.size
    if n < 2:
        return n
    c, j, i, k, kmax = 1, 1, 0, 1, 1
    while True:
        if s[i + k - 1] == s[j + k - 1]:
            k += 1
            if j + k > n:
                c += 1
                break
        else:
            kmax = max(k, kmax)
            i += 1
            if i == j:
                c += 1
                j += kmax
                if j + 1 > n:
                    break
                i, k, kmax = 0, 1, 1
            else:
                k = 1
    return c


@njit(cache=True, parallel=True)
def lz76_rows(x: np.ndarray, n_shuffles: int = 1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lempel-Ziv complexity of every row of a binary matrix and of its shuffled copies.

    Rows are processed in parallel; the shuffles of row ``r`` are seeded with ``seed + r``, so results do not
    depend on the number of threads.

    Parameters
    ----------
    x : np.ndarray
        Binary sequences, shape ``(n_rows, n)``.
    n_shuffles : int
        Number of random permutations of each row; their mean complexity is the normalisation (same
        length and number of ones, no temporal structure).
    seed : int
        Random seed.

    Returns
    -------
    lz : np.ndarray
        Complexity of each row, shape ``(n_rows,)``.
    lz_shuffle : np.ndarray
        Mean complexity of the shuffled rows, shape ``(n_rows,)``.
    """
    lz, lz_shuffle = np.zeros(x.shape[0]), np.zeros(x.shape[0])
    for r in prange(x.shape[0]):
        np.random.seed(seed + r)  # per-thread generator in numba
        lz[r] = lz76(x[r])
        for _ in range(n_shuffles):
            lz_shuffle[r] += lz76(np.random.permutation(x[r])) / n_shuffles
    return lz, lz_shuffle


def binarize_amplitude(x: np.ndarray) -> np.ndarray:
    """Binarise signals by thresholding their Hilbert amplitude at its mean (Schartner et al. 2015).

    Parameters
    ----------
    x : np.ndarray
        Signals, shape ``(..., n_samples)``, linearly detrended along the last axis before the transform.

    Returns
    -------
    np.ndarray
        Boolean array, same shape as ``x``.
    """
    a = np.abs(hilbert(detrend(x, axis=-1), axis=-1))
    return a > a.mean(axis=-1, keepdims=True)


def phase_randomize(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Surrogate with the same amplitude spectrum and random Fourier phases, along the last axis.

    Parameters
    ----------
    x : np.ndarray
        Signals, shape ``(..., n_samples)``.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    np.ndarray
        Surrogate signals, same shape as ``x``.
    """
    f = np.fft.rfft(x, axis=-1)
    phase = rng.uniform(0, 2 * np.pi, f.shape)
    phase[..., 0] = 0  # keep the mean (and the Nyquist bin real)
    if x.shape[-1] % 2 == 0:
        phase[..., -1] = 0
    return np.fft.irfft(np.abs(f) * np.exp(1j * phase), n=x.shape[-1], axis=-1)
