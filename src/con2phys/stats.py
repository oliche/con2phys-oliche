"""Statistics helpers shared across questions."""

import numpy as np


def cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d for two independent samples, using the pooled standard deviation.

    Parameters
    ----------
    x, y : np.ndarray
        Samples, shapes ``(n_x,)`` and ``(n_y,)``.

    Returns
    -------
    float
        ``(mean(x) - mean(y)) / s_pooled``.
    """
    nx, ny = len(x), len(y)
    s_pooled = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / s_pooled
