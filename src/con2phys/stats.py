"""Statistics helpers shared across questions."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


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


def mixed_model_levels(
    df: pd.DataFrame, value: str, level: str, group: str = "mouse_id"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean per level and pairwise contrasts from a linear mixed model.

    Model ``value ~ 0 + C(level)`` with a random intercept per ``group`` and a variance component per
    ``group`` x ``level`` (recording), so that samples of the same recording are not treated as independent.

    Parameters
    ----------
    df : pd.DataFrame
        One row per sample.
    value : str
        Column of the dependent variable.
    level : str
        Column of the factor of interest (e.g. brain area pair).
    group : str
        Column of the grouping factor (mouse).

    Returns
    -------
    means : pd.DataFrame
        Indexed by level, columns ``n``, ``mean``, ``ci_low``, ``ci_high`` (95% C.I.) and ``p`` (Wald test of
        the mean against 0).
    contrasts : pd.DataFrame
        Indexed by ``"a - b"``, columns ``diff``, ``p`` (Wald test) and ``cohen_d``.
    """
    fit = smf.mixedlm(
        f"{value} ~ 0 + C({level})", df, groups=df[group], re_formula="1",
        vc_formula={"recording": f"0 + C({level})"},
    ).fit()  # fmt: skip
    levels = sorted(df[level].unique())
    ci = fit.conf_int()
    x = {a: df.loc[df[level] == a, value] for a in levels}
    means = pd.DataFrame(
        {"n": [len(x[a]) for a in levels], "mean": fit.params.iloc[: len(levels)].to_numpy(),
         "ci_low": ci.iloc[: len(levels), 0].to_numpy(), "ci_high": ci.iloc[: len(levels), 1].to_numpy(),
         "p": fit.pvalues.iloc[: len(levels)].to_numpy()},
        index=pd.Index(levels, name=level),
    )  # fmt: skip
    contrasts = {}
    for i, a in enumerate(levels):
        for j, b in list(enumerate(levels))[i + 1 :]:
            r = np.zeros((1, fit.k_fe))
            r[0, [i, j]] = 1, -1
            contrasts[f"{a} - {b}"] = {
                "diff": fit.params.iloc[i] - fit.params.iloc[j], "p": fit.t_test(r).pvalue,
                "cohen_d": cohen_d(x[a], x[b]),
            }  # fmt: skip
    return means, pd.DataFrame(contrasts).T
