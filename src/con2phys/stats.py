"""Statistics helpers shared across questions."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit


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
    df: pd.DataFrame,
    value: str,
    level: str,
    group: str = "mouse_id",
    recording: bool = True,
    covariates: list[str] | None = None,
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
    recording : bool
        If False, omit the ``group`` x ``level`` variance component (one sample per recording).
    covariates : list[str] | None
        Columns added as fixed effects, centred on their mean so that the level means are adjusted to the mean
        covariate values.

    Returns
    -------
    means : pd.DataFrame
        Indexed by level, columns ``n``, ``mean``, ``ci_low``, ``ci_high`` (95% C.I.) and ``p`` (Wald test of
        the mean against 0). ``means.attrs["slopes"]``: covariate coefficients and p values.
    contrasts : pd.DataFrame
        Indexed by ``"a - b"``, columns ``diff``, ``p`` (Wald test) and ``cohen_d``.
    """
    covariates = covariates or []
    df = df.assign(**{c: df[c] - df[c].mean() for c in covariates})
    fit = smf.mixedlm(
        " + ".join([f"{value} ~ 0 + C({level})", *covariates]), df, groups=df[group], re_formula="1",
        vc_formula={"recording": f"0 + C({level})"} if recording else None,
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
    means.attrs["slopes"] = pd.DataFrame({"coef": fit.params[covariates], "p": fit.pvalues[covariates]})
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


def ppc(z: np.ndarray, epoch: np.ndarray) -> np.ndarray:
    """Pairwise phase consistency across epochs (PPC1, Vinck et al. 2012).

    Mean of ``cos(phi_i - phi_j)`` over all spike pairs from different epochs, computed in O(n) from resultant
    vectors: ``(|S|^2 - sum_e |S_e|^2) / (n^2 - sum_e n_e^2)``, with ``S`` the sum of ``exp(i phi)`` over all
    spikes and ``S_e`` over the spikes of epoch ``e``. Unbiased by the spike count, unlike the resultant
    length, and excluding same-epoch pairs makes it insensitive to bursts. Equals the squared resultant length
    of the underlying phase distribution, so it can be (slightly) negative.

    Parameters
    ----------
    z : np.ndarray
        Spike phases as unit vectors ``exp(i phi)``, shape ``(n_spikes, n_channels)``.
    epoch : np.ndarray
        Epoch index of each spike, shape ``(n_spikes,)``.

    Returns
    -------
    np.ndarray
        PPC1 per channel, shape ``(n_channels,)``; NaN if all spikes fall in a single epoch.
    """
    _, inv, n_e = np.unique(epoch, return_inverse=True, return_counts=True)
    s_e = np.stack([np.bincount(inv, w.real) + 1j * np.bincount(inv, w.imag) for w in z.T], axis=1)
    n = n_e.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.abs(s_e.sum(axis=0)) ** 2 - (np.abs(s_e) ** 2).sum(axis=0)) / (n**2 - (n_e**2).sum())


def gee_fraction_levels(df: pd.DataFrame, value: str, level: str, group: str = "mouse_id") -> pd.DataFrame:
    """Fraction of positive samples per level from a logistic GEE clustered by ``group``.

    Model ``value ~ 0 + C(level)``, binomial family, exchangeable within-group correlation (robust standard
    errors): population-averaged fractions with 95% C.I.

    Parameters
    ----------
    df : pd.DataFrame
        One row per sample.
    value : str
        Column of the binary outcome (bool or 0/1).
    level : str
        Column of the factor of interest (e.g. brain area).
    group : str
        Column of the grouping factor (mouse).

    Returns
    -------
    pd.DataFrame
        Indexed by level, columns ``n``, ``frac``, ``ci_low``, ``ci_high``.
    """
    fit = smf.gee(
        f"{value} ~ 0 + C({level})", groups=group, data=df.assign(**{value: df[value].astype(int)}),
        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()  # fmt: skip
    ci = expit(fit.conf_int())
    levels = sorted(df[level].unique())
    return pd.DataFrame(
        {"n": df.groupby(level).size().loc[levels].to_numpy(), "frac": expit(fit.params).to_numpy(),
         "ci_low": ci[0].to_numpy(), "ci_high": ci[1].to_numpy()},
        index=pd.Index(levels, name=level),
    )  # fmt: skip
