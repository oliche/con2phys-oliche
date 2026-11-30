"""Q13. In which brain area is the dimensionality of neural activity highest (stimulus to outcome segments)?

Spike counts in 50 ms bins from stimulus to outcome of every valid trial, truncated at 1 s after the stimulus
(segments: median 0.38 s, but a long tail of disengaged trials up to minutes would otherwise dominate the
bins). Per recording (mouse x area), bins x units matrix of square-root counts, z-scored per unit (units
with < 10 spikes in the bins excluded: 15 / 1449). Two versions: the whole activity, and the trial-to-trial
fluctuations (stimulus-aligned mean response, per bin since stimulus, subtracted).

Dimensionality depends on the number of units, so every recording is subsampled to N units (50 random draws,
N = 10 headline, 6 and 16 for robustness; recordings with fewer units are skipped). Per draw:

- PCA: participation ratio PR = (sum l)^2 / sum l^2 of the covariance eigenvalues. Independent
  (Poisson) noise is spread over all dimensions and inflates it.
- cvPCA (shared variance component analysis, Stringer et al. 2019): units split in two halves A and B, trials
  in train and test halves. The SVD of the train cross-covariance A'B gives paired dimensions; the test
  covariance of their projections is the reliable variance per dimension, from which independent noise
  cancels. PR of this spectrum (negative values clipped), up to N / 2 dimensions.
- FA (shared dimensionality, Williamson et al. 2016): factor analysis separates the shared covariance
  (loadings) from the private variance of each unit. Number of factors q (1 to N - 1) maximising the test
  log-likelihood (train / test trial halves), refit on all bins; PR of the eigenvalues of the shared
  covariance, and d_shared = number of its dimensions explaining 95% of the shared variance (20 draws).

Statistics on the PR per recording (mean over draws): linear mixed model with a random intercept per mouse,
means with 95% C.I., pairwise p values and Cohen's d.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import FactorAnalysis

from con2phys import BRAIN_AREAS, load_config, load_spike_times, load_units
from con2phys.cache import cached
from con2phys.decoding import compute_segment_rates
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels

BIN_S, MAX_S = 0.05, 1.0
MIN_SPIKES = 10  # units with fewer spikes in the bins are excluded (15 / 1449)
N_UNITS, N_HEADLINE, N_DRAWS, N_DRAWS_FA = (6, 10, 16), 10, 50, 20
CONDITIONS, METHODS = ("total", "residual"), ("pca", "cvpca", "fa")
TITLES = {"pca": "PCA", "cvpca": "cvPCA", "fa": "FA"}
config = load_config()
set_style()


def compute_counts() -> dict[str, pd.DataFrame]:
    """Spike counts of every unit in the stimulus to outcome bins of every valid trial.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"bins"``: one row per bin (``mouse_id``, ``trial``, ``ibin`` since stimulus). ``"units"``: one row
        per unit (``mouse_id``, ``cluster_id``, ``brain_area``, ``counts`` over the bins of its mouse).
    """
    trials = cached("q11_segment_rates", lambda: compute_segment_rates(config), config)["trials"]
    bins, units = [], []
    for mouse_id, tr in trials.groupby("mouse_id"):
        dur = np.minimum(tr["outcome"] - tr["stim_start"], MAX_S).to_numpy()
        nbins = np.floor(dur / BIN_S + 1e-9).astype(int)  # full bins only
        ibin = np.concatenate([np.arange(n) for n in nbins])
        t0 = np.repeat(tr["stim_start"].to_numpy(), nbins) + ibin * BIN_S
        bins.append(pd.DataFrame({"mouse_id": mouse_id, "trial": np.repeat(tr["trial"].to_numpy(), nbins),
                                  "ibin": ibin}))  # fmt: skip
        spikes, clusters = load_spike_times(mouse_id, config)
        for c, a in load_units(mouse_id, config)[["cluster_id", "brain_area"]].itertuples(index=False):
            st = spikes[clusters == c]
            counts = np.searchsorted(st, t0 + BIN_S) - np.searchsorted(st, t0)
            units.append({"mouse_id": mouse_id, "cluster_id": c, "brain_area": a, "counts": counts})
    return {"bins": pd.concat(bins, ignore_index=True), "units": pd.DataFrame(units)}


def participation_ratio(spectrum: np.ndarray) -> float:
    """Participation ratio (sum l)^2 / sum l^2 of a variance spectrum, negative values clipped to 0."""
    s = np.clip(spectrum, 0, None)
    return s.sum() ** 2 / (s**2).sum()


def svca_spectrum(x: np.ndarray, train: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reliable variance per dimension (shared variance component analysis).

    Parameters
    ----------
    x : np.ndarray
        Bins x units, z-scored.
    train : np.ndarray
        Boolean mask of the training bins.
    rng : np.random.Generator
        Random generator for the unit split.

    Returns
    -------
    np.ndarray
        Covariance of the test projections on the paired dimensions, in units of variance per unit.
    """
    iu = rng.permutation(x.shape[1])
    a, b = x[:, iu[: len(iu) // 2]], x[:, iu[len(iu) // 2 : 2 * (len(iu) // 2)]]
    u, _, vt = np.linalg.svd(a[train].T @ b[train] / train.sum())
    pa, pb = a[~train] @ u, b[~train] @ vt.T
    return (pa * pb).mean(axis=0) / a.shape[1]


def fa_dimensionality(x: np.ndarray, train: np.ndarray) -> dict:
    """Shared dimensionality from factor analysis, number of factors cross-validated on trial halves.

    Parameters
    ----------
    x : np.ndarray
        Bins x units, z-scored.
    train : np.ndarray
        Boolean mask of the training bins.

    Returns
    -------
    dict
        ``q`` (number of factors), ``spectrum`` (eigenvalues of the shared covariance, per unit), ``pr``,
        ``d_shared`` (dimensions for 95% of the shared variance) and ``shared`` (shared / total variance).
    """
    ll = [FactorAnalysis(q).fit(x[train]).score(x[~train]) for q in range(1, x.shape[1])]
    q = int(np.argmax(ll)) + 1
    fa = FactorAnalysis(q).fit(x)
    s = np.pad(np.linalg.svd(fa.components_, compute_uv=False) ** 2, (0, x.shape[1] - q))
    return {"q": q, "spectrum": s / x.shape[1], "pr": participation_ratio(s),
            "d_shared": int(np.searchsorted(np.cumsum(s) / s.sum(), 0.95) + 1),
            "shared": s.sum() / (s.sum() + fa.noise_variance_.sum())}  # fmt: skip


def recording_matrices(units: pd.DataFrame, bins: pd.DataFrame) -> dict:
    """Square-root count matrices (bins x units) per recording and condition, with their bins.

    Returns
    -------
    dict
        By (mouse_id, brain_area): (bins of the mouse, {condition: matrix}).
    """
    units = units[units["counts"].apply(np.sum) >= MIN_SPIKES]
    out = {}
    for (mouse_id, area), u in units.groupby(["mouse_id", "brain_area"]):
        b = bins[bins["mouse_id"] == mouse_id]
        x = np.sqrt(np.stack(u["counts"].to_numpy(), axis=1).astype(float))
        psth = pd.DataFrame(x).groupby(b["ibin"].to_numpy()).transform("mean").to_numpy()
        out[mouse_id, area] = b, {"total": x, "residual": x - psth}
    return out


def _fa_recording(key: tuple, b: pd.DataFrame, xs: dict, seed: int) -> list[dict]:
    """FA dimensionality of one recording for all unit counts, draws and conditions."""
    rng = np.random.default_rng(seed)
    trial_ids, n_all = b["trial"].unique(), xs["total"].shape[1]
    rows = []
    for n in [n for n in N_UNITS if n <= n_all]:
        for draw in range(N_DRAWS_FA):
            iu = rng.choice(n_all, n, replace=False)
            train = b["trial"].isin(rng.choice(trial_ids, len(trial_ids) // 2, replace=False)).to_numpy()
            for cond, xc in xs.items():
                xd = xc[:, iu]
                xd = (xd - xd[train].mean(0)) / (xd[train].std(0) + 1e-12)
                rows.append({"mouse_id": key[0], "brain_area": key[1], "condition": cond, "method": "fa",
                             "n_units": n, "draw": draw, **fa_dimensionality(xd, train)})  # fmt: skip
    return rows


def compute_fa() -> dict[str, pd.DataFrame]:
    """FA shared dimensionality per recording, condition, unit count and draw (parallel over recordings).

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"pr"``: one row per recording, condition, ``n_units`` and draw (``q``, ``spectrum``, ``pr``,
        ``d_shared``, ``shared``).
    """
    tables = cached("q13_counts", compute_counts, config)
    mats = recording_matrices(tables["units"], tables["bins"])
    jobs = (delayed(_fa_recording)(k, b, xs, i) for i, (k, (b, xs)) in enumerate(mats.items()))
    res = Parallel(n_jobs=-1)(jobs)
    return {"pr": pd.DataFrame([r for rows in res for r in rows])}


def compute_dimensionality() -> dict[str, pd.DataFrame]:
    """PCA and cvPCA participation ratios per recording, condition, unit count and draw.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"pr"``: one row per recording, condition, method, ``n_units`` and draw (``pr``, ``spectrum``).
    """
    tables = cached("q13_counts", compute_counts, config)
    rng = np.random.default_rng(0)
    rows = []
    for (mouse_id, area), (b, xs) in recording_matrices(tables["units"], tables["bins"]).items():
        trial_ids, n_all = b["trial"].unique(), xs["total"].shape[1]
        for n in [n for n in N_UNITS if n <= n_all]:
            for draw in range(N_DRAWS):
                iu = rng.choice(n_all, n, replace=False)
                train = b["trial"].isin(rng.choice(trial_ids, len(trial_ids) // 2, replace=False)).to_numpy()
                for cond, xc in xs.items():
                    xd = xc[:, iu]
                    xd = (xd - xd[train].mean(0)) / (xd[train].std(0) + 1e-12)  # train statistics
                    spectra = {"pca": np.linalg.eigvalsh(np.cov(xd, rowvar=False))[::-1] / n,
                               "cvpca": svca_spectrum(xd, train, rng)}  # fmt: skip
                    for method, s in spectra.items():
                        rows.append({"mouse_id": mouse_id, "brain_area": area, "condition": cond,
                                     "method": method, "n_units": n, "draw": draw,
                                     "pr": participation_ratio(s), "spectrum": s})  # fmt: skip
    return {"pr": pd.DataFrame(rows)}


# %% participation ratios (cached)
pr = cached("q13_dimensionality", compute_dimensionality, config)["pr"]
fa = cached("q13_fa", compute_fa, config)["pr"]
pr = pd.concat([pr, fa], ignore_index=True)
fa_head = fa[fa["n_units"] == N_HEADLINE].groupby(["condition", "brain_area"])
print(fa_head[["q", "d_shared", "shared", "pr"]].mean())
keys = ["mouse_id", "brain_area", "condition", "method", "n_units"]
per_rec = pr.groupby(keys, as_index=False)["pr"].mean()
stats = {}
for (cond, method, n), df in per_rec.groupby(["condition", "method", "n_units"]):
    means, contrasts = mixed_model_levels(df, "pr", "brain_area", recording=False)
    stats[cond, method, n] = means, contrasts
    if n == N_HEADLINE:
        print(f"\n{cond}, {method}, N = {n}")
        print(means.to_string(float_format="{:.3g}".format))
        print(contrasts.astype(float).to_string(float_format="{:.2g}".format))

# %% figure: spectra, PR per recording, PR vs unit count
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 4, figsize=figsize_mm(180, 100), layout="constrained")
for row, cond in zip(axes, CONDITIONS, strict=True):
    sel = pr[(pr["condition"] == cond) & (pr["n_units"] == N_HEADLINE)]
    for a in BRAIN_AREAS:
        for method, ls in zip(METHODS, ("-", "--", ":"), strict=True):
            s = np.stack(sel.loc[(sel["brain_area"] == a) & (sel["method"] == method), "spectrum"].to_numpy())
            row[0].plot(np.arange(1, s.shape[1] + 1), s.mean(0), ls, color=AREA_COLORS[a],
                        label=f"Area {a}" if method == "pca" else None)  # fmt: skip
    row[0].set(yscale="log", xlabel="Dimension", ylabel="Variance / unit")
    row[0].set_title(f"{cond}: PCA (—), cvPCA (--), FA (··)")
    row[0].legend(frameon=False)
    for i, method in enumerate(METHODS):
        ax = row[1 + i]
        df = per_rec[(per_rec["condition"] == cond) & (per_rec["method"] == method)]
        for k, a in enumerate(BRAIN_AREAS):
            for j, n in enumerate(N_UNITS):
                y = df.loc[(df["brain_area"] == a) & (df["n_units"] == n), "pr"]
                x = j + (k - 1) * 0.22
                if n == N_HEADLINE:
                    jit = rng.uniform(-0.05, 0.05, len(y))
                    ax.plot(x + jit, y, ".", ms=3, color=AREA_COLORS[a], alpha=0.5)
                m = stats[cond, method, n][0].loc[a]
                yerr = [[m["mean"] - m["ci_low"]], [m["ci_high"] - m["mean"]]]
                ax.errorbar(x, m["mean"], yerr=yerr, fmt="o", ms=4, color=AREA_COLORS[a], mec="k", ecolor="k")
        ax.set(xticks=range(len(N_UNITS)), xticklabels=N_UNITS, xlabel="Units", ylabel="Participation ratio",
               title=f"{cond}: {TITLES[method]}")  # fmt: skip
save_figure(fig, "q13_dimensionality")
plt.show()
