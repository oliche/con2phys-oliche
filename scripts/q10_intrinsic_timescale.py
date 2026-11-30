"""Q10. Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

Baseline = spontaneous activity before the first trial and after the last trial of each mouse. Long
autocorrelograms (1 ms to 2 s, log-spaced lags) of every unit within these epochs, normalised by the
edge-corrected Poisson expectation (1 = no temporal correlation). Intrinsic timescale tau = decay constant
of an exponential fitted to the ACG from its peak (<= 100 ms) onwards. The same is computed over the whole
recording for comparison.

Statistics on log10(tau): linear mixed model, random intercept per mouse and mouse x area variance component;
geometric means with 95% C.I., pairwise p values and Cohen's d.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_spike_times, load_trials
from con2phys.acg import fit_timescale, log_acg
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import cohen_d

WIN_S, N_LOG_BINS = 2.0, 64
MIN_EPOCH_S, MIN_SPIKES = 10, 500  # shortest spontaneous epoch kept, min spikes per unit in the epochs
CONDITIONS = ("spontaneous", "full")
config = load_config()
set_style()

# %% ACGs and timescale fits, spontaneous epochs and full recording
units = load_all_units(config).drop(columns="waveform")
rows, acgs = [], {c: [] for c in CONDITIONS}
for mouse_id, u in units.groupby("mouse_id"):
    spikes, clusters = load_spike_times(mouse_id, config)
    trials = load_trials(mouse_id, config)
    task_end = np.nanmax(trials[["stim_start", "outcome", "trial_end"]].to_numpy())
    epochs = np.array([[spikes[0], trials["trial_start"].iloc[0]], [task_end, spikes[-1]]])
    epochs = epochs[np.diff(epochs, axis=1)[:, 0] >= MIN_EPOCH_S]
    cids = u["cluster_id"].to_numpy()
    n_spont = np.array([sum(((s >= t0) & (s <= t1)).sum() for t0, t1 in epochs) for s in
                        (spikes[clusters == c] for c in cids)])  # fmt: skip
    print(f"mouse {mouse_id}: spontaneous epochs {np.diff(epochs, axis=1)[:, 0].round()} s")
    for condition, ep in zip(CONDITIONS, (epochs, None), strict=True):
        acg, counts, lags = log_acg(spikes, clusters, cids, epochs=ep, win_size=WIN_S, n_log_bins=N_LOG_BINS)
        acgs[condition].append(acg)
        fits = [
            fit_timescale(a, c, lags) if np.all(np.isfinite(a)) else (np.nan,) * 4
            for a, c in zip(acg, counts, strict=True)
        ]
        rows.append(u[["mouse_id", "cluster_id", "brain_area", "n_spikes"]].assign(
            condition=condition, n=n_spont if condition == "spontaneous" else u["n_spikes"].to_numpy(),
            **dict(zip(("tau", "a", "b", "t_peak"), np.array(fits).T, strict=True)),
        ))  # fmt: skip
df = pd.concat(rows, ignore_index=True)
acgs = {c: np.concatenate(a) for c, a in acgs.items()}
# inclusion: enough spikes, converged fit away from the bounds
df["included"] = (df["n"] >= MIN_SPIKES) & (df["tau"] > 1.1e-4) & (df["tau"] < 9)
df["log_tau"] = np.log10(df["tau"])

# %% statistics per condition: mixed model on log10(tau)
for condition in CONDITIONS:
    d = df[(df["condition"] == condition) & df["included"]]
    fit = smf.mixedlm(
        "log_tau ~ 0 + C(brain_area)", d, groups=d["mouse_id"], re_formula="1",
        vc_formula={"recording": "0 + C(brain_area)"},
    ).fit()  # fmt: skip
    ci = fit.conf_int()
    names = [f"C(brain_area)[{a}]" for a in BRAIN_AREAS]
    summary = pd.DataFrame({
        "n_units": d.groupby("brain_area").size(),
        "n_excluded": (~df.loc[df["condition"] == condition, "included"]).groupby(df["brain_area"]).sum(),
        "tau_ms": 1e3 * 10 ** fit.params[names].to_numpy(),
        "ci_low": 1e3 * 10 ** ci.loc[names, 0].to_numpy(), "ci_high": 1e3 * 10 ** ci.loc[names, 1].to_numpy(),
    })  # fmt: skip
    print(f"\n{condition}\n{summary.to_string(float_format='{:.3g}'.format)}")
    x = {a: d.loc[d["brain_area"] == a, "log_tau"] for a in BRAIN_AREAS}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        r = np.zeros((1, fit.k_fe))
        r[0, [i, j]] = 1, -1
        a, b = BRAIN_AREAS[i], BRAIN_AREAS[j]
        print(f"area {a} - {b}: p = {fit.t_test(r).pvalue:.2g}, Cohen's d = {cohen_d(x[a], x[b]):.2f}")

# %% agreement between spontaneous and full recording timescales, units included in both
w = df[df["included"]].pivot_table(index=["mouse_id", "cluster_id", "brain_area"], columns="condition",
                                   values="log_tau").dropna().reset_index()  # fmt: skip
rho = spearmanr(w["spontaneous"], w["full"])
print(f"\nspontaneous vs full: n = {len(w)}, Spearman rho = {rho.statistic:.2f}, p = {rho.pvalue:.2g}")

# %% figure: median ACG per area (spontaneous, full), tau per area and condition, spontaneous vs full tau
fig, axes = plt.subplots(2, 2, figsize=figsize_mm(180, 110), layout="constrained")
for ax, condition in zip(axes[0], CONDITIONS, strict=True):
    sel = df.loc[df["condition"] == condition, "included"].to_numpy()
    for area in BRAIN_AREAS:
        a = acgs[condition][sel & (df.loc[df["condition"] == condition, "brain_area"] == area).to_numpy()]
        q = np.nanpercentile(a, [25, 50, 75], axis=0)
        ax.fill_between(lags * 1e3, q[0], q[2], color=AREA_COLORS[area], alpha=0.2, lw=0)
        ax.plot(lags * 1e3, q[1], color=AREA_COLORS[area], label=f"Area {area} (n={a.shape[0]})")
    ax.axhline(1, color="k", lw=0.5, ls="--")
    ax.set(xscale="log", xlabel="Lag (ms)", ylabel="Normalised ACG", title=condition.capitalize())
    ax.legend(frameon=False, fontsize="small")
axes[0, 1].sharey(axes[0, 0])
# boxplots: per area, spontaneous (filled) and full recording (outline)
ax = axes[1, 0]
for k, condition in enumerate(CONDITIONS):
    d = df[(df["condition"] == condition) & df["included"]]
    bp = ax.boxplot(
        [1e3 * d.loc[d["brain_area"] == a, "tau"] for a in BRAIN_AREAS],
        positions=np.array(BRAIN_AREAS) + 0.2 * (2 * k - 1),
        widths=0.35, patch_artist=True, showfliers=False, medianprops={"color": "k"},
    )  # fmt: skip
    for box, area in zip(bp["boxes"], BRAIN_AREAS, strict=True):
        box.set(
            facecolor=AREA_COLORS[area] if condition == "spontaneous" else "none", edgecolor=AREA_COLORS[area]
        )
ax.set(yscale="log", xticks=BRAIN_AREAS, xticklabels=[f"Area {a}" for a in BRAIN_AREAS], ylabel="Tau (ms)",
       title="Spontaneous (filled) vs. full recording (outline)")  # fmt: skip
ax = axes[1, 1]
for area in BRAIN_AREAS:
    s = w[w["brain_area"] == area]
    ax.scatter(1e3 * 10 ** s["full"], 1e3 * 10 ** s["spontaneous"], s=3, color=AREA_COLORS[area], alpha=0.5)
lim = [1e-1, 1e4]
ax.plot(lim, lim, color="k", lw=0.5, ls="--")
ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Tau, full recording (ms)",
       ylabel="Tau, spontaneous (ms)", title=f"Spearman ρ = {rho.statistic:.2f} (n = {len(w)})")  # fmt: skip
save_figure(fig, "q10_timescale")
