"""Q4. In which brain area are pairwise spike train interactions strongest at the 100 ms timescale?

Cross-correlograms (spikeinterface) of all unit pairs within each area and mouse. Interaction strength
of a pair = CCG count within ±3 ms / expected count from the CCG flanks at 10-25 ms (rate controlled,
also removes co-modulation slower than the flanks). Zero lag is included: shared input counts as an
interaction. The ±3 ms window targets direct interactions rather than slow co-modulation.

Statistics on log10(observed / expected): linear mixed model with a random intercept per mouse
(pairs nested in mice), geometric means with 95% C.I., pairwise p values and Cohen's d. Consistency check
against the fraction of pairs with a significant excess / deficit (two-sided Poisson, FDR 5%).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import false_discovery_control

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_spike_times
from con2phys.ccg import correlograms, pair_interactions
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import cohen_d

DATE = "2026-11-29"
WINDOW_MS, FLANK_MS = 3, (10, 25)  # interaction half-width, baseline flanks (ms)
BIN_MS, MIN_EXPECTED = 1, 10  # pairs with fewer expected coincidences in the window are excluded
config = load_config()
set_style()

# %% pair table: one row per pair of units of the same area and mouse
units = load_all_units(config)
pairs = []
for (mouse_id, area), u in units.groupby(["mouse_id", "brain_area"]):
    spikes, clusters = load_spike_times(mouse_id, config)
    ccg, lags = correlograms(spikes, clusters, u["cluster_id"].to_numpy(), 2 * FLANK_MS[1], BIN_MS)
    pairs.append(pair_interactions(ccg, lags, WINDOW_MS, FLANK_MS).assign(mouse_id=mouse_id, brain_area=area))
pairs = pd.concat(pairs, ignore_index=True)
n_total = pairs.groupby("brain_area").size()
pairs = pairs[(pairs["expected"] >= MIN_EXPECTED) & (pairs["observed"] > 0)].copy()
pairs["log_ratio"] = np.log10(pairs["observed"] / pairs["expected"])
significant = false_discovery_control(pairs["p"]) < 0.05
pairs["significance"] = np.where(significant, np.where(pairs["log_ratio"] > 0, "excess", "deficit"), "ns")

# %% effect size: geometric mean ratio per area (mixed model), pairwise p and Cohen's d on log10 ratios
fit = smf.mixedlm("log_ratio ~ 0 + C(brain_area)", pairs, groups=pairs["mouse_id"]).fit()
ci = fit.conf_int()
frac = pd.crosstab(pairs["brain_area"], pairs["significance"], normalize="index")
summary = pd.DataFrame({
    "n_pairs": pairs.groupby("brain_area").size(), "n_excluded": n_total - pairs.groupby("brain_area").size(),
    "ratio": [10 ** fit.params[f"C(brain_area)[{a}]"] for a in BRAIN_AREAS],
    "ci_low": [10 ** ci.loc[f"C(brain_area)[{a}]", 0] for a in BRAIN_AREAS],
    "ci_high": [10 ** ci.loc[f"C(brain_area)[{a}]", 1] for a in BRAIN_AREAS],
    "frac_excess": frac["excess"], "frac_deficit": frac["deficit"],
})  # fmt: skip
print(summary.to_string(float_format="{:.3g}".format))
x = {a: pairs.loc[pairs["brain_area"] == a, "log_ratio"] for a in BRAIN_AREAS}
for i, j in [(0, 1), (0, 2), (1, 2)]:
    r = np.zeros((1, fit.k_fe))
    r[0, [i, j]] = 1, -1
    a, b = BRAIN_AREAS[i], BRAIN_AREAS[j]
    print(f"area {a} - {b}: p = {fit.t_test(r).pvalue:.2g}, Cohen's d = {cohen_d(x[a], x[b]):.2f}")

# %% figure: distribution of observed / expected per area, fraction of significant pairs
fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), layout="constrained", width_ratios=(2, 1))
bins = np.linspace(-0.3, 0.6, 91)
for a in BRAIN_AREAS:
    axes[0].hist(x[a], bins=bins, density=True, histtype="step", color=AREA_COLORS[a], label=f"Area {a}")
axes[0].axvline(0, color="k", lw=0.5, ls="--")
axes[0].set(xlabel="log10(observed / expected), ±3 ms", ylabel="Density")
axes[0].legend(frameon=False, fontsize="small")
colors = [AREA_COLORS[a] for a in BRAIN_AREAS]
axes[1].bar(BRAIN_AREAS, frac["excess"], color=colors)
axes[1].bar(BRAIN_AREAS, -frac["deficit"], color=colors, alpha=0.5)
axes[1].axhline(0, color="k", lw=0.5)
axes[1].set(xticks=BRAIN_AREAS, xlabel="Brain area", ylabel="Fraction significant\n(excess > 0 > deficit)")
save_figure(fig, f"{DATE}_q04_interactions")
