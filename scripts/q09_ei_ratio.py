"""Q9. Which brain area has the highest excitation-inhibition ratio (i.e., the strongest relative excitation)?

Two spike-train proxies of E/I, each expressed as a fraction estimated with a logistic GEE clustered by mouse
(exchangeable correlation, robust standard errors); pairwise Wald p values and Cohen's h.

Approach 1, composition: putative excitatory regular-spiking (RS) vs. inhibitory fast-spiking (FS) units
(spike width <= 0.4 ms, see Q7). Fraction of RS units, and fraction of spikes emitted by RS units (GEE
weighted by firing rate).

Approach 2, connectivity: putative monosynaptic connections from cross-correlograms (0.5 ms bins, ±50 ms) of
all ordered pairs of units of the same area and mouse. A connection i -> j is a sharp, causal excess
(excitatory, E) or deficit (inhibitory, I) of spikes of j 1.5-4 ms after spikes of i, tested against a
hollowed-Gaussian baseline and against the anti-causal side (Stark & Abeles 2009; English et al. 2017).
The effect must be transient (larger than any same-sign deviation at 4-6.5 ms): this rejects slow
modulation. The window starts at 1.5 ms to avoid sorting artefacts at the shortest lags.

Only pairs where a complete trough would be detectable are tested, so that E and I have comparable
detection power. Pairs with a zero-lag (±0.5 ms) count > 3x baseline are excluded as putative duplicates
(one neuron split into two units: the refractory period mimics an inhibitory trough).

E/I = fraction of detected connections that are excitatory. Validation (Dale's law): E connections should
originate from RS units and I connections from FS units.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_spike_times
from con2phys.ccg import correlograms, hollowed_baseline, monosynaptic_connections
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.waveforms import waveform_features

DATE = "2026-11-29"
BIN_MS, HALF_WINDOW_MS = 0.5, 50  # CCG bin size and half-width (ms)
LAG_MS = (1.5, 4)  # causal lag window of a monosynaptic effect (ms)
ALPHA = 0.001  # family-wise error rate per ordered pair and sign of the effect
FS_WIDTH_MS = 0.4  # putative fast-spiking units (Q7)
MAX_SYNC = 3  # pairs with zero-lag count > MAX_SYNC x baseline are excluded as putative split units
config = load_config()
set_style()

# %% units with cell type: putative fast-spiking (FS) or regular-spiking (RS)
units = waveform_features(load_all_units(config), fs=config.fs_ap)
dt = 1e3 / config.fs_ap  # widths are multiples of the sampling period: threshold half-way between samples
units["cell_type"] = np.where(units["peak_to_trough_duration"] * 1e3 < FS_WIDTH_MS + dt / 2, "FS", "RS")
units["rs"] = (units["cell_type"] == "RS").astype(int)


def area_fraction(df: pd.DataFrame, outcome: str, weights: str | None = None) -> pd.DataFrame:
    """Fraction of ``outcome`` == 1 per area (logistic GEE clustered by mouse), E/I odds, area contrasts."""
    w = None if weights is None else df[weights]
    fit = smf.gee(
        f"{outcome} ~ 0 + C(brain_area)", groups="mouse_id", data=df, weights=w,
        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()  # fmt: skip
    names = [f"C(brain_area)[{a}]" for a in BRAIN_AREAS]
    ci = fit.conf_int()
    summary = pd.DataFrame({
        "n": df.groupby("brain_area").size(), "n_pos": df.groupby("brain_area")[outcome].sum(),
        "frac": expit(fit.params[names]).to_numpy(),
        "ci_low": expit(ci.loc[names, 0]).to_numpy(), "ci_high": expit(ci.loc[names, 1]).to_numpy(),
    }, index=list(BRAIN_AREAS))  # fmt: skip
    summary["ei_ratio"] = summary["frac"] / (1 - summary["frac"])
    print(f"{outcome}{'' if weights is None else f', weighted by {weights}'}:")
    print(summary.to_string(float_format="{:.3g}".format))
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        r = np.zeros((1, len(names)))
        r[0, [i, j]] = 1, -1
        pa, pb = summary["frac"].iloc[[i, j]]
        h = 2 * np.arcsin(np.sqrt(pa)) - 2 * np.arcsin(np.sqrt(pb))
        p = float(fit.t_test(r).pvalue)
        print(f"area {BRAIN_AREAS[i]} - {BRAIN_AREAS[j]}: p = {p:.2g}, Cohen's h = {h:.2f}")
    return summary


# %% approach 1: fraction of RS units and fraction of spikes emitted by RS units
composition = {
    "units": area_fraction(units, "rs"),
    "spikes": area_fraction(units, "rs", weights="firing_rate"),
}

# %% connection table: one row per ordered pair of units of the same area and mouse
pairs, ccgs = [], {}
for (mouse_id, area), u in units.groupby(["mouse_id", "brain_area"]):
    spikes, clusters = load_spike_times(mouse_id, config)
    ccg, lags = correlograms(spikes, clusters, u["cluster_id"].to_numpy(), 2 * HALF_WINDOW_MS, BIN_MS)
    c = monosynaptic_connections(ccg, lags, LAG_MS, ALPHA)
    ccgs[mouse_id, area] = ccg
    pairs.append(c.assign(
        mouse_id=mouse_id, brain_area=area,
        pre_type=u["cell_type"].to_numpy()[c["i"]], post_type=u["cell_type"].to_numpy()[c["j"]],
    ))  # fmt: skip
pairs = pd.concat(pairs, ignore_index=True)

# testable pairs: a complete trough (0 spikes) would reach significance, P(N = 0) / 2 < alpha / n_bins
n_bins = int(((lags >= LAG_MS[0]) & (lags <= LAG_MS[1])).sum())
pairs["testable"] = (pairs["expected"] / n_bins > np.log(0.5 * n_bins / ALPHA)) & (pairs["sync"] <= MAX_SYNC)
tested = pairs[pairs["testable"]]
conns = tested[tested["connection"] != ""].assign(exc=lambda d: (d["connection"] == "E").astype(int))
print(pd.DataFrame({
    "n_pairs": pairs.groupby("brain_area").size(), "n_tested": tested.groupby("brain_area").size(),
    "expected_false_pos": ALPHA * tested.groupby("brain_area").size(),
}).join(pd.crosstab(tested["brain_area"], tested["connection"]).drop(columns="")).to_string())  # fmt: skip
print("Dale's law check, presynaptic cell type of detected connections:")
print(pd.crosstab([conns["brain_area"], conns["connection"]], conns["pre_type"]).to_string())

# %% approach 2: fraction of excitatory connections per area
summary = area_fraction(conns, "exc")

# %% figure: example E and I connections (largest |z| of each), fraction of E connections per area
fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 55), layout="constrained")
for ax, kind in zip(axes[:2], ("E", "I"), strict=True):
    c = conns[conns["connection"] == kind]
    row = c.loc[((c["observed"] - c["expected"]) / np.sqrt(c["expected"])).abs().idxmax()]
    ccg = ccgs[row["mouse_id"], row["brain_area"]][row["j"], row["i"]]  # lag t_post - t_pre
    sel = np.abs(lags) <= 20
    ax.bar(lags[sel], ccg[sel], width=BIN_MS, color=AREA_COLORS[row["brain_area"]])
    ax.plot(lags[sel], hollowed_baseline(ccg, BIN_MS)[sel], color="k", lw=0.75)
    ax.axvspan(*LAG_MS, color="0.9", zorder=-1)
    title = f"{kind}: mouse {row['mouse_id']}, area {row['brain_area']}"
    ax.set(xlabel="Lag (ms)", ylabel="Spike count", title=title)
x = np.array(BRAIN_AREAS)
yerr = [summary["frac"] - summary["ci_low"], summary["ci_high"] - summary["frac"]]
axes[2].bar(x, summary["frac"], color=[AREA_COLORS[a] for a in BRAIN_AREAS], yerr=yerr)
axes[2].set(xticks=x, xlabel="Brain area", ylabel="Fraction E connections (95% C.I.)", ylim=(0, 1))
save_figure(fig, f"{DATE}_q09_connections")
