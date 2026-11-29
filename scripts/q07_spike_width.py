"""Q7. Which brain area has the highest density of putative fast-spiking interneurons?

Waveform features of the mean waveform of each unit (``ibldsp.waveforms.compute_spike_features``,
single channel, 30 kHz). Spike width = duration from the main (negative) deflection to the
following repolarisation maximum. Histograms of spike width and spike width vs firing rate per area.

Putative fast-spiking (FS) units: spike width <= 0.4 ms. The outcome is binary per unit, so the fraction
of FS units per area is estimated with a logistic GEE (binomial, logit link) clustered by mouse with an
exchangeable correlation (units nested in mice, robust standard errors): population-averaged fractions
with 95% C.I., pairwise Wald p values and Cohen's h (effect size for proportions).
Sensitivity analysis: thresholds from 0.30 to 0.45 ms.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit

from con2phys import BRAIN_AREAS, load_all_units, load_config
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.waveforms import waveform_features

DATE = "2026-11-29"
FS_WIDTH_MS = 0.4  # putative fast-spiking units: spike width <= this threshold (Siegle et al. 2021)
config = load_config()
set_style()

# %% waveform features of all units
units = waveform_features(load_all_units(config), fs=config.fs_ap)
units["spike_width_ms"] = units["peak_to_trough_duration"] * 1e3
print(units.groupby("brain_area")["spike_width_ms"].describe().to_string(float_format="{:.3g}".format))


# %% fraction of FS units per area: logistic GEE clustered by mouse
def fs_fraction(units: pd.DataFrame, threshold_ms: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fraction of units narrower than ``threshold_ms`` per area (GEE) and pairwise area contrasts."""
    df = units.assign(fs=(units["spike_width_ms"] < threshold_ms).astype(int))
    fit = smf.gee(
        "fs ~ 0 + C(brain_area)", groups="mouse_id", data=df,
        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable(),
    ).fit()  # fmt: skip
    ci = fit.conf_int()
    names = [f"C(brain_area)[{a}]" for a in BRAIN_AREAS]
    summary = pd.DataFrame({
        "n_units": df.groupby("brain_area").size(), "n_fs": df.groupby("brain_area")["fs"].sum(),
        "frac_raw": df.groupby("brain_area")["fs"].mean(), "frac": expit(fit.params[names]).to_numpy(),
        "ci_low": expit(ci.loc[names, 0]).to_numpy(), "ci_high": expit(ci.loc[names, 1]).to_numpy(),
    })  # fmt: skip
    pairs = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        r = np.zeros((1, len(names)))
        r[0, [i, j]] = 1, -1
        pa, pb = summary["frac"].iloc[[i, j]]
        pairs.append({
            "pair": f"{BRAIN_AREAS[i]}-{BRAIN_AREAS[j]}", "odds_ratio": np.exp(r @ fit.params.to_numpy())[0],
            "p": float(fit.t_test(r).pvalue),
            "cohen_h": 2 * np.arcsin(np.sqrt(pa)) - 2 * np.arcsin(np.sqrt(pb)),
        })  # fmt: skip
    return summary, pd.DataFrame(pairs).set_index("pair")


# widths are multiples of the sampling period: thresholds are set half-way between samples
dt = 1e3 / config.fs_ap
summary, pairs = fs_fraction(units, FS_WIDTH_MS + dt / 2)
print(summary.to_string(float_format="{:.3g}".format))
print(pairs.to_string(float_format="{:.2g}".format))

# %% sensitivity: thresholds between 0.30 and 0.45 ms. Widths are multiples of the sampling period, so the
# thresholds are labelled by the largest width included (0.300 to 0.433 ms)
max_widths = np.arange(np.ceil(0.30 / dt), np.floor(0.45 / dt) + 1) * dt
sensitivity = {w: fs_fraction(units, w + dt / 2) for w in max_widths}
frac = pd.concat({w: s["frac"] for w, (s, _) in sensitivity.items()}, axis=1).T
p_pairs = pd.concat({w: p["p"] for w, (_, p) in sensitivity.items()}, axis=1).T
print(pd.concat({"frac": frac, "p": p_pairs}, axis=1).rename_axis("max width (ms)")
      .to_string(float_format="{:.3g}".format))  # fmt: skip

fig, ax = plt.subplots(figsize=figsize_mm(90, 55), layout="constrained")
for k, a in enumerate(BRAIN_AREAS):
    s = pd.concat([sensitivity[w][0].loc[a] for w in max_widths], axis=1).T
    x = max_widths + (k - 1) * dt / 8
    ax.errorbar(x, s["frac"], yerr=[s["frac"] - s["ci_low"], s["ci_high"] - s["frac"]],
                color=AREA_COLORS[a], marker="o", ms=3, capsize=0, label=f"Area {a}")  # fmt: skip
ax.set(xlabel="Largest spike width classified FS (ms)", ylabel="Fraction FS units (95% C.I.)", ylim=(0, None))
ax.legend(frameon=False, fontsize="small")
save_figure(fig, f"{DATE}_q07_sensitivity")

# %% figure: spike width histograms (fraction of units, one bin per waveform sample) and width vs rate
bins = (np.arange(0, units["spike_width_ms"].max() / dt + 2) - 0.5) * dt
# widths are multiples of the sampling period: jitter within ±0.4 sample for the scatter display only
jitter = np.random.default_rng(0).uniform(-0.4, 0.4, len(units)) * dt
fig, axes = plt.subplots(3, 2, figsize=figsize_mm(180, 100), layout="constrained", sharex=True, sharey="col")
for ax, a in zip(axes, BRAIN_AREAS, strict=True):
    u = units[units["brain_area"] == a]
    ax[0].hist(u["spike_width_ms"], bins=bins, weights=np.full(len(u), 1 / len(u)), color=AREA_COLORS[a])
    ax[0].set(ylabel="Fraction of units", title=f"Area {a} (n = {len(u)})")
    x = u["spike_width_ms"] + jitter[u.index]
    ax[1].scatter(x, u["firing_rate"], s=4, color=AREA_COLORS[a], alpha=0.5, lw=0)
    ax[1].set(ylabel="Firing rate (Hz)", yscale="log")
    for axx in ax:
        axx.axvline(FS_WIDTH_MS + dt / 2, color="k", lw=0.5, ls="--")
for ax in axes[-1]:
    ax.set(xlabel="Spike width, trough to peak (ms)", xlim=(0, 1.5))
save_figure(fig, f"{DATE}_q07_spike_width")
