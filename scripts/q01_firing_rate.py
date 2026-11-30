"""Q1. Which brain area has the lowest firing rate over the entire recording?

Two firing rate estimates per unit:
- whole recording: spike count / (last spike - first spike of the mouse recording)
- present bins: spike count / duration of the 60 s bins containing at least one spike of the unit.
  All spikes fall in present bins by definition, so this is firing_rate / presence_ratio.

Statistics on log10 firing rates (approximately log-normal), with a linear mixed model including a
random intercept per mouse and a mouse x area variance component. Means are back-transformed
(geometric means, Hz).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

from con2phys import load_all_units, load_config
from con2phys.plotting import AREA_COLORS, figsize_mm, mirrored_cmap, save_figure, set_style
from con2phys.stats import cohen_d

ESTIMATES = {"firing_rate": "Whole recording", "firing_rate_present": "Present bins"}
config = load_config()
set_style()

# %% one row per unit and estimate
units = load_all_units(config)
units["firing_rate_present"] = units["firing_rate"] / units["presence_ratio"]
df = units.melt(
    id_vars=["mouse_id", "cluster_id", "brain_area"], value_vars=list(ESTIMATES),
    var_name="estimate", value_name="rate",
)  # fmt: skip
df["estimate"] = df["estimate"].map(ESTIMATES)
df["log_rate"] = np.log10(df["rate"])

# %% figure: per unit firing rate distributions
fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), sharey=True, layout="constrained")
for ax, estimate in zip(axes, ESTIMATES.values(), strict=True):
    sns.violinplot(
        df[df["estimate"] == estimate], x="brain_area", y="rate", hue="brain_area", palette=AREA_COLORS,
        log_scale=True, cut=0, inner="quart", linewidth=0.5, legend=False, ax=ax,
    )  # fmt: skip
    ax.set(title=estimate, xlabel="Brain area", ylabel="Firing rate (Hz)")
save_figure(fig, "q01_firing_rates")

# %% per area geometric mean with 95% C.I., pairwise contrasts (p from the mixed model, Cohen's d)
AREAS = (1, 2, 3)
means, pvals, dvals, log2_ratios = [], {}, {}, {}
for estimate, d in df.groupby("estimate"):
    fit = smf.mixedlm(
        "log_rate ~ 0 + C(brain_area)", d, groups=d["mouse_id"], re_formula="1",
        vc_formula={"recording": "0 + C(brain_area)"},
    ).fit()  # fmt: skip
    ci = fit.conf_int()
    x = {a: d.loc[d["brain_area"] == a, "log_rate"] for a in AREAS}
    p, dz, log2_ratio = (pd.DataFrame(np.nan, index=AREAS, columns=AREAS) for _ in range(3))
    for i, a in enumerate(AREAS):
        name = f"C(brain_area)[{a}]"
        means.append({
            "estimate": estimate, "brain_area": a, "n_units": len(x[a]), "mean_hz": 10 ** fit.params[name],
            "ci_low_hz": 10 ** ci.loc[name, 0], "ci_high_hz": 10 ** ci.loc[name, 1],
        })  # fmt: skip
        for j, b in enumerate(AREAS):
            if a != b:
                r = np.zeros((1, fit.k_fe))  # contrast area a - area b
                r[0, [i, j]] = 1, -1
                p.loc[a, b] = fit.t_test(r).pvalue
                dz.loc[a, b] = cohen_d(x[a], x[b])
                log2_ratio.loc[a, b] = (fit.params.iloc[i] - fit.params.iloc[j]) * np.log2(
                    10
                )  # log2 rate ratio
    pvals[estimate], dvals[estimate], log2_ratios[estimate] = p, dz, log2_ratio
means = pd.DataFrame(means).set_index(["estimate", "brain_area"])
print(means.to_string(float_format="{:.3g}".format))

# %% figure: pairwise log2 ratio of geometric means, Cohen's d (row area - column area) and p values
# mirrored colormap: color encodes the absolute value, annotations keep the sign
fig, axes = plt.subplots(2, 3, figsize=figsize_mm(180, 100), layout="constrained")
for row, estimate in zip(axes, ESTIMATES.values(), strict=True):
    for ax, values, vmax, label in zip(
        row[:2],
        (log2_ratios[estimate], dvals[estimate]),
        (1, 0.8),
        ("log2 firing rate ratio", "Cohen's d"),
        strict=True,
    ):
        sns.heatmap(
            values, annot=True, fmt=".2f", cmap=mirrored_cmap(), vmin=-vmax, vmax=vmax, square=True,
            cbar_kws={"label": label}, ax=ax,
        )  # fmt: skip
    sns.heatmap(
        -np.log10(pvals[estimate]), annot=pvals[estimate].map("{:.1e}".format), fmt="", cmap="viridis",
        vmin=0, vmax=25, square=True, cbar_kws={"label": "-log10(p)"}, ax=row[2],
    )  # fmt: skip
    row[0].set(title=f"{estimate}: rate ratio")
    row[1].set(title=f"{estimate}: effect size")
    row[2].set(title=f"{estimate}: p value")
    for ax in row:
        ax.set(xlabel="Brain area", ylabel="Brain area")
save_figure(fig, "q01_pairwise_stats")
