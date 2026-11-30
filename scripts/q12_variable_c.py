"""Q12. During which trial segment is variable C best decoded?

Variable C is the choice: 0 (left, 5035 valid trials), 2 (right, 5297) or 1 (no response, 29 trials,
excluded). Label = (C == 2). C is decoded as is, on all trials: since ~80% of trials are correct, C is
correlated with the stimulus side B, which is not controlled for.

Same framework as Q11 (``con2phys.decoding``, cached Q11 segment rates), on the three segments ``trial_start``
to ``stim_start``, ``stim_start`` to ``outcome`` and ``outcome`` to ``trial_end``:

- single units: |AUC - 0.5| of the trial rate minus the mean of 1000 imposter sessions, and significance
  against their 95th percentile. Per segment: fraction of significant units (logistic GEE clustered by mouse)
  and corrected information (linear mixed model, random intercept per recording and recording x segment).
- population: cross-validated L2 logistic regression from all units of a recording (mouse x area) and from
  20 random 10-unit subsets, minus the mean of 200 imposter sessions. Per segment: linear mixed model with a
  random intercept per recording (one sample per recording and segment), all areas pooled.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from con2phys import BRAIN_AREAS, load_config
from con2phys.cache import cached
from con2phys.decoding import auc_information, compute_segment_rates, population_decoding
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import gee_fraction_levels, mixed_model_levels

ALPHA = 0.05
SEGMENTS = ["pre_stim", "stim_outcome", "post_outcome"]
LABELS = ["Trial start →\nstim start", "Stim start →\noutcome", "Outcome →\ntrial end"]
config = load_config()
set_style()


def print_stats(means: pd.DataFrame, contrasts: pd.DataFrame) -> None:
    """Print the means per segment and the pairwise contrasts of a mixed model."""
    print(means.loc[SEGMENTS].to_string(float_format="{:.3g}".format))
    print(contrasts.astype(float).to_string(float_format="{:.2g}".format))


# %% firing rates per unit, trial and segment (Q11 cache); label = right choice, no-response trials excluded
tables = cached("q11_segment_rates", lambda: compute_segment_rates(config), config)
trials = tables["trials"].assign(choice=lambda t: (t["variable_C"] == 2).where(t["variable_C"] != 1))
rates = tables["rates"].drop(columns="whole")
rates["recording"] = rates["mouse_id"].astype(str) + "_" + rates["brain_area"].astype(str)

# %% single units: information about C per segment against the imposter null
res = auc_information(rates, trials, "choice", alpha=ALPHA)
res = res.merge(rates[["mouse_id", "cluster_id", "recording"]])
print(f"{trials['choice'].notna().sum()} trials, {len(rates)} units")
frac = gee_fraction_levels(res, "sig_imposter", "segment")
print(frac.loc[SEGMENTS].to_string(float_format="{:.3f}".format))
unit_means, unit_contrasts = mixed_model_levels(res, "info_imposter", "segment", group="recording")
print_stats(unit_means, unit_contrasts)

# %% population decoding per recording, segment and unit count (imposter null)
pop = cached("q12_population", lambda: {"auc": population_decoding(rates, trials, "choice")}, config)["auc"]
pop["recording"] = pop["mouse_id"].astype(str) + "_" + pop["brain_area"].astype(str)
pop_stats = {}
for units, df in pop.groupby("units"):
    pop_stats[units] = mixed_model_levels(df, "auc_corrected", "segment", group="recording", recording=False)
    sig = df.groupby("segment")["p"].apply(lambda p: f"{(p < ALPHA).sum()}/{len(p)}")
    print(f"\n{units} units, significant recordings: {sig.loc[SEGMENTS].to_dict()}")
    print_stats(*pop_stats[units])

# %% figure: single-unit fraction significant and population decoder AUC per segment, colored by area
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 60), layout="constrained")
for i, s in enumerate(SEGMENTS):
    v = frac.loc[s]
    yerr = [[v["frac"] - v["ci_low"]], [v["ci_high"] - v["frac"]]]
    axes[0].errorbar(i, v["frac"], yerr=yerr, fmt="o", ms=4, color="k", capsize=0)
    for ax, units in zip(axes[1:], ("all", "10"), strict=True):
        df = pop[(pop["units"] == units) & (pop["segment"] == s)]
        for k, a in enumerate(BRAIN_AREAS):
            y = df.loc[df["brain_area"] == a, "auc_corrected"]
            x = i - 0.1 + (k - 1) * 0.08 + rng.uniform(-0.03, 0.03, len(y))
            label = f"Area {a}" if i == 0 else None
            ax.scatter(x, y, s=4, color=AREA_COLORS[a], alpha=0.5, lw=0, label=label)
        v = pop_stats[units][0].loc[s]
        yerr = [[v["mean"] - v["ci_low"]], [v["ci_high"] - v["mean"]]]
        ax.errorbar(i + 0.15, v["mean"], yerr=yerr, fmt="o", ms=4, color="k", capsize=0)
for ax in axes:
    ax.set_xticks(range(len(SEGMENTS)), LABELS)
axes[0].axhline(ALPHA, color="k", lw=0.5, ls="--")
axes[0].set(ylabel="Fraction significant units", ylim=(0, None), title="Single units")
for ax, title in zip(axes[1:], ("All units", "10 units (random subsets)"), strict=True):
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set(ylabel="Decoder AUC - imposter mean", title=title)
axes[1].legend(frameon=False, fontsize="small")
save_figure(fig, "q12_variable_c")
