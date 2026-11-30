"""Q11. Which brain area contains most information about variable A?

Variable A is binary (~80% ones) and equals 1 exactly when the choice (C) matches the stimulus side (B):
correct (1) vs error (0) trials. The trial segment is not given a priori, so the analysis is run on the whole
trial (``trial_start`` to ``trial_end``, inter-trial intervals excluded) and on the three segments of Q12:
``trial_start`` to ``stim_start`` (prior / engagement), ``stim_start`` to ``outcome`` (visual and motor) and
``outcome`` to ``trial_end`` (feedback). Trials with missing or non-increasing events are excluded.

Per unit and segment (``con2phys.decoding``): firing rate in each trial (rate, not count, since segment
durations depend on the outcome), ROC AUC of the rate for A = 1 vs A = 0 and information = |AUC - 0.5|,
compared with two nulls: A shuffled within the mouse, and imposter sessions (A sequences of the other mice,
keeping the slow structure of A). A unit is significant if its information exceeds the 95th percentile of its
null. Per area: fraction of significant units (logistic GEE clustered by mouse) and null-corrected information
(information minus null mean; linear mixed model, random intercepts per mouse and recording, no log since the
corrected value can be negative).

Population: cross-validated L2 logistic regression decoding of A from the rates of all units of a recording
(mouse x area), and from 20 random subsets of 10 units (decoding grows with the number of units, which differs
between areas; recordings with fewer units are skipped). Decoder AUC minus the mean of 200 imposter sessions;
per area, linear mixed model with a random intercept per mouse (one sample per recording).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from con2phys import BRAIN_AREAS, load_config
from con2phys.cache import cached
from con2phys.decoding import SEGMENTS, auc_information, compute_segment_rates, population_decoding
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import gee_fraction_levels, mixed_model_levels

ALPHA = 0.05
config = load_config()
set_style()

# %% firing rates per unit, trial and segment; information about A against the nulls
tables = cached("q11_segment_rates", lambda: compute_segment_rates(config), config)
res = auc_information(tables["rates"], tables["trials"], "variable_A", alpha=ALPHA)
print(f"{len(tables['trials'])} valid trials, {len(tables['rates'])} units")

# %% statistics per segment and area
stats = {}
for s in SEGMENTS:
    for null in ("shuffle", "imposter"):
        df = res[res["segment"] == s]
        means, contrasts = mixed_model_levels(df, f"info_{null}", "brain_area")
        stats[s, null] = gee_fraction_levels(df, f"sig_{null}", "brain_area"), means
        print(f"\n{s}, {null} null: fraction of significant units, corrected information, contrasts")
        print(stats[s, null][0].to_string(float_format="{:.3f}".format))
        print(means.to_string(float_format="{:.3g}".format))
        print(contrasts.astype(float).to_string(float_format="{:.2g}".format))

# %% figure: fraction of significant units and corrected information per segment and area (imposter null)
labels = ["Whole trial", "Trial start →\nstim start", "Stim start →\noutcome", "Outcome →\ntrial end"]
fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), layout="constrained")
for i, s in enumerate(SEGMENTS):
    for ax, table, col in zip(axes, stats[s, "imposter"], ("frac", "mean"), strict=True):
        for k, a in enumerate(BRAIN_AREAS):
            v = table.loc[a]
            ax.errorbar(
                i + (k - 1) * 0.2, v[col], yerr=[[v[col] - v["ci_low"]], [v["ci_high"] - v[col]]], fmt="o",
                ms=4, color=AREA_COLORS[a], capsize=0, label=f"Area {a}" if i == 0 else None,
            )  # fmt: skip
for ax in axes:
    ax.set_xticks(range(len(SEGMENTS)), labels)
axes[0].axhline(ALPHA, color="k", lw=0.5, ls="--")
axes[0].set(ylabel="Fraction significant units", ylim=(0, None))
axes[0].legend(frameon=False, fontsize="small")
axes[1].axhline(0, color="k", lw=0.5, ls="--")
axes[1].set(ylabel="|AUC - 0.5| - imposter mean")
save_figure(fig, "q11_variable_a")

# %% summary table for the report (imposter null): corrected information per area and contrasts per segment
rows = []
for s in SEGMENTS:
    df = res[res["segment"] == s]
    means, contrasts = mixed_model_levels(df, "info_imposter", "brain_area")
    row = {"segment": s}
    row |= {
        f"area {a}": f"{v['mean']:.3f} ({v['ci_low']:.3f}–{v['ci_high']:.3f})" for a, v in means.iterrows()
    }  # noqa: E501
    row |= {f"{c} p, d": f"{v['p']:.1g}, {v['cohen_d']:.2f}" for c, v in contrasts.astype(float).iterrows()}
    rows.append(row)
print(pd.DataFrame(rows).to_markdown(index=False))

# %% population decoding per recording, segment and unit count (imposter null)
pop = cached("q11_population", lambda: {"auc": population_decoding(tables["rates"], tables["trials"],
                                                                   "variable_A")}, config)["auc"]  # fmt: skip
rows = []
for (units, s), df in pop.groupby(["units", "segment"], sort=False):
    means, contrasts = mixed_model_levels(df, "auc_corrected", "brain_area", recording=False)
    row = {"units": units, "segment": s, "sig": f"{(df['p'] < ALPHA).sum()}/{len(df)}"}
    row |= {
        f"area {a}": f"{v['mean']:.3f} ({v['ci_low']:.3f}–{v['ci_high']:.3f})" for a, v in means.iterrows()
    }  # noqa: E501
    row |= {f"{c} p, d": f"{v['p']:.1g}, {v['cohen_d']:.2f}" for c, v in contrasts.astype(float).iterrows()}
    rows.append(row)
pop_stats = pd.DataFrame(rows)
print(pop_stats.to_markdown(index=False))

# %% figure: decoder AUC minus imposter mean per segment and area, all units and 10-unit subsets
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), layout="constrained", sharey=True)
for ax, units in zip(axes, ("all", "10"), strict=True):
    for i, s in enumerate(SEGMENTS):
        df = pop[(pop["units"] == units) & (pop["segment"] == s)]
        means, _ = mixed_model_levels(df, "auc_corrected", "brain_area", recording=False)
        for k, a in enumerate(BRAIN_AREAS):
            x = i + (k - 1) * 0.25
            y = df.loc[df["brain_area"] == a, "auc_corrected"]
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(y)), y, s=4, color=AREA_COLORS[a], alpha=0.4, lw=0)
            v = means.loc[a]
            ax.errorbar(x + 0.1, v["mean"], yerr=[[v["mean"] - v["ci_low"]], [v["ci_high"] - v["mean"]]],
                        fmt="o", ms=4, color=AREA_COLORS[a], capsize=0,
                        label=f"Area {a}" if i == 0 else None)  # fmt: skip
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_xticks(range(len(SEGMENTS)), labels)
    ax.set_title("All units" if units == "all" else f"{units} units (random subsets)")
axes[0].set(ylabel="Decoder AUC - imposter mean")
axes[0].legend(frameon=False, fontsize="small")
save_figure(fig, "q11_population")
