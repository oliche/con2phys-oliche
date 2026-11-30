"""Q4. In which brain area are pairwise spike train interactions strongest at the 100 ms timescale?

Cross-correlograms (spikeinterface) of all unit pairs within each area and mouse. Interaction strength
of a pair = CCG count within ±100 ms / expected count from the CCG flanks at 500-1000 ms (rate controlled,
also removes co-modulation slower than the flanks, e.g. brain state). Zero lag is included: shared input
counts as an interaction. The ±3 ms window (flanks 10-25 ms) is kept as a reference for fast synchrony.

Statistics on log10(observed / expected): linear mixed model with a random intercept per mouse and a
variance component per mouse x area (pairs nested in recordings, area differences tested against their
variability across mice), geometric means with 95% C.I., pairwise p values and Cohen's d.
"""

# %%
from functools import partial
from itertools import combinations

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_spike_times
from con2phys.cache import cached
from con2phys.ccg import correlograms, pair_interactions
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels

# timescale: (interaction half-width, baseline flanks, bin size) in ms
TIMESCALES = {"100ms": (100, (500, 1000), 10), "3ms": (3, (10, 25), 1)}
MIN_EXPECTED = 10  # pairs with fewer expected coincidences in the window are excluded
config = load_config()
set_style()


# %% pair table: one row per pair of units of the same area and mouse
def compute_pairs(window_ms: float, flank_ms: tuple[float, float], bin_ms: float) -> dict[str, pd.DataFrame]:
    """Observed and expected CCG counts in the interaction window for all within-area unit pairs."""
    pairs = []
    for (mouse_id, area), u in load_all_units(config).groupby(["mouse_id", "brain_area"]):
        spikes, clusters = load_spike_times(mouse_id, config)
        ccg, lags = correlograms(spikes, clusters, u["cluster_id"].to_numpy(), 2 * flank_ms[1], bin_ms)
        df = pair_interactions(ccg, lags, window_ms, flank_ms)
        pairs.append(df.assign(mouse_id=mouse_id, brain_area=area))
    return {"pairs": pd.concat(pairs, ignore_index=True)}


# %% per timescale: mixed model on log10(observed / expected), pairwise p and Cohen's d, figure
for name, (window_ms, flank_ms, bin_ms) in TIMESCALES.items():
    pairs = cached(f"q04_pairs_{name}", partial(compute_pairs, window_ms, flank_ms, bin_ms), config)["pairs"]
    n_total = pairs.groupby("brain_area").size()
    pairs = pairs[(pairs["expected"] >= MIN_EXPECTED) & (pairs["observed"] > 0)].copy()
    pairs["log_ratio"] = np.log10(pairs["observed"] / pairs["expected"])

    means, contrasts = mixed_model_levels(pairs, "log_ratio", "brain_area")
    per_mouse = 10 ** pairs.groupby(["mouse_id", "brain_area"])["log_ratio"].mean().unstack()
    summary = pd.DataFrame({
        "n_pairs": means["n"], "n_excluded": n_total - means["n"], "ratio": 10 ** means["mean"],
        "ci_low": 10 ** means["ci_low"], "ci_high": 10 ** means["ci_high"],
    })  # fmt: skip
    print(f"\n±{window_ms} ms\n{summary.to_string(float_format='{:.3g}'.format)}")
    print(contrasts.astype(float).to_string(float_format="{:.2g}".format))
    for a, b in combinations(BRAIN_AREAS, 2):
        print(f"area {b} above area {a} in {(per_mouse[b] > per_mouse[a]).sum()} / {len(per_mouse)} mice")
    x = {a: pairs.loc[pairs["brain_area"] == a, "log_ratio"] for a in BRAIN_AREAS}

    # distribution of observed / expected per area over pairs, geometric mean per mouse and model estimate
    fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), layout="constrained", width_ratios=(2, 1))
    bins = np.linspace(-0.3, 0.5, 81)
    for a in BRAIN_AREAS:
        axes[0].hist(x[a], bins=bins, density=True, histtype="step", color=AREA_COLORS[a], label=f"Area {a}")
    axes[0].axvline(0, color="k", lw=0.5, ls="--")
    axes[0].set(xlabel=f"log10(observed / expected), ±{window_ms} ms", ylabel="Density")
    axes[0].legend(frameon=False, fontsize="small")
    axes[1].plot(BRAIN_AREAS, per_mouse[list(BRAIN_AREAS)].T, color="0.7", lw=0.5, marker=".", ms=3)
    for a in BRAIN_AREAS:
        yerr = [
            [summary.loc[a, "ratio"] - summary.loc[a, "ci_low"]],
            [summary.loc[a, "ci_high"] - summary.loc[a, "ratio"]],
        ]
        axes[1].errorbar(
            a + 0.15, summary.loc[a, "ratio"], yerr=yerr, color=AREA_COLORS[a], marker="o", capsize=2
        )
    axes[1].axhline(1, color="k", lw=0.5, ls="--")
    axes[1].set(
        xticks=BRAIN_AREAS,
        xlim=(0.7, 3.4),
        xlabel="Brain area",
        ylabel="Observed / expected\n(mice: grey, model: colour)",
    )
    save_figure(fig, f"q04_interactions_{name}")
