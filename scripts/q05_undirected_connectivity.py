"""Q5. Which brain area pair has the strongest undirected functional connectivity?

Three measures, between every pair of areas (1-2, 1-3, 2-3) recorded simultaneously:

- LFP, monopolar (as recorded) and bipolar (BPR: adjacent channels, after correction of the ADC sampling
  shift, see Q2). Coherence and weighted phase lag index (wPLI, insensitive to zero-lag coupling) of every
  cross-area channel pair,
  from 2 s Hanning-tapered epochs evenly spread over the recording, averaged over 1-100 Hz and over theta
  (trapezoidal weighting 2-4-8-16 Hz).
- Spike pairs: cross-correlograms of every cross-area unit pair. Strength = CCG count within ±5 ms /
  expected count from the CCG flanks at 20-50 ms (rate controlled, as in Q4).
- Population coupling: spike-triggered average of the population rate of the other area (Okun et al. 2015,
  definition of ibleatools ``spike_triggered_population_coupling``), at zero lag. Each unit has two
  values, one per other area; both directions are pooled for the undirected pair.

Statistics: linear mixed model per measure (log10 values, raw values for the population coupling which can
be negative), random intercept per mouse and variance component per recording (mouse x area pair).
"""

# %%
import itertools

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_lfp, load_spike_times
from con2phys.cache import cached
from con2phys.ccg import correlograms, pair_interactions
from con2phys.coupling import population_coupling
from con2phys.lfp import bipolar, coherence, epoch_spectra
from con2phys.plotting import figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels

PAIRS = ((1, 2), (1, 3), (2, 3))
PAIR_COLORS = {"1-2": "#CC79A7", "1-3": "#56B4E9", "2-3": "#D55E00"}
BAND, EPOCH_S, N_EPOCHS = (1, 100), 2, 600  # LFP coherence
THETA = (2, 4, 8, 16)  # Hz, corners of the trapezoidal theta weighting (flat 4-8 Hz, linear ramps)
WINDOW_MS, FLANK_MS, MIN_EXPECTED = 5, (20, 50), 10  # spike pair CCGs
LAGS_S = 0.08  # population coupling
config = load_config()
set_style()

# %% LFP: coherence and wPLI of every cross-area channel pair, monopolar and bipolar (cached)
freqs = np.fft.rfftfreq(int(EPOCH_S * config.fs_lfp), 1 / config.fs_lfp)


def compute_lfp() -> dict[str, pd.DataFrame]:
    """Band-averaged coherence / wPLI per cross-area channel pair, and median spectra per mouse and pair."""
    ib = (freqs >= BAND[0]) & (freqs <= BAND[1])
    w_theta = np.interp(freqs, THETA, [0, 1, 1, 0])
    w_theta /= w_theta.sum()
    lfp_pairs, spectra = [], []
    for mouse in config.mouse_ids:
        x = {"monopolar": {}, "BPR": {}}
        for area in BRAIN_AREAS:
            lfp = load_lfp(mouse, area, config, mmap=False) * 1e6
            for ref, sig in (("monopolar", lfp), ("BPR", bipolar(lfp, config.fs_lfp))):
                x[ref][area] = epoch_spectra(sig, config.fs_lfp, N_EPOCHS, int(EPOCH_S * config.fs_lfp))[1]
        for ref, (a, b) in itertools.product(x, PAIRS):
            coh, wpli = coherence(x[ref][a], x[ref][b])
            spectra.append(dict(
                mouse_id=mouse, reference=ref, pair=f"{a}-{b}", coh=coh.mean(axis=(0, 1)),
                wpli=wpli.mean(axis=(0, 1)),
            ))  # fmt: skip
            lfp_pairs.append(pd.DataFrame(dict(
                mouse_id=mouse, reference=ref, pair=f"{a}-{b}", coh=coh[..., ib].mean(axis=-1).ravel(),
                wpli=wpli[..., ib].mean(axis=-1).ravel(), coh_theta=(coh @ w_theta).ravel(),
                wpli_theta=(np.nan_to_num(wpli) @ w_theta).ravel(),
            )))  # fmt: skip
        print(f"mouse {mouse}: {[x['BPR'][a].shape[1] for a in BRAIN_AREAS]} bipolar channels")
    return {"pairs": pd.concat(lfp_pairs, ignore_index=True), "spectra": pd.DataFrame(spectra)}


tables = cached("q05_lfp", compute_lfp, config)
lfp_pairs, spectra = tables["pairs"], tables["spectra"]

# %% spikes: cross-area pair CCGs and population coupling of each unit to each other area (cached)
tscale = np.arange(-round(LAGS_S * 1e3), round(LAGS_S * 1e3) + 1) * 1e-3  # population_coupling lags, 1 ms


def compute_spikes() -> dict[str, pd.DataFrame]:
    """CCG interaction of every cross-area unit pair, population coupling of every unit to each other area."""
    units = load_all_units(config)
    unit_pairs, stpc = [], []
    for mouse, u in units.groupby("mouse_id"):
        spikes, clusters = load_spike_times(mouse, config)
        cids, areas = u["cluster_id"].to_numpy(), u["brain_area"].to_numpy()
        ccg, lags = correlograms(spikes, clusters, cids, 2 * FLANK_MS[1], 1)
        p = pair_interactions(ccg, lags, WINDOW_MS, FLANK_MS)
        p["pair"] = [f"{min(a, b)}-{max(a, b)}" for a, b in zip(areas[p["i"]], areas[p["j"]], strict=True)]
        unit_pairs.append(p[areas[p["i"]] != areas[p["j"]]].assign(mouse_id=mouse))
        for a in BRAIN_AREAS:
            for b in set(BRAIN_AREAS) - {a}:
                curves, _ = population_coupling(spikes, clusters, cids[areas == a], cids[areas == b], LAGS_S)
                stpc.append(pd.DataFrame(dict(
                    mouse_id=mouse, cluster_id=cids[areas == a], area=a, population=b,
                    pair=f"{min(a, b)}-{max(a, b)}", coupling=curves[:, tscale.size // 2], curve=list(curves),
                )))  # fmt: skip
        print(f"mouse {mouse}: {len(u)} units")
    stpc = pd.concat(stpc, ignore_index=True).dropna(subset="coupling")
    return {"unit_pairs": pd.concat(unit_pairs, ignore_index=True), "stpc": stpc}


tables = cached("q05_spikes", compute_spikes, config)
unit_pairs, stpc = tables["unit_pairs"], tables["stpc"]
n_total = unit_pairs.groupby("pair").size()
unit_pairs = unit_pairs[(unit_pairs["expected"] >= MIN_EXPECTED) & (unit_pairs["observed"] > 0)].copy()
print(f"spike pairs excluded (expected < {MIN_EXPECTED}):\n{n_total - unit_pairs.groupby('pair').size()}")

# %% statistics per measure: mean per area pair with 95% C.I. (back-transformed when log10), contrasts
for col in ("coh", "wpli", "coh_theta", "wpli_theta"):
    lfp_pairs[f"log_{col}"] = np.log10(lfp_pairs[col])
unit_pairs["log_ratio"] = np.log10(unit_pairs["observed"] / unit_pairs["expected"])
measures = {
    f"{label} {ref}": (lfp_pairs[lfp_pairs["reference"] == ref], f"log_{col}", True)
    for col, label in (("coh", "coh."), ("wpli", "wPLI"), ("coh_theta", "coh. θ"), ("wpli_theta", "wPLI θ"))
    for ref in ("monopolar", "BPR")
}
measures |= {"spike CCG": (unit_pairs, "log_ratio", True), "pop. coupling": (stpc, "coupling", False)}
results, summary = {}, []
for name, (df, col, log) in measures.items():
    means, contrasts = mixed_model_levels(df, col, "pair")
    if log:
        means[["mean", "ci_low", "ci_high"]] = 10 ** means[["mean", "ci_low", "ci_high"]]
    results[name] = means
    print(f"\n{name}\n{means.to_string(float_format='{:.4g}'.format)}")
    print(contrasts.to_string(float_format="{:.3g}".format))
    # strongest pair, and its p values / Cohen's d against the two other pairs (sign: strongest - other)
    best = means["mean"].idxmax()
    vs = contrasts[[best in c for c in contrasts.index]]
    sign = np.where([c.startswith(best) for c in vs.index], 1, -1)
    summary.append(dict(measure=name, best=best, p_max=vs["p"].max(), d_min=(sign * vs["cohen_d"]).min()))
summary = pd.DataFrame(summary).set_index("measure")
print(f"\n{summary.to_string(float_format='{:.3g}'.format)}")
print(stpc.groupby(["area", "population"])["coupling"].describe().to_string(float_format="{:.3g}".format))

# %% figure: LFP coherence / wPLI spectra, population coupling curves, means per area pair
fig, axes = plt.subplots(2, 2, figsize=figsize_mm(180, 120), layout="constrained")
fmax = 90  # Hz, display limit (shared acquisition component above ~120 Hz)
for ax, (col, label) in zip(axes[0], {"coh": "coherence", "wpli": "wPLI"}.items(), strict=True):
    shown = (freqs >= 1) & (freqs <= fmax)
    for (ref, pair), d in spectra.groupby(["reference", "pair"]):
        s = np.where(shown, np.median(np.stack(d[col]), axis=0), np.nan)
        ax.plot(freqs, s, color=PAIR_COLORS[pair], ls="-" if ref == "BPR" else "--", label=f"{pair} {ref}")
    ax.fill_between(THETA, 0, [0, 0.03, 0.03, 0], color="0.85", lw=0, zorder=-1)  # theta weighting
    ax.set(xscale="log", xlim=(1, fmax), ylim=(0, None), xlabel="Frequency (Hz)", ylabel=f"LFP {label}")
axes[0, 0].legend(
    frameon=False, fontsize="x-small", ncols=2, title="Areas, reference", title_fontsize="x-small"
)
ax = axes[1, 0]
for (a, b), d in stpc.groupby(["area", "population"]):
    pair = f"{min(a, b)}-{max(a, b)}"
    curve = np.mean(np.stack(d["curve"]), axis=0)
    ax.plot(
        tscale * 1e3, curve, color=PAIR_COLORS[pair], ls="-" if a < b else "--", label=f"{a} spikes, {b} pop."
    )
ax.set(xlabel="Lag (ms)", ylabel="Population coupling (%)")
ax.legend(frameon=False, fontsize="x-small")
FAMILY_COLORS = {"coh.": "#000000", "wPLI": "#E69F00", "coh. θ": "#56B4E9", "wPLI θ": "#009E73",
                 "spike CCG": "#CC79A7", "pop. coupling": "#D55E00"}  # fmt: skip
YLABEL = "Relative strength\n(mean / mean of the strongest pair)"


def plot_relative_strength(ax: plt.Axes, names: list[str]) -> None:
    """Mixed-model mean and 95% C.I. of each measure, divided by the mean of its strongest area pair.

    Grouped per area pair. For the spike CCG, the excess over chance (obs / exp - 1) is normalised.
    Open markers: monopolar LFP, filled: BPR LFP and spikes.
    """
    offsets = np.linspace(-0.35, 0.35, len(names))
    for k, name in enumerate(names):
        means = results[name][["mean", "ci_low", "ci_high"]]
        if name == "spike CCG":  # ratio -> excess over chance
            means = means - 1
        rel = means / means["mean"].max()
        color = FAMILY_COLORS[name.removesuffix(" monopolar").removesuffix(" BPR")]
        for m, pair in enumerate(rel.index):
            r = rel.loc[pair]
            yerr = [[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]]
            ax.errorbar(
                m + offsets[k], r["mean"], yerr=yerr, fmt="o", ms=3.5, capsize=1.5, lw=0.8, color=color,
                mfc="w" if name.endswith("monopolar") else color, label=name if m == 0 else None,
            )  # fmt: skip
    ax.axhline(0, color="k", lw=0.5)
    for m in range(len(PAIRS) - 1):
        ax.axvline(m + 0.5, color="0.8", lw=0.5)
    ax.set(xticks=range(len(PAIRS)), xticklabels=[f"Areas {a}-{b}" for a, b in PAIRS], ylabel=YLABEL)


plot_relative_strength(axes[1, 1], list(results))
axes[1, 1].legend(
    frameon=False, fontsize="xx-small", ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.12)
)
save_figure(fig, "q05_connectivity")

# %% figure: relative strength of the BPR LFP and spike measures, per area pair
fig, ax = plt.subplots(figsize=figsize_mm(120, 70), layout="constrained")
plot_relative_strength(ax, ["coh. BPR", "wPLI BPR", "spike CCG", "pop. coupling"])
ax.legend(frameon=False, fontsize="x-small", loc="upper left", bbox_to_anchor=(1, 1))
save_figure(fig, "q05_relative_strength")
