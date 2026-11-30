"""Q15. In which brain area is the neural signal most complex (stimulus to trial end segments)?

Complexity: Lempel-Ziv complexity (LZc, Lempel & Ziv 1976; Casali et al. 2013, Schartner et al. 2015) of
binarised signals, number of distinct patterns, normalised by the LZc of shuffled copies (same length and
number of ones, no temporal structure): ~1 for a random sequence, lower for a structured one.

Window: first 1.2 s after the stimulus of every valid trial (stimulus to trial end: 1st percentile 1.22 s,
median 1.51 s), so that all sequences have the same length (LZc depends on it); trials ending earlier dropped.

- LFP: per channel and trial, 600 samples, linearly detrended, Hilbert amplitude thresholded at its mean.
  Two references: BPR (adjacent channels, after correction of the ADC sampling shift, see Q2, headline) and
  monopolar. Two normalisations: shuffled binary sequence (standard), and phase-randomised signal (same
  amplitude spectrum, random phases), which removes the contribution of the power spectrum (Q2): LZc / LZc
  of the surrogate < 1 means more structure than a linear Gaussian signal with the same spectrum. Ratios per
  trial, averaged over trials per channel.
- Firing rates: per unit, spike counts in 10 ms bins, concatenated over the trial windows (120 bins per
  trial), thresholded at their mean (for rates below 100 Hz: spike / no spike in the bin). Normalised by 10
  shuffles. Units with at least 50 spikes in the windows.

Statistics: linear mixed model on log10 normalised LZc, random intercept per mouse and variance component per
mouse x area, means with 95% C.I., pairwise p values and Cohen's d; firing rates also with log10 rate as a
covariate. Combined test of BPR LFP and rate-adjusted firing rates: within-mouse permutation of the area
labels, applied jointly to both measures (omnibus and area 1 contrast).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from con2phys import BRAIN_AREAS, load_config, load_lfp, load_spike_times, load_units
from con2phys.cache import cached
from con2phys.complexity import binarize_amplitude, lz76_rows, phase_randomize
from con2phys.decoding import valid_trials
from con2phys.io import load_all_trials
from con2phys.lfp import bipolar
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels

WINDOW_S = 1.2
BIN_S, N_SHUFFLES, MIN_SPIKES = 0.01, 10, 50
config = load_config()
set_style()
trials = valid_trials(load_all_trials(config))
trials = trials[trials["trial_end"] - trials["stim_start"] >= WINDOW_S]


# %% LFP: normalised LZc per channel, BPR and monopolar (cached)
def compute_lfp() -> dict[str, pd.DataFrame]:
    """LZc per channel, mean over trials of the ratios to the shuffled and phase-randomised surrogates."""
    rng = np.random.default_rng(0)
    ns = int(WINDOW_S * config.fs_lfp)
    rows = []
    for mouse, tr in trials.groupby("mouse_id"):
        i0 = np.round(tr["stim_start"].to_numpy() * config.fs_lfp).astype(int)
        for area in BRAIN_AREAS:
            lfp = load_lfp(mouse, area, config, mmap=False)
            for ref in ("BPR", "monopolar"):
                sig = bipolar(lfp, config.fs_lfp) if ref == "BPR" else lfp
                seg = sig[:, i0[:, None] + np.arange(ns)]  # (channels, trials, samples)
                nc, nt = seg.shape[:2]
                b = binarize_amplitude(seg).reshape(nc * nt, ns)
                lz, lz_shuffle = lz76_rows(b)
                lz_phase, _ = lz76_rows(binarize_amplitude(phase_randomize(seg, rng)).reshape(nc * nt, ns), 0)
                for name, x in (("lzc", lz), ("lzc_shuffle", lz / lz_shuffle), ("lzc_phase", lz / lz_phase)):
                    rows_ref = x.reshape(nc, nt).mean(axis=1)
                    if name == "lzc":
                        df = pd.DataFrame({"mouse_id": mouse, "brain_area": area, "reference": ref,
                                           "channel": np.arange(nc), name: rows_ref})  # fmt: skip
                    else:
                        df[name] = rows_ref
                rows.append(df)
        print(f"mouse {mouse}: {len(tr)} trials")
    return {"channels": pd.concat(rows, ignore_index=True)}


lfp = cached("q15_lfp", compute_lfp, config)["channels"]


# %% firing rates: normalised LZc per unit (cached)
def compute_spikes() -> dict[str, pd.DataFrame]:
    """LZc of the binarised 10 ms spike counts of every unit, concatenated over the trial windows."""
    nb = int(round(WINDOW_S / BIN_S))
    rows = []
    for mouse, tr in trials.groupby("mouse_id"):
        edges = tr["stim_start"].to_numpy()[:, None] + np.arange(nb + 1) * BIN_S  # (trials, nb + 1)
        spikes, clusters = load_spike_times(mouse, config)
        units = load_units(mouse, config)
        counts = np.stack([np.diff(np.searchsorted(spikes[clusters == c], edges), axis=1).ravel()
                           for c in units["cluster_id"]])  # fmt: skip
        b = counts > counts.mean(axis=1, keepdims=True)
        lz, lz_shuffle = lz76_rows(b, N_SHUFFLES)
        rows.append(pd.DataFrame({
            "mouse_id": mouse, "cluster_id": units["cluster_id"], "brain_area": units["brain_area"],
            "n_spikes": counts.sum(axis=1), "rate": counts.sum(axis=1) / (len(tr) * WINDOW_S),
            "fraction": b.mean(axis=1), "lzc": lz, "lzc_shuffle": lz / lz_shuffle,
        }))  # fmt: skip
        print(f"mouse {mouse}: {len(units)} units")
    return {"units": pd.concat(rows, ignore_index=True)}


spk = cached("q15_spikes", compute_spikes, config)["units"]
spk = spk[spk["n_spikes"] >= MIN_SPIKES].assign(log_rate=lambda d: np.log10(d["rate"]))

# %% statistics: mixed model on log10 normalised LZc (firing rates: also with log10 rate as a covariate)
CONDITIONS = {
    "LFP BPR, shuffle": (lfp[lfp["reference"] == "BPR"], "lzc_shuffle"),
    "LFP BPR, phase rand.": (lfp[lfp["reference"] == "BPR"], "lzc_phase"),
    "LFP monopolar, shuffle": (lfp[lfp["reference"] == "monopolar"], "lzc_shuffle"),
    "LFP monopolar, phase rand.": (lfp[lfp["reference"] == "monopolar"], "lzc_phase"),
    "Firing rates, shuffle": (spk, "lzc_shuffle"),
    "Firing rates, shuffle, rate covariate": (spk, "lzc_shuffle"),
}
results = {}
for name, (d, col) in CONDITIONS.items():
    d = d.assign(log=np.log10(d[col]))
    covariates = ["log_rate"] if "covariate" in name else None
    means, contrasts = mixed_model_levels(d, "log", "brain_area", covariates=covariates)
    means[["mean", "ci_low", "ci_high"]] = 10 ** means[["mean", "ci_low", "ci_high"]]
    results[name] = means
    print(f"\n{name} (geometric mean)\n{means.to_string(float_format='{:.4g}'.format)}")
    print(contrasts.to_string(float_format="{:.3g}".format))
    if covariates:
        print("slope (log10 LZc per log10 Hz)")
        print(means.attrs["slopes"].to_string(float_format="{:.3g}".format))
r = spearmanr(spk["rate"], spk["lzc_shuffle"])
print(f"\nfiring rates: Spearman LZc vs rate rho = {r.statistic:.2f}, p = {r.pvalue:.2g}, n = {len(spk)}")

# %% combined test, BPR LFP + rate-adjusted firing rates: within-mouse permutation of the area labels
# One value per recording and measure: mean log10 LZc / shuffled, units adjusted with the mixed model rate
# slope. Centred within mouse and scaled to SD units per measure, so that both measures weigh equally. The
# same relabelling is applied to both measures of a mouse, which keeps their dependence. Statistics: omnibus
# = sum of squared area means, area 1 contrast = mean centred area 1 value, summed over measures.
slope = results["Firing rates, shuffle, rate covariate"].attrs["slopes"].loc["log_rate", "coef"]
samples = {
    "LFP BPR": lfp[lfp["reference"] == "BPR"].assign(y=lambda d: np.log10(d["lzc_shuffle"])),
    "Firing rates (rate adj.)": spk.assign(y=lambda d: np.log10(d["lzc_shuffle"]) - slope * d["log_rate"]),
}
rec = {k: d.groupby(["mouse_id", "brain_area"])["y"].mean().unstack().dropna() for k, d in samples.items()}
mice = sorted(set.intersection(*[set(m.index) for m in rec.values()]))
D = np.stack([(c := m.loc[mice].to_numpy() - m.loc[mice].to_numpy().mean(axis=1, keepdims=True)) / c.std()
              for m in rec.values()])  # fmt: skip  # (measures, mice, areas)


def perm_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Omnibus and area 1 statistics per measure, from centred values ``(..., measures, mice, areas)``."""
    mean = x.mean(axis=-2)
    return (mean**2).sum(axis=-1), mean[..., 0]


def perm_p(null: np.ndarray, obs: float) -> float:
    """One-sided permutation p value, the observed value counted in the null."""
    return (1 + np.sum(null >= obs - 1e-12)) / (1 + null.size)


N_PERM, N_BOOT = 10_000, 10_000
rng = np.random.default_rng(0)
perms = rng.permuted(np.broadcast_to(np.arange(3), (N_PERM, len(mice), 3)), axis=-1)
omni, c1 = perm_stats(D)
omni_null, c1_null = perm_stats(np.take_along_axis(D[None], perms[:, None], axis=-1))
combined = {}
for k, name in enumerate([*rec, "Combined"]):
    o, o0, c, c0 = (omni.sum(), omni_null.sum(1), c1.sum(), c1_null.sum(1)) if name == "Combined" else \
        (omni[k], omni_null[:, k], c1[k], c1_null[:, k])  # fmt: skip
    combined[name] = {"omnibus": perm_p(o0, o), "area 1 > others": perm_p(c0, c),
                      "area 1 two-sided": perm_p(np.abs(c0), abs(c))}  # fmt: skip
print(
    f"\ncombined permutation test ({len(mice)} mice, {N_PERM} permutations, p floor {1 / (N_PERM + 1):.1g})"
)
print(pd.DataFrame(combined).T.to_string(float_format="{:.4f}".format))
# area means (SD units), averaged over the two measures, 95% C.I. from a bootstrap over mice
boot = D.mean(axis=0)[rng.integers(0, len(mice), (N_BOOT, len(mice)))].mean(axis=1)
area_means = pd.DataFrame({"mean": D.mean(axis=(0, 1)), "ci_low": np.percentile(boot, 2.5, axis=0),
                           "ci_high": np.percentile(boot, 97.5, axis=0)}, index=BRAIN_AREAS)  # fmt: skip
print(f"\ncentred area means (SD units), mean of the 2 measures\n{area_means.round(3)}")
print("per measure:\n", pd.DataFrame(D.mean(axis=1), index=list(rec), columns=BRAIN_AREAS).round(3))
for k, d in zip(rec, D, strict=True):
    n_top, n_12 = (d.argmax(axis=1) == 0).sum(), (d[:, 0] > d[:, 1]).sum()
    print(f"{k}: area 1 highest in {n_top}, area 1 > 2 in {n_12} of {len(mice)} mice")

# %% figure: normalised LZc per area for every condition, LZc vs firing rate
fig, axes = plt.subplots(1, 4, figsize=figsize_mm(180, 55), layout="constrained")
panels = (
    ("LFP BPR, shuffle", "LFP monopolar, shuffle"),
    ("LFP BPR, phase rand.", "LFP monopolar, phase rand."),
    ("Firing rates, shuffle", "Firing rates, shuffle, rate covariate"),
)
for ax, keys in zip(axes[:3], panels, strict=True):
    offsets = np.linspace(-0.15, 0.15, len(keys)) if len(keys) > 1 else [0]
    for name, dx in zip(keys, offsets, strict=True):
        mfc = "w" if "monopolar" in name or "covariate" in name else None
        for area, row in results[name].iterrows():
            yerr = [[row["mean"] - row["ci_low"]], [row["ci_high"] - row["mean"]]]
            ax.errorbar(area + dx, row["mean"], yerr=yerr, fmt="o", ms=3.5, capsize=1.5, lw=0.8,
                        color=AREA_COLORS[area], mfc=mfc or AREA_COLORS[area])  # fmt: skip
        if len(keys) > 1:
            label = "rate adjusted" if "covariate" in name else name.split(",")[0].removeprefix("LFP ")
            ax.plot([], [], "o", color="k", ms=3.5, mfc=mfc or "k", label=label)
    ax.set(xticks=BRAIN_AREAS, xticklabels=[f"Area {a}" for a in BRAIN_AREAS], xlim=(0.5, 3.5))
    if len(keys) > 1:
        ax.legend(frameon=False, fontsize="xx-small")
axes[0].set(ylabel="LZc / LZc shuffled", title="LFP")
axes[1].set(ylabel="LZc / LZc phase randomised", title="LFP")
axes[2].set(ylabel="LZc / LZc shuffled", title="Firing rates")
for area, g in spk.groupby("brain_area"):
    axes[3].scatter(g["rate"], g["lzc_shuffle"], s=3, alpha=0.5, lw=0, color=AREA_COLORS[area],
                    label=f"Area {area}")  # fmt: skip
axes[3].set(xscale="log", xlabel="Firing rate in the windows (Hz)", ylabel="LZc / LZc shuffled")
axes[3].legend(frameon=False, fontsize="xx-small", markerscale=2)
save_figure(fig, "q15_complexity")
