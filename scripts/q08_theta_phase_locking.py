"""Q8. In which brain area are spikes most strongly phase-locked to its own LFP in the 4-10 Hz range?

- Theta phase: angle of the analytic signal of the 4-10 Hz band-passed LFP (zero-phase Butterworth, order 3
  forward and backward), on every channel of the unit's own area. Two references: monopolar (as recorded)
  and bipolar (BPR: adjacent channels, after correction of the ADC sampling shift, see Q2). Two versions:
  as recorded, and after removal of the phase of the NP1 LFP band hardware (first-order high-pass at 0.5 Hz,
  low-pass at 500 Hz, 572.4 us delay). The AP band filters shift spike times by ~-30 us (< 0.1 deg at
  theta): ignored.
- Locking strength: pairwise phase consistency across 10 s epochs (PPC1, Vinck et al. 2012), unbiased by the
  spike count and insensitive to bursts. Units have no channel position: PPC is computed on every channel
  of the area and the median across channels is kept.
- Randomization (hardware corrected phases): each spike train is circularly shifted against the LFP by
  random offsets (>= 20 s), which keeps the spike train and LFP statistics and only breaks their timing.
  Unit p value = rank of the observed PPC among the shuffles; area p value = rank of the observed mean PPC of
  the area among the means of the shuffles.
- Units with at least 50 spikes, no other QC (as in Q1).

Statistics: linear mixed model on raw PPC (can be negative, no log), random intercept per mouse and variance
component per recording, per reference / hardware correction.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_lfp, load_spike_times
from con2phys.cache import cached
from con2phys.lfp import band_phase, bipolar, power_spectrum
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels, ppc

BAND = (4, 10)  # Hz
EPOCH_S = 10  # PPC1 epochs
EDGE_S = 2  # spikes this close to the recording edges are dropped (FFT filtering wrap-around)
MIN_SPIKES = 50
N_SHUFFLES, MIN_SHIFT_S = 100, 20
CONDITIONS = [(ref, hw) for ref in ("monopolar", "BPR") for hw in (False, True)]
config = load_config()
set_style()


# %% theta phase locking of every unit to the LFP of its own area, 4 conditions (cached)
def compute_ppc() -> dict[str, pd.DataFrame]:
    """PPC1 and preferred phase of every unit, median over the channels of its area."""
    units = load_all_units(config)
    units = units[units["n_spikes"] >= MIN_SPIKES]
    rows = []
    for mouse, u in units.groupby("mouse_id"):
        spikes, clusters = load_spike_times(mouse, config)
        for area in BRAIN_AREAS:
            lfp = load_lfp(mouse, area, config, mmap=False)
            ns = lfp.shape[1]
            sel = (spikes > EDGE_S) & (spikes < ns / config.fs_lfp - EDGE_S)
            t, c = spikes[sel], clusters[sel]
            for ref in ("monopolar", "BPR"):
                sig = lfp if ref == "monopolar" else bipolar(lfp, config.fs_lfp)
                for hw in (False, True):
                    phase = band_phase(sig, config.fs_lfp, BAND, hardware=hw)
                    for cid in u.loc[u["brain_area"] == area, "cluster_id"]:
                        ts = t[c == cid]
                        idx = np.round(ts * config.fs_lfp).astype(int)
                        z = np.exp(1j * phase[:, idx].T)  # (n_spikes, n_channels)
                        rows.append(dict(
                            mouse_id=mouse, cluster_id=cid, brain_area=area, reference=ref, hardware=hw,
                            n=ts.size, ppc=np.median(ppc(z, (ts // EPOCH_S).astype(int))),
                            phase=np.angle(z.mean(axis=0).sum()),
                        ))  # fmt: skip
        print(f"mouse {mouse}: {len(u)} units")
    return {"units": pd.DataFrame(rows)}


df = cached("q08_ppc", compute_ppc, config)["units"]


# %% theta prominence of every recording: 5-9 Hz excess over a power law fitted on 2-4 and 10-20 Hz (cached)
def compute_psd() -> dict[str, pd.DataFrame]:
    """Welch PSD per recording and reference, median over channels."""
    rows = []
    for mouse in config.mouse_ids:
        for area in BRAIN_AREAS:
            lfp = load_lfp(mouse, area, config, mmap=False)
            for ref in ("monopolar", "BPR"):
                sig = lfp if ref == "monopolar" else bipolar(lfp, config.fs_lfp)
                freqs, psd = power_spectrum(sig * 1e6, config.fs_lfp, reduce=None)
                rows.append(dict(mouse_id=mouse, brain_area=area, reference=ref, psd=np.median(psd, axis=0)))
        print(f"mouse {mouse}")
    return {"recordings": pd.DataFrame(rows)}


psd = cached("q08_psd", compute_psd, config)["recordings"]
freqs = np.fft.rfftfreq(2 * config.fs_lfp, 1 / config.fs_lfp)  # power_spectrum: 2 s Welch segments
fit = ((freqs >= 2) & (freqs <= 4)) | ((freqs >= 10) & (freqs <= 20))
peak = (freqs >= 5) & (freqs <= 9)


def prominence(p: np.ndarray) -> float:
    """Mean 5-9 Hz excess (dB) of a PSD over the power law fitted (log-log) on 2-4 and 10-20 Hz."""
    coef = np.polyfit(np.log10(freqs[fit]), np.log10(p[fit]), 1)
    return 10 * np.mean(np.log10(p[peak]) - np.polyval(coef, np.log10(freqs[peak])))


psd["prominence"] = psd["psd"].apply(prominence)
rec = df[df["hardware"]].groupby(["mouse_id", "brain_area", "reference"])["ppc"].mean().rename("ppc")
rec = psd.drop(columns="psd").merge(rec.reset_index(), on=["mouse_id", "brain_area", "reference"])
print("\ntheta prominence (dB) and mean PPC per recording, Spearman correlation across mice:")
for (ref, area), g in rec.groupby(["reference", "brain_area"]):
    r = spearmanr(g["prominence"], g["ppc"])
    print(f"{ref:9s} area {area}: prominence {g['prominence'].median():5.2f} dB "
          f"[{g['prominence'].min():.2f}, {g['prominence'].max():.2f}], "
          f"rho = {r.statistic:.2f}, p = {r.pvalue:.2g}")  # fmt: skip
# unit level: does the area effect survive the theta prominence of the recording as a covariate?
units_prom = df[df["hardware"]].merge(psd.drop(columns="psd"), on=["mouse_id", "brain_area", "reference"])
for ref, d in units_prom.groupby("reference"):
    m = smf.mixedlm(
        "ppc ~ C(brain_area) + prominence", d, groups=d["mouse_id"], re_formula="1",
        vc_formula={"recording": "0 + C(brain_area)"},
    ).fit()  # fmt: skip
    print(f"\n{ref}: ppc ~ area + prominence, random intercept per mouse, variance component per recording")
    print(m.summary().tables[1])

# %% figure: mean PPC per recording vs theta prominence
fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 60), layout="constrained")
for (area, ref), d in psd.groupby(["brain_area", "reference"]):
    axes[0].plot(freqs, np.median(np.stack(d["psd"]), axis=0), color=AREA_COLORS[area],
                 ls="--" if ref == "monopolar" else "-", label=f"Area {area} {ref}")  # fmt: skip
axes[0].axvspan(5, 9, color="0.9", lw=0, zorder=-1)
axes[0].set(xscale="log", yscale="log", xlim=(1, 40), xlabel="Frequency (Hz)", ylabel="PSD (uV²/Hz)")
axes[0].legend(frameon=False, fontsize="xx-small")
for ax, (ref, d) in zip(axes[1:], rec.groupby("reference", sort=False), strict=True):
    for area, g in d.groupby("brain_area"):
        ax.scatter(g["prominence"], g["ppc"], s=8, color=AREA_COLORS[area], label=f"Area {area}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="Theta prominence (dB)", ylabel="Mean PPC per recording", title=ref)
axes[1].legend(frameon=False, fontsize="x-small")
save_figure(fig, "q08_theta_prominence")


# %% randomization: PPC of circularly shifted spike trains, hardware corrected phases (cached)
def compute_shuffle() -> dict[str, pd.DataFrame]:
    """Observed PPC1 and preferred phase of every unit, and PPC1 of ``N_SHUFFLES`` shifted spike trains."""
    rng = np.random.default_rng(0)
    units = load_all_units(config)
    units = units[units["n_spikes"] >= MIN_SPIKES]
    rows = []
    for mouse, u in units.groupby("mouse_id"):
        spikes, clusters = load_spike_times(mouse, config)
        for area in BRAIN_AREAS:
            lfp = load_lfp(mouse, area, config, mmap=False)
            t0, t1 = EDGE_S, lfp.shape[1] / config.fs_lfp - EDGE_S
            sel = (spikes > t0) & (spikes < t1)
            t, c = spikes[sel], clusters[sel]
            for ref in ("monopolar", "BPR"):
                sig = lfp if ref == "monopolar" else bipolar(lfp, config.fs_lfp)
                zlfp = np.exp(1j * band_phase(sig, config.fs_lfp, BAND, hardware=True))  # complex64
                for cid in u.loc[u["brain_area"] == area, "cluster_id"]:
                    ts = t[c == cid]
                    shifts = np.r_[0, rng.uniform(MIN_SHIFT_S, t1 - t0 - MIN_SHIFT_S, N_SHUFFLES)]
                    values = np.zeros(shifts.size)
                    for k, shift in enumerate(shifts):
                        tk = t0 + (ts - t0 + shift) % (t1 - t0)
                        z = zlfp[:, np.round(tk * config.fs_lfp).astype(int)].T
                        values[k] = np.median(ppc(z, (tk // EPOCH_S).astype(int)))
                        if k == 0:
                            phase = np.angle(z.mean(axis=0).sum())
                    rows.append(dict(
                        mouse_id=mouse, cluster_id=cid, brain_area=area, reference=ref, n=ts.size,
                        ppc=values[0], phase=phase, null=values[1:],
                        p=(1 + np.sum(values[1:] >= values[0])) / (1 + N_SHUFFLES),
                    ))  # fmt: skip
        print(f"mouse {mouse}: {len(u)} units")
    return {"units": pd.DataFrame(rows)}


shuffle = cached("q08_shuffle", compute_shuffle, config)["units"]
for ref, d in shuffle.groupby("reference"):
    print(f"\nrandomization, {ref}, hardware corrected")
    for area, g in d.groupby("brain_area"):
        null_means = np.stack(g["null"]).mean(axis=0)
        p_area = (1 + np.sum(null_means >= g["ppc"].mean())) / (1 + N_SHUFFLES)
        print(
            f"area {area}: mean PPC {g['ppc'].mean():.4g}, null mean {null_means.mean():.2g} "
            f"[{np.percentile(null_means, 2.5):.2g}, {np.percentile(null_means, 97.5):.2g}], "
            f"p = {p_area:.3g}, "
            f"locked units (p < 0.05): {np.mean(g['p'] < 0.05):.0%} of {len(g)}"
        )

# %% statistics per condition: mean PPC per area with 95% C.I., contrasts
results = {}
for ref, hw in CONDITIONS:
    d = df[(df["reference"] == ref) & (df["hardware"] == hw)]
    means, contrasts = mixed_model_levels(d, "ppc", "brain_area")
    results[(ref, hw)] = means
    print(f"\n{ref}, hardware filter correction: {hw}\n{means.to_string(float_format='{:.4g}'.format)}")
    print(contrasts.to_string(float_format="{:.3g}".format))

# effect of the hardware filter correction: PPC ratio and preferred phase shift per unit
w = df.pivot_table(index=["mouse_id", "cluster_id", "reference"], columns="hardware", values=["ppc", "phase"])
dphase = pd.Series(np.angle(np.exp(1j * (w[("phase", True)] - w[("phase", False)]))), index=w.index)
dphase = np.rad2deg(dphase)
dppc = w[("ppc", True)] - w[("ppc", False)]
print("\nhardware correction (corrected - raw):")
print(pd.DataFrame({"dppc": dppc, "dphase_deg": dphase}).groupby("reference").describe().T.to_string())

# %% figure: mean PPC per area and condition, hardware effect, PPC distributions vs shuffles, preferred phases
fig, axes = plt.subplots(2, 2, figsize=figsize_mm(180, 120), layout="constrained")
axes = axes.ravel()
ax = axes[0]
offsets = np.linspace(-0.3, 0.3, len(CONDITIONS))
for k, (ref, hw) in enumerate(CONDITIONS):
    m = results[(ref, hw)]
    for area in BRAIN_AREAS:
        r = m.loc[area]
        ax.errorbar(
            area + offsets[k], r["mean"], yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
            fmt="os"[hw], ms=3.5, capsize=1.5, lw=0.8, color=AREA_COLORS[area],
            mfc="w" if ref == "monopolar" else AREA_COLORS[area],
        )  # fmt: skip
for ref, hw in CONDITIONS:  # legend entries
    ax.plot([], [], "os"[hw], color="k", mfc="w" if ref == "monopolar" else "k", ms=3.5,
            label=f"{ref}{', HW corr.' if hw else ''}")  # fmt: skip
ax.axhline(0, color="k", lw=0.5)
ax.set(xticks=BRAIN_AREAS, xticklabels=[f"Area {a}" for a in BRAIN_AREAS], ylabel="Theta PPC (4-10 Hz)")
ax.legend(frameon=False, fontsize="xx-small")

ax = axes[1]
for ref, ls in (("monopolar", "--"), ("BPR", "-")):
    ax.hist(dphase.xs(ref, level="reference"), bins=np.linspace(-12, 3, 61), histtype="step", ls=ls,
            color="k", label=ref)  # fmt: skip
ax.set(xlabel="Preferred phase shift,\nHW corrected (filters only) - raw (deg)", ylabel="Units")
ax.legend(frameon=False, fontsize="x-small")

ax = axes[2]
for (ref, area), g in shuffle.groupby(["reference", "brain_area"]):
    ls = "--" if ref == "monopolar" else "-"
    for x, kw in ((g["ppc"], dict(lw=1)), (np.concatenate(g["null"].to_list()), dict(lw=0.5, alpha=0.5))):
        x = np.sort(x)
        ax.plot(x, np.arange(1, x.size + 1) / x.size, ls=ls, color=AREA_COLORS[area], **kw)
for ref, ls in (("monopolar", "--"), ("BPR", "-")):  # legend entries
    ax.plot([], [], ls=ls, color="k", label=ref)
ax.plot([], [], color="k", lw=0.5, alpha=0.5, label="shuffles")
ax.axvline(0, color="k", lw=0.5)
ax.set_xscale("symlog", linthresh=1e-4)
ax.set(xlim=(-1e-3, 0.5), xlabel="Theta PPC per unit (HW corr.)", ylabel="Cumulative fraction")
ax.legend(frameon=False, fontsize="x-small")

ax = axes[3]
bins = np.linspace(-180, 180, 37)
d = shuffle[(shuffle["reference"] == "monopolar") & (shuffle["p"] < 0.05)]
for area, g in d.groupby("brain_area"):
    ax.hist(np.rad2deg(g["phase"]), bins=bins, histtype="step", density=True, color=AREA_COLORS[area],
            label=f"Area {area}")  # fmt: skip
ax.set(xlabel="Preferred theta phase (deg)\nmonopolar, HW corr., locked units", ylabel="Density",
       xticks=[-180, -90, 0, 90, 180])  # fmt: skip
ax.legend(frameon=False, fontsize="x-small")
save_figure(fig, "q08_theta_phase_locking")
