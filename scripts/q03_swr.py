"""Q3. Which brain area (if any) has the highest density of ripples?

Detection per dataset (mouse x area) on the bipolar LFP (adjacent channel differences): 120-220 Hz zero-phase
band-pass, Hilbert envelope smoothed (4 ms Gaussian), robust z-score per channel (median / 1.4826 MAD).
Hysteresis per channel: segments above 3 SD reaching 7 SD. Segments overlapping in time on adjacent channels
are connected and must span >= 8 contiguous channels; overlapping components form a single event; events
closer than 15 ms are merged; events of 20-300 ms are kept. Events spanning more than half of the valid
channels are rejected as whole-probe artefacts (a shared component whose amplitude varies by ~10% across
channels, so that the bipolar residual still crosses the threshold).

No ADC shift correction: in the ripple band the inter-channel delay is zero (the zero-lag component shared by
all channels dominates) and the correction (fitted at 10-80 Hz) increases the bipolar residual. Bipolar pairs
straddling an ADC cycle reset are excluded: their envelope is heavy-tailed (group-specific bursts), which the
per-channel MAD normalisation does not remove.

Spiking validation: peri-event rate of each unit around the events of its own area. Ripples = detected events
with a significant increase of the area's multi-unit spiking within +/- 25 ms of the peak relative to the
event's flanks (250-500 ms, one-sided Poisson test, p < 0.05). Ripple density = ripples per minute of
recording; linear mixed model on the density per recording with a random intercept per mouse.
Viewer cells run interactively (%gui qt).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from viewephys.gui import viewephys

from con2phys import load_config
from con2phys.io import BRAIN_AREAS, load_lfp, load_spike_times, load_units
from con2phys.lfp import adc_cycle, channel_delays
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import cohen_d
from con2phys.swr import detect_ripples, event_spike_modulation, ripple_band, ripple_zscore

BAND = (120, 220)  # Hz
LOW, HIGH = 3, 7  # hysteresis thresholds (robust SD)
MIN_CHANNELS = 8  # minimum number of contiguous channels per event
MAX_FRACTION = 0.5  # events spanning more than this fraction of the valid channels are rejected
PETH_WIN, PETH_BIN = 0.5, 0.005  # peri-event window half-width and bin (s)
CENTER, FLANKS = 0.025, (0.25, 0.5)  # spiking modulation: |t| < CENTER vs FLANKS[0] < |t| < FLANKS[1] (s)
MIN_PERI_SPIKES = 50  # units with fewer spikes in the peri-event windows are excluded from the unit analysis
ALPHA = 0.05  # per-event spiking modulation test
DISPLAY_MICE = (1, 10)  # displayed recordings: a clean one and one with whole-probe artefacts
T0, DURATION = 600, 120  # displayed window (s)
config = load_config()
fs = config.fs_lfp
set_style()

# %% detection on all datasets (bipolar)
events, recordings = [], []
for mouse in config.mouse_ids:
    for area in BRAIN_AREAS:
        lfp = load_lfp(mouse, area, config)
        reset = np.diff(adc_cycle(channel_delays(lfp, fs))) < 0  # bipolar pairs straddling an ADC reset
        z = ripple_zscore(ripple_band(np.diff(lfp, axis=0), fs, BAND), fs)
        z[reset] = 0  # excluded, breaks the channel contiguity
        ev = detect_ripples(z, fs, low=LOW, high=HIGH, min_channels=MIN_CHANNELS)
        n_valid = z.shape[0] - reset.sum()
        events.append(ev[ev.n_channels <= MAX_FRACTION * n_valid].assign(mouse_id=mouse, brain_area=area))
        recordings.append(dict(mouse_id=mouse, brain_area=area, duration=lfp.shape[1] / fs, n_valid=n_valid))
        print(
            f"mouse {mouse} area {area}: {n_valid} valid channels, {len(events[-1])} / {len(ev)} events kept"
        )
events, recordings = pd.concat(events, ignore_index=True), pd.DataFrame(recordings)

# %% spiking around the events: peri-event rate of each unit of the same area, per-event modulation test
edges = np.arange(-PETH_WIN, PETH_WIN + PETH_BIN / 2, PETH_BIN)
t = edges[:-1] + PETH_BIN / 2
peths, units, tests = [], [], []
for mouse in config.mouse_ids:
    u = load_units(mouse, config).drop(columns="waveform")
    spikes, clusters = load_spike_times(mouse, config)
    for area in BRAIN_AREAS:
        ev = events.query("mouse_id == @mouse & brain_area == @area")
        ua = u[(u.brain_area == area) & (u.n_spikes > 0)]
        sel = np.isin(clusters, ua.cluster_id)
        st, sc = spikes[sel], clusters[sel]
        tests.append(event_spike_modulation(ev.peak.to_numpy(), st, CENTER, FLANKS).set_index(ev.index))
        if ev.empty:
            continue
        peaks = ev.peak.to_numpy()
        i0, i1 = np.searchsorted(st, peaks - PETH_WIN), np.searchsorted(st, peaks + PETH_WIN)
        idx = np.concatenate([np.arange(a, b) for a, b in zip(i0, i1, strict=True)])
        dt = st[idx] - np.repeat(peaks, i1 - i0)
        row = pd.Series(np.arange(len(ua)), index=ua.cluster_id).reindex(sc[idx]).to_numpy()
        counts = np.zeros((len(ua), t.size))
        np.add.at(counts, (row, np.clip(np.digitize(dt, edges) - 1, 0, t.size - 1)), 1)
        peths.append(
            counts / (peaks.size * PETH_BIN) / ua.firing_rate.to_numpy()[:, None]
        )  # rate / mean rate
        units.append(
            ua[["mouse_id", "cluster_id", "brain_area"]].assign(n_events=peaks.size, n_peri=counts.sum(1))
        )
events = events.join(pd.concat(tests))
events["ripple"] = (events.p < ALPHA) & (events.n_center > events.expected)
peths, units = np.concatenate(peths), pd.concat(units, ignore_index=True)
ok = units.n_peri >= MIN_PERI_SPIKES
center, flanks = np.abs(t) < CENTER, (np.abs(t) > FLANKS[0]) & (np.abs(t) < FLANKS[1])
units["modulation"] = peths[:, center].mean(axis=1) / np.where(ok, peths[:, flanks].mean(axis=1), 1)
units.loc[~ok, "modulation"] = np.nan
print(units.groupby("brain_area").modulation.describe(percentiles=[0.25, 0.5, 0.75]).round(2))
print(events.groupby("brain_area").agg(detected=("ripple", "size"), ripples=("ripple", "sum")))

# %% ripple density per recording (per min): mixed model mean and 95% C.I. per area, pairwise contrasts
n = events[events.ripple].groupby(["mouse_id", "brain_area"]).size()
n = n.reindex(pd.MultiIndex.from_frame(recordings[["mouse_id", "brain_area"]]), fill_value=0)
recordings["n_ripples"] = n.to_numpy()
recordings["density"] = recordings.n_ripples / recordings.duration * 60
fit = smf.mixedlm("density ~ 0 + C(brain_area)", recordings, groups=recordings["mouse_id"]).fit()
ci = fit.conf_int()
x = {a: recordings.loc[recordings.brain_area == a, "density"] for a in BRAIN_AREAS}
means = pd.DataFrame(
    {"n_ripples": recordings.groupby("brain_area").n_ripples.sum().to_numpy(),
     "mean": fit.params.iloc[:3].to_numpy(), "ci_low": ci.iloc[:3, 0].to_numpy(),
     "ci_high": ci.iloc[:3, 1].to_numpy(),
     "median": [x[a].median() for a in BRAIN_AREAS], "min": [x[a].min() for a in BRAIN_AREAS],
     "max": [x[a].max() for a in BRAIN_AREAS]},
    index=pd.Index(BRAIN_AREAS, name="brain_area"),
)  # fmt: skip
contrasts = {}
for i, a in enumerate(BRAIN_AREAS):
    for j, b in list(enumerate(BRAIN_AREAS))[i + 1 :]:
        r = np.zeros((1, fit.k_fe))
        r[0, [i, j]] = 1, -1
        contrasts[f"{a} - {b}"] = {
            "diff": fit.params.iloc[i] - fit.params.iloc[j], "p": fit.t_test(r).pvalue,
            "cohen_d": cohen_d(x[a], x[b]),
        }  # fmt: skip
contrasts = pd.DataFrame(contrasts).T
print(means.to_string(float_format="{:.3g}".format))
print(contrasts.to_string(float_format="{:.3g}".format))
print(recordings.pivot(index="mouse_id", columns="brain_area", values="density").round(2).to_string())
print(events[events.ripple].groupby("brain_area")[["duration", "peak_z", "n_channels"]].median().round(3))

# %% figure: event distributions (peak z, channels per event), detected events (dotted) and ripples
fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), sharey=True, layout="constrained")
features = {
    "peak_z": dict(bins=np.logspace(np.log10(HIGH), np.log10(events.peak_z.max()), 40), xscale="log",
                   xlabel="Event peak z (robust SD)"),
    "n_channels": dict(bins=np.arange(MIN_CHANNELS, events.n_channels.max() + 2) - 0.5, xscale="linear",
                       xlabel="Channels per event"),
}  # fmt: skip
for ax, (col, f) in zip(axes, features.items(), strict=True):
    for area in BRAIN_AREAS:
        ev = events[events.brain_area == area]
        ax.hist(ev[col], bins=f["bins"], histtype="step", color=AREA_COLORS[area], ls=":", lw=0.8)
        ax.hist(ev.loc[ev.ripple, col], bins=f["bins"], histtype="step", color=AREA_COLORS[area], label=area)
    ax.set(xscale=f["xscale"], yscale="log", xlabel=f["xlabel"], ylabel="Events")
axes[0].legend(title="Brain area")
save_figure(fig, "q03_event_distributions")

# %% figure: peri-event rate (mean over units with enough spikes, 95% C.I.), modulation index, ripple density
fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 60), layout="constrained")
bins = np.logspace(-1, 1.5, 50)
for area in BRAIN_AREAS:
    p = peths[(units.brain_area == area) & ok]
    mean, ci95 = p.mean(axis=0), 1.96 * p.std(axis=0) / np.sqrt(len(p))
    axes[0].plot(t * 1000, mean, color=AREA_COLORS[area], label=f"{area} ({len(p)} units)")
    axes[0].fill_between(t * 1000, mean - ci95, mean + ci95, color=AREA_COLORS[area], alpha=0.3, lw=0)
    m = units.loc[units.brain_area == area, "modulation"].dropna()
    axes[1].hist(m.clip(bins[0], bins[-1]), bins=bins, histtype="step", density=True, color=AREA_COLORS[area])
axes[0].set(xlabel="Time from event peak (ms)", ylabel="Rate / mean rate")
axes[0].legend(title="Brain area")
axes[1].axvline(1, color="0.5", lw=0.5, ls="--")
axes[1].set(
    xscale="log", xlabel=f"Modulation index (|t| < {CENTER * 1000:.0f} ms vs flanks)", ylabel="Density"
)
sns.stripplot(
    recordings, x="brain_area", y="density", hue="brain_area", palette=AREA_COLORS, legend=False, size=3,
    jitter=0.2, ax=axes[2],
)  # fmt: skip
axes[2].errorbar(
    np.arange(3), means["mean"], yerr=[means["mean"] - means.ci_low, means.ci_high - means["mean"]],
    fmt="o", color="k", ms=3, capsize=2, lw=1, zorder=5,
)  # fmt: skip
axes[2].set(xlabel="Brain area", ylabel="Ripple density (per min)")
save_figure(fig, "q03_spiking")

# %% viewer: bipolar envelope z of each area over a window, ripple starts in the header (reset pairs at 0)
first, last = int(T0 * fs), int((T0 + DURATION) * fs)
evs = {}
for mouse in DISPLAY_MICE:
    for area in BRAIN_AREAS:
        lfp = load_lfp(mouse, area, config)
        reset = np.diff(adc_cycle(channel_delays(lfp, fs))) < 0
        z = ripple_zscore(ripple_band(np.diff(lfp, axis=0), fs, BAND), fs)[:, first:last]
        z[reset] = 0
        evs[(mouse, area)] = viewephys(
            z,
            fs=fs,
            channels={"trace": np.arange(z.shape[0])},
            title=f"mouse {mouse} area {area} bipolar z",
            t0=T0,
        )
        ev = events.query("mouse_id == @mouse & brain_area == @area & ripple")
        starts = ev.start[ev.start.between(T0, T0 + DURATION)].to_numpy(dtype=float)
        if starts.size:
            evs[(mouse, area)].add_header_times(starts, "start")
