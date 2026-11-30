"""Q6. Which brain area pair has the strongest directed functional connectivity?

Directed pairs A ⇒ B: 1 ⇒ 2, 3 ⇒ 2, 3 ⇒ 1. Every measure is a net value (A → B minus B → A), positive when A
leads B.

- LFP, two references, both after correction of the ADC sampling shift (see Q2): monopolar and bipolar (BPR).
  5 channels evenly spaced per area, 600 epochs of 2 s evenly spread over the recording as trials, multitaper
  (2 Hz half-bandwidth):
  - non-parametric spectral Granger causality (GC, Wilson factorisation, Dhamala et al. 2008) of every
    cross-area channel pair, integrated over 1-100 Hz;
  - time-reversed GC control (Haufe et al. 2013): GC of the time-reversed epochs. A genuine direction flips
    with time reversal, power / noise asymmetries do not: main measure = net GC - net GC (reversed);
  - phase slope index (PSI, Nolte et al. 2008) over 1-100 Hz, model-free.
- Spikes:
  - CCG asymmetry of every cross-area unit pair: log10(counts at A-then-B lags 2-15 ms / counts at B-then-A
    lags 2-15 ms);
  - population coupling asymmetry: spike-triggered population rate of the other area (Q5), asymmetry index
    (after - before) / (|after| + |before|) over ±80 ms. Units of A to population B count as is, units of B
    to population A with the sign flipped.

Statistics: linear mixed model per measure (raw signed values), random intercept per mouse and variance
component per recording (mouse x area pair).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from spectral_connectivity import Multitaper
from spectral_connectivity.connectivity import _estimate_spectral_granger_prediction

from con2phys import BRAIN_AREAS, load_all_units, load_config, load_lfp, load_spike_times
from con2phys.cache import cached
from con2phys.ccg import correlograms
from con2phys.coupling import population_coupling
from con2phys.lfp import adc_correct, adc_cycle, adc_step, bipolar, channel_delays
from con2phys.plotting import figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels

DIRECTED = ((1, 2), (3, 2), (3, 1))  # A ⇒ B, answer options
PAIR_COLORS = {"1⇒2": "#CC79A7", "3⇒2": "#D55E00", "3⇒1": "#56B4E9"}
BAND, EPOCH_S, N_EPOCHS, N_CHANNELS, TW = (1, 100), 2, 600, 5, 4  # LFP, TW = 2 s x 2 Hz half-bandwidth
CCG_MS, MIN_COUNT = (2, 15), 20  # CCG asymmetry window (ms), minimum count over both sides
LAGS_S = 0.08  # population coupling
config = load_config()
set_style()


def label(a: int, b: int) -> str:
    """Directed pair label."""
    return f"{a}⇒{b}"


FREQS = np.fft.rfftfreq(int(EPOCH_S * config.fs_lfp), 1 / config.fs_lfp)


# %% LFP: spectral Granger causality, time-reversed GC and PSI between cross-area channels (cached)
def granger(ts: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-parametric spectral GC in both directions and PSI of channel pairs.

    Parameters
    ----------
    ts : np.ndarray
        Epochs, shape ``(n_samples, n_epochs, n_channels)``.
    pairs : np.ndarray
        Channel index pairs ``(a, b)``, shape ``(n_pairs, 2)``.

    Returns
    -------
    gc : np.ndarray
        GC a → b and b → a at ``FREQS``, shape ``(n_pairs, 2, n_freqs)``.
    psi : np.ndarray
        Phase slope index over ``BAND``, positive when a leads b, shape ``(n_pairs,)``.
    """
    # trial- and taper-averaged cross-spectral matrix: the library builds it per trial (~15 GB here)
    x = Multitaper(ts, config.fs_lfp, time_halfbandwidth_product=TW).fft()  # (1, epochs, tapers, freqs, chan)
    csm = np.einsum("wktfi,wktfj->wfij", x, x.conj()) / (x.shape[1] * x.shape[2])
    gc = _estimate_spectral_granger_prediction(np.real(np.einsum("wfii->wfi", csm)), csm, pairs)[0]
    a, b = pairs.T
    gc = np.stack([gc[:, b, a], gc[:, a, b]]).transpose(2, 0, 1)  # gc[f, i, j] is j -> i
    # PSI from the coherency slope between adjacent frequencies, positive when a leads b
    ib = (FREQS >= BAND[0]) & (FREQS <= BAND[1])
    s = csm[0, : FREQS.size][ib][:, a, b]
    c = s / np.sqrt(np.real(csm[0, : FREQS.size][ib][:, a, a] * csm[0, : FREQS.size][ib][:, b, b]))
    return gc, np.imag(np.sum(np.conj(c[:-1]) * c[1:], axis=0))


def adc_corrected(lfp: np.ndarray) -> np.ndarray:
    """Monopolar LFP realigned for the ADC sampling shift fitted on the dataset, see :func:`bipolar`."""
    delays = channel_delays(lfp, config.fs_lfp)
    cycle = adc_cycle(delays)
    return adc_correct(lfp, cycle, adc_step(delays, cycle))


def compute_lfp(reference: str) -> dict[str, pd.DataFrame]:
    """Integrated GC and PSI per channel pair, mean GC spectra per mouse and directed pair.

    Parameters
    ----------
    reference : str
        ``"BPR"`` (bipolar) or ``"monopolar"``, both corrected for the ADC sampling shift.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``pairs``: one row per cross-area channel pair, ``spectra``: one row per mouse and directed pair.
    """
    derive = {"BPR": lambda x: bipolar(x, config.fs_lfp), "monopolar": adc_corrected}[reference]
    ns = int(EPOCH_S * config.fs_lfp)
    rows, spectra = [], []
    for mouse in config.mouse_ids:
        sig, area = [], []
        for ar in BRAIN_AREAS:
            x = derive(load_lfp(mouse, ar, config, mmap=False) * 1e6)
            sig.append(x[np.linspace(0, x.shape[0] - 1, N_CHANNELS).round().astype(int)])
            area += [ar] * N_CHANNELS
        sig, area = np.concatenate(sig), np.array(area)
        starts = np.linspace(0, sig.shape[1] - ns, N_EPOCHS).astype(int)
        ts = np.stack([sig[:, s : s + ns] for s in starts]).transpose(2, 0, 1)  # (samples, epochs, channels)
        ts = ts - ts.mean(axis=0)
        idx = {ar: np.where(area == ar)[0] for ar in BRAIN_AREAS}
        pairs = np.array([(i, j) for a, b in DIRECTED for i in idx[a] for j in idx[b]])
        gc, psi = granger(ts, pairs)
        gc_rev, _ = granger(ts[::-1].copy(), pairs)
        ib, df = (FREQS >= BAND[0]) & (FREQS <= BAND[1]), FREQS[1]
        pair = [label(a, b) for a, b in area[pairs]]
        rows.append(pd.DataFrame(dict(
            mouse_id=mouse, reference=reference, pair=pair, ch_a=pairs[:, 0], ch_b=pairs[:, 1],
            gc_ab=gc[:, 0, ib].sum(1) * df, gc_ba=gc[:, 1, ib].sum(1) * df,
            gc_ab_rev=gc_rev[:, 0, ib].sum(1) * df, gc_ba_rev=gc_rev[:, 1, ib].sum(1) * df, psi=psi,
        )))  # fmt: skip
        for p in PAIR_COLORS:
            sel = np.array(pair) == p
            m, m_rev = gc[sel].mean(0), gc_rev[sel].mean(0)
            spectra.append(
                dict(mouse_id=mouse, pair=p, gc=m[0], gc_back=m[1], gc_rev=m_rev[0], gc_back_rev=m_rev[1])
            )
        print(f"mouse {mouse} {reference}: done")
    return {"pairs": pd.concat(rows, ignore_index=True), "spectra": pd.DataFrame(spectra)}


lfp = {
    ref: cached(f"q06_lfp_{ref.lower()}", lambda r=ref: compute_lfp(r), config)
    for ref in ("BPR", "monopolar")
}
lfp_pairs = pd.concat([t["pairs"] for t in lfp.values()], ignore_index=True)
spectra = lfp["BPR"]["spectra"]


# %% spikes: CCG asymmetry of cross-area unit pairs and population coupling asymmetry (cached)
def compute_spikes() -> dict[str, pd.DataFrame]:
    """Lead / lag CCG counts of every cross-area unit pair, population coupling asymmetry of every unit."""
    units = load_all_units(config)
    unit_pairs, stpc = [], []
    for mouse, u in units.groupby("mouse_id"):
        spikes, clusters = load_spike_times(mouse, config)
        cids, areas = u["cluster_id"].to_numpy(), u["brain_area"].to_numpy()
        ccg, lags = correlograms(spikes, clusters, cids, 2 * CCG_MS[1] + 2, 1)
        side = (np.abs(lags) >= CCG_MS[0]) & (np.abs(lags) <= CCG_MS[1])
        for a, b in DIRECTED:
            # ccg[i, j] at lag t_i - t_j: A leads B at negative lags
            x = ccg[np.ix_(areas == a, areas == b)]
            unit_pairs.append(pd.DataFrame(dict(
                mouse_id=mouse, pair=label(a, b), lead=x[..., side & (lags < 0)].sum(-1).ravel(),
                lag=x[..., side & (lags > 0)].sum(-1).ravel(),
            )))  # fmt: skip
            for src, pop, sign in ((a, b, 1), (b, a, -1)):
                curves, tscale = population_coupling(
                    spikes, clusters, cids[areas == src], cids[areas == pop], LAGS_S
                )
                after, before = curves[:, tscale > 0].sum(1), curves[:, tscale < 0].sum(1)
                stpc.append(pd.DataFrame(dict(
                    mouse_id=mouse, pair=label(a, b), cluster_id=cids[areas == src], area=src,
                    asym=sign * (after - before) / (np.abs(after) + np.abs(before)),
                )))  # fmt: skip
        print(f"mouse {mouse}: {len(u)} units")
    stpc = pd.concat(stpc, ignore_index=True).dropna(subset="asym")
    return {"unit_pairs": pd.concat(unit_pairs, ignore_index=True), "stpc": stpc}


tables = cached("q06_spikes", compute_spikes, config)
unit_pairs, stpc = tables["unit_pairs"], tables["stpc"]
n_total = unit_pairs.groupby("pair").size()
unit_pairs = unit_pairs[(unit_pairs["lead"] + unit_pairs["lag"] >= MIN_COUNT)].copy()
print(f"CCG pairs kept (count >= {MIN_COUNT}):\n{unit_pairs.groupby('pair').size() / n_total}")

# %% statistics per measure: mean per directed pair with 95% C.I., contrasts
lfp_pairs["gc_net"] = lfp_pairs["gc_ab"] - lfp_pairs["gc_ba"]
lfp_pairs["gc_net_rev"] = lfp_pairs["gc_ab_rev"] - lfp_pairs["gc_ba_rev"]
lfp_pairs["trgc"] = lfp_pairs["gc_net"] - lfp_pairs["gc_net_rev"]
print(f"channel pairs without GC (factorisation failed): {lfp_pairs['trgc'].isna().sum()}")
lfp_pairs = lfp_pairs.dropna(subset="trgc")
unit_pairs["ccg_asym"] = np.log10((unit_pairs["lead"] + 0.5) / (unit_pairs["lag"] + 0.5))
LFP_MEASURES = {
    "GC net − reversed": "trgc",
    "GC net": "gc_net",
    "GC net, reversed": "gc_net_rev",
    "PSI": "psi",
}
MEASURES = {
    (name, ref): (lfp_pairs[lfp_pairs["reference"] == ref], col)
    for name, col in LFP_MEASURES.items() for ref in ("BPR", "monopolar")
} | {
    ("CCG asymmetry (log10)", "spikes"): (unit_pairs, "ccg_asym"),
    ("pop. coupling asymmetry", "spikes"): (stpc, "asym"),
}  # fmt: skip


def fit(df: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
    """Mixed-model means per directed pair, printing means and contrasts.

    Adds ``d``, the one-sample Cohen's d (mean / standard deviation over samples); ``p`` tests the
    mixed-model mean against 0.
    """
    means, contrasts = mixed_model_levels(df, col, "pair")
    means = means.reindex(PAIR_COLORS)
    g = df.groupby("pair")[col]
    means["d"] = g.mean() / g.std()
    print(f"\n{name}\n{means.to_string(float_format='{:.4g}'.format)}")
    print(contrasts.to_string(float_format="{:.3g}".format))
    return means


results = {key: fit(df, col, " ".join(key)) for key, (df, col) in MEASURES.items()}
summary = pd.concat({" ".join(k): m[["mean", "p", "d"]] for k, m in results.items()}).unstack("pair")
print(summary.swaplevel(axis=1)[list(PAIR_COLORS)].to_string(float_format="{:.3g}".format))
# robustness: main measure without mouse 2 (outlier ADC step), sign consistency over mice
for ref in ("BPR", "monopolar"):
    df = lfp_pairs[lfp_pairs["reference"] == ref]
    fit(df[df["mouse_id"] != 2], "trgc", f"GC net − reversed {ref}, without mouse 2")
    per_mouse = df.pivot_table(index="mouse_id", columns="pair", values="trgc")
    print(f"mice with positive net GC − reversed, {ref}:\n{(per_mouse > 0).sum().to_string()}")

# %% figure: GC spectra per directed pair, original and time-reversed
fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 55), layout="constrained", sharey=True)
shown = (FREQS >= 1) & (FREQS <= 100)
for ax, (pair, d) in zip(axes, spectra.groupby("pair", sort=False), strict=True):
    a, b = pair.split("⇒")
    curves = (("gc", "-", f"{a}→{b}"), ("gc_back", "--", f"{b}→{a}"),
              ("gc_rev", "-", f"{a}→{b} reversed"), ("gc_back_rev", "--", f"{b}→{a} reversed"))  # fmt: skip
    for col, ls, lab in curves:
        color = PAIR_COLORS[pair] if "rev" not in col else "0.6"
        ax.plot(FREQS[shown], np.nanmedian(np.stack(d[col]), axis=0)[shown], color=color, ls=ls, label=lab)
    ax.set(xscale="log", xlim=(1, 100), title=f"Areas {a} → {b}", xlabel="Frequency (Hz)")
    ax.legend(frameon=False, fontsize="x-small")
axes[0].set(ylabel="Spectral GC (median over mice)")
save_figure(fig, "q06_gc_spectra")

# %% figure: mixed-model means and 95% C.I. per measure and directed pair
names = [n for n in dict.fromkeys(n for n, _ in MEASURES) if n != "GC net, reversed"]
fig, axes = plt.subplots(1, len(names), figsize=figsize_mm(180, 55), layout="constrained")
for ax, name in zip(axes, names, strict=True):
    for ref, mfc, dx in (("BPR", None, -0.12), ("monopolar", "w", 0.12), ("spikes", None, 0)):
        if (name, ref) not in results:
            continue
        m = results[(name, ref)]
        for k, pair in enumerate(m.index):
            r = m.loc[pair]
            ax.errorbar(k + dx, r["mean"], yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
                        fmt="o", ms=3.5, capsize=1.5, lw=0.8, color=PAIR_COLORS[pair], mfc=mfc)  # fmt: skip
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xticks=range(3), xticklabels=[p.replace("⇒", "→") for p in PAIR_COLORS], title=name)
    ax.title.set_fontsize("small")
axes[0].set(ylabel="Net A → B (mean, 95% C.I.)")
markers = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color="0.3", mfc=mfc) for mfc in (None, "w")]
fig.legend(
    markers,
    ["LFP BPR, spikes", "LFP monopolar"],
    loc="outside lower center",
    ncols=2,
    frameon=False,
    fontsize="small",
)
save_figure(fig, "q06_measures")
