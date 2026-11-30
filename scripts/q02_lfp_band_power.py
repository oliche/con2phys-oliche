"""Q2. Which brain area has the highest broadband LFP power (1-100 Hz) over the entire recording?

Broadband power of a channel = integral of its Welch PSD (2 s segments) over 1-100 Hz, i.e. the LFP variance
in this band, in dB. Two references:
- bipolar (headline): voltage gradient between adjacent kept channels, i.e. their difference divided by the
  40 um spacing (uV/mm, power in dB re 1 (uV/mm)^2), after correction of the ADC sampling shift
  (step fitted per dataset, see q02_lfp_power.py). Removes the signal common to neighbouring channels (volume
  conducted / reference), keeps the local component.
- monopolar: channels as recorded (dB re 1 uV^2)

Three choices of samples:
- channels: one value per channel over the whole recording (for comparison only, channels of a recording are
  not independent)
- snippets: 5 snippets of 100 s evenly spread over each recording, the channels of a snippet are collapsed
  either by geometric mean (mean in dB) or arithmetic mean (mean in power units, then dB)

Statistics on dB values, linear mixed model with a random intercept per mouse and a variance component per
recording (mouse x area). Pairwise contrasts as dB differences, p values from the mixed model, Cohen's d.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

from con2phys import load_config
from con2phys.io import BRAIN_AREAS, load_lfp
from con2phys.lfp import adc_correct, adc_cycle, adc_step, channel_delays, power_spectrum
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import cohen_d

BAND = (1, 100)  # Hz
N_SNIPPETS, SNIPPET_S = 5, 100
REFERENCES = ("bipolar", "monopolar")
PITCH_MM = 0.04  # spacing of adjacent kept channels
UNITS = {"bipolar": "(uV/mm)$^2$", "monopolar": "uV$^2$"}
SAMPLES = ("channels", "snippets geometric", "snippets arithmetic")
config = load_config()
set_style()


def band_power(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per channel Welch PSD and power over ``BAND`` (input unit^2) of an ``(n_channels, n_samples)`` LFP."""
    freqs, psd = power_spectrum(x, config.fs_lfp, reduce=None)
    ib = (freqs >= BAND[0]) & (freqs <= BAND[1])
    return freqs, psd, np.trapezoid(psd[:, ib], freqs[ib], axis=1)


# %% per channel band power of each recording (mouse x area): whole recording and snippets
samples, spectra = [], []
for mouse in config.mouse_ids:
    for area in BRAIN_AREAS:
        lfp = load_lfp(mouse, area, config, mmap=False) * 1e6  # V -> uV
        delays = channel_delays(lfp, config.fs_lfp)
        cycle = adc_cycle(delays)
        data = {
            "bipolar": np.diff(adc_correct(lfp, cycle, adc_step(delays, cycle)), axis=0) / PITCH_MM,  # uV/mm
            "monopolar": lfp,
        }
        ns = int(SNIPPET_S * config.fs_lfp)
        starts = np.linspace(0, lfp.shape[1] - ns, N_SNIPPETS).astype(int)
        for ref, x in data.items():
            freqs, psd, power = band_power(x)
            spectra.append(dict(mouse_id=mouse, brain_area=area, reference=ref, psd=np.median(psd, axis=0)))
            rows = {"channels": 10 * np.log10(power)}
            snips = np.stack([band_power(x[:, s : s + ns])[2] for s in starts])  # (n_snippets, n_channels)
            rows["snippets geometric"] = np.mean(10 * np.log10(snips), axis=1)
            rows["snippets arithmetic"] = 10 * np.log10(np.mean(snips, axis=1))
            for kind, db in rows.items():
                samples.append(
                    pd.DataFrame(dict(mouse_id=mouse, brain_area=area, reference=ref, samples=kind, db=db))
                )
        print(f"mouse {mouse} area {area}: {lfp.shape[0]} channels")
samples = pd.concat(samples, ignore_index=True)
spectra = pd.DataFrame(spectra)

# %% per area mean (dB) with 95% C.I., pairwise contrasts (p from the mixed model, Cohen's d)
means, contrasts = [], []
for (ref, kind), d in samples.groupby(["reference", "samples"], sort=False):
    fit = smf.mixedlm(
        "db ~ 0 + C(brain_area)",
        d,
        groups=d["mouse_id"],
        re_formula="1",
        vc_formula={"recording": "0 + C(brain_area)"},
    ).fit()
    ci = fit.conf_int()
    x = {a: d.loc[d["brain_area"] == a, "db"] for a in BRAIN_AREAS}
    for i, a in enumerate(BRAIN_AREAS):
        name = f"C(brain_area)[{a}]"
        means.append({
            "reference": ref, "samples": kind, "brain_area": a, "n": len(x[a]), "mean_db": fit.params[name],
            "ci_low_db": ci.loc[name, 0], "ci_high_db": ci.loc[name, 1],
        })  # fmt: skip
        for j, b in list(enumerate(BRAIN_AREAS))[i + 1 :]:
            r = np.zeros((1, fit.k_fe))  # contrast area a - area b
            r[0, [i, j]] = 1, -1
            contrasts.append({
                "reference": ref, "samples": kind, "contrast": f"{a} - {b}",
                "diff_db": fit.params.iloc[i] - fit.params.iloc[j], "p": fit.t_test(r).pvalue,
                "cohen_d": cohen_d(x[a], x[b]),
            })  # fmt: skip
means = pd.DataFrame(means).set_index(["reference", "samples", "brain_area"]).sort_index()
contrasts = pd.DataFrame(contrasts).set_index(["reference", "samples", "contrast"])
print(means.to_string(float_format="{:.3g}".format))
print(contrasts.to_string(float_format="{:.3g}".format))

# %% figure: median PSD per area (thin: recordings, thick: median over mice)
fig, axes = plt.subplots(1, 2, figsize=figsize_mm(180, 60), layout="constrained")
for ax, ref in zip(axes, REFERENCES, strict=True):
    for area in BRAIN_AREAS:
        psd = np.stack(spectra.loc[(spectra.reference == ref) & (spectra.brain_area == area), "psd"])
        ax.loglog(freqs[1:], psd[:, 1:].T, color=AREA_COLORS[area], lw=0.3, alpha=0.4)
        ax.loglog(freqs[1:], np.median(psd[:, 1:], axis=0), color=AREA_COLORS[area], lw=1.5, label=area)
    ax.axvspan(*BAND, color="0.9", zorder=-1)
    ax.set(ylim=(1e-4, None), title=ref, xlabel="Frequency (Hz)", ylabel=f"PSD ({UNITS[ref]}/Hz)")
axes[0].legend(title="Brain area")
save_figure(fig, "q02_psd")

# %% figure: band power samples per area, with the mixed model mean and 95% C.I.
fig, axes = plt.subplots(2, 3, figsize=figsize_mm(180, 110), sharey="row", layout="constrained")
for row, ref in zip(axes, REFERENCES, strict=True):
    for ax, kind in zip(row, SAMPLES, strict=True):
        d = samples[(samples.reference == ref) & (samples.samples == kind)]
        kw = dict(x="brain_area", y="db", hue="brain_area", palette=AREA_COLORS, legend=False, ax=ax)
        if kind == "channels":
            sns.violinplot(d, cut=0, inner=None, linewidth=0.5, **kw)
        else:
            sns.stripplot(d, size=2.5, jitter=0.25, alpha=0.7, **kw)
        m = means.loc[(ref, kind)]
        ax.errorbar(
            np.arange(len(BRAIN_AREAS)), m.mean_db, yerr=[m.mean_db - m.ci_low_db, m.ci_high_db - m.mean_db],
            fmt="o", color="k", ms=3, capsize=2, lw=1, zorder=5,
        )  # fmt: skip
        ax.set(
            title=f"{ref}, {kind}",
            xlabel="Brain area",
            ylabel=f"{BAND[0]}-{BAND[1]} Hz power (dB re 1 {UNITS[ref]})",
        )
save_figure(fig, "q02_band_power")
