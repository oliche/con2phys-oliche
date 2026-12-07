"""Q3 note: is the ripple band still present in the area 3 LFP?

Welch PSD per channel of the area 3 LFP (2 s segments, 30 chunks of 20 s spread over each recording), shown
relative to the median over channels at each frequency: depth-specific power vs the channel-common floor.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from con2phys import load_config
from con2phys.cache import cached
from con2phys.io import load_lfp
from con2phys.plotting import figsize_mm, save_figure, set_style

AREA = 3
N_CHUNKS, CHUNK_S = 30, 20  # chunks spread over the recording, duration (s)
BAND = (120, 220)  # Hz, Q3 ripple band
config = load_config()
fs = config.fs_lfp
freqs = np.fft.rfftfreq(2 * fs, 1 / fs)  # 2 s Welch segments
set_style()


# %% per-channel PSD (cached)
def compute_psd() -> dict[str, pd.DataFrame]:
    """Welch PSD (uV^2/Hz) of every channel of the area, averaged over chunks."""
    rows = []
    for mouse in config.mouse_ids:
        lfp = load_lfp(mouse, AREA, config)
        starts = np.linspace(0, lfp.shape[1] - CHUNK_S * fs, N_CHUNKS).astype(int)
        chunks = [np.asarray(lfp[:, s : s + CHUNK_S * fs], dtype=float) * 1e6 for s in starts]
        psd = np.mean([welch(c, fs=fs, nperseg=2 * fs)[1] for c in chunks], axis=0)
        rows += [dict(mouse_id=mouse, channel=i, psd=p) for i, p in enumerate(psd)]
    return {"channels": pd.DataFrame(rows)}


psd = cached(f"q03_ripple_band_area{AREA}", compute_psd, config)["channels"]

# %% depth spread (10-90 % across channels of the relative PSD) and frequency where it falls below 1/4
rel = {m: 10 * np.log10((p := np.stack(d.psd)) / np.median(p, axis=0)) for m, d in psd.groupby("mouse_id")}
spread = pd.DataFrame({m: np.subtract(*np.percentile(r, [90, 10], axis=0)) for m, r in rel.items()})
spread.index = freqs
ref = spread.loc[60:100].mean()
cut = pd.Series({m: spread.index[(spread.index > 100) & (spread[m] < ref[m] / 4)][0] for m in spread})
print(spread.loc[[80, 130, 150, 200]].T.round(2).describe().loc[["min", "50%", "max"]])
print(f"depth structure < 1/4 of its 60-100 Hz level above {cut.min():.0f}-{cut.max():.0f} Hz")
print(f"median {cut.median():.0f} Hz")

# %% figure: per-channel PSD relative to the channel median, one panel per mouse
fig, axes = plt.subplots(3, 6, figsize=figsize_mm(180, 110), sharex=True, layout="constrained")
for (mouse, r), ax in zip(rel.items(), axes.flat, strict=True):
    im = ax.imshow(r[:, 1:], aspect="auto", origin="lower", cmap="RdBu_r", vmin=-6, vmax=6,
                   extent=(freqs[1], freqs[-1], 0, r.shape[0]))  # fmt: skip
    for f in BAND:
        ax.axvline(f, color="k", ls="--", lw=0.5)
    ax.set_title(f"mouse {mouse}")
for ax in axes[:, 0]:
    ax.set_ylabel("Channel")
for ax in axes[-1]:
    ax.set_xlabel("Frequency (Hz)")
fig.colorbar(im, ax=axes, shrink=0.5, label="PSD re. channel median (dB)")
save_figure(fig, "q03_ripple_band")
