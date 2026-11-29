"""Dataset overview: units per brain area and mouse, recording lengths, LFP spectra.

Template for the per-question scripts.
"""

import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import seaborn as sns

from con2phys import load_all_trials, load_all_units, load_config, load_lfp
from con2phys.lfp import power_spectrum
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style

DATE = "2026-11-29"
config = load_config()
set_style()

units = load_all_units(config)
trials = load_all_trials(config)
print(f"{len(units)} units, {units['mouse_id'].nunique()} mice, {len(trials)} trials")
print(units.groupby("brain_area")["mouse_id"].agg(n_units="size", n_mice="nunique"))

fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 55), layout="constrained")
sns.countplot(units, x="brain_area", hue="brain_area", palette=AREA_COLORS, legend=False, ax=axes[0])
axes[0].set_title("Units per area")
sns.histplot(
    units, x="firing_rate", hue="brain_area", palette=AREA_COLORS, log_scale=True, element="step", ax=axes[1]
)
axes[1].set_title("Firing rates (Hz)")
for area, color in AREA_COLORS.items():
    freqs, psd = power_spectrum(load_lfp(1, area, config), fs=config.fs_lfp)
    axes[2].semilogy(freqs, psd, color=color, label=f"area {area}")
axes[2].set(xlabel="Frequency (Hz)", ylabel="Power", title="Mouse 1 median LFP PSD")
axes[2].legend(frameon=False)
sns.despine()
save_figure(fig, f"{DATE}_q00_dataset_summary")
