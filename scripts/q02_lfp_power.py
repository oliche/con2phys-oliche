"""Q2. Which brain area has the highest broadband LFP power (1-100 Hz) over the entire recording?

ADC sampling shift: the adjacent-channel delays follow a sawtooth of period 12 channels (one ADC cycle,
every other probe channel is kept). The step is fitted per dataset (mouse x area) and the channels realigned
by step x position in the ADC cycle. Viewer cells run interactively (%gui qt).
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from viewephys.gui import viewephys

from con2phys import load_config
from con2phys.io import BRAIN_AREAS, load_lfp
from con2phys.lfp import ADC_PERIOD, adc_correct, adc_cycle, adc_step, channel_delays
from con2phys.plotting import figsize_mm, save_figure, set_style

DATE = "2026-11-29"
config = load_config()
set_style()
MOUSE_ID = 1  # displayed recording
T0, DURATION = 600, 120  # displayed window (s)

# %% bipolar re-reference (difference of adjacent channels), original and corrected with the fitted step
first, last = int(T0 * config.fs_lfp), int((T0 + DURATION) * config.fs_lfp)
evs = {}
for area in BRAIN_AREAS:
    lfp = load_lfp(MOUSE_ID, area, config)
    delays = channel_delays(lfp, config.fs_lfp)
    cycle = adc_cycle(delays)
    step = adc_step(delays, cycle)
    window = np.asarray(lfp[:, first:last])
    print(f"area {area}, fitted step {step:.4f} samples")
    for name, data in {"original": window, "corrected": adc_correct(window, cycle, step=step)}.items():
        bipolar = np.diff(data, axis=0)
        evs[(area, name)] = viewephys(
            bipolar,
            fs=config.fs_lfp,
            channels={"trace": np.arange(bipolar.shape[0])},
            title=f"mouse {MOUSE_ID} area {area} bipolar {name}",
            t0=T0,
        )

# %% adjacent-channel delays of all datasets (18 mice x 3 areas), pooled per recording (mouse)
pairs = []
for mouse in config.mouse_ids:
    for area in BRAIN_AREAS:
        delays = channel_delays(load_lfp(mouse, area, config), config.fs_lfp)
        cycle_step = np.diff(adc_cycle(delays))  # +1 within an ADC cycle, -11 at cycle resets
        pairs.append(pd.DataFrame(dict(mouse_id=mouse, brain_area=area, delay=delays, cycle_step=cycle_step)))
pairs = pd.concat(pairs, ignore_index=True)
pairs["reset"] = pairs["cycle_step"] < 0
# per recording least-squares step, with a constant spatial delay
recordings = (
    pairs.groupby("mouse_id")
    .apply(lambda df: np.linalg.lstsq(np.c_[np.ones(len(df)), df.cycle_step], df.delay, rcond=None)[0][1])
    .rename("step")
)
print(recordings.describe().round(4))

# %% figure: distribution of the adjacent-channel delays, over the whole dataset and per recording
# expected: a main peak at +step (within an ADC cycle) and a secondary peak at -11 x step (cycle resets)
step_all = np.linalg.lstsq(np.c_[np.ones(len(pairs)), pairs.cycle_step], pairs.delay, rcond=None)[0][1]
bins = np.arange(-1.5, 0.5, 0.025)  # a few outliers out of range (mouse 2)
fig = plt.figure(figsize=figsize_mm(180, 150), layout="constrained")
gs = fig.add_gridspec(2, 1, height_ratios=[1, 2])
axes = [fig.add_subplot(gs[0])] + list(gs[1].subgridspec(3, 6).subplots(sharex=True).flat)
groups = [("All recordings", pairs, step_all)] + [
    (f"mouse {m}", df, recordings[m]) for m, df in pairs.groupby("mouse_id")
]
for i, (ax, (title, df, step)) in enumerate(zip(axes, groups, strict=True)):
    b = bins if i == 0 else bins[::2]
    ax.hist(df.delay.clip(b[0], b[-1]), bins=b, color="0.5", rwidth=1)
    ax.axvline(step, color="C0", lw=1, ls="--", zorder=3)
    ax.axvline(-(ADC_PERIOD - 1) * step, color="C3", lw=1, ls="--", zorder=3)
    ax.set_title(f"{title}: step {step:.3f}", fontsize=7)
    ax.set_yscale("log")
axes[0].set(xlabel="Adjacent-channel delay (samples)", ylabel="Channel pairs")
save_figure(fig, f"{DATE}_q02_adc_step")
