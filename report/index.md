---
title: "con2phys analysis"
---

Analysis notes and answers to the [con2phys](https://mchini.github.io/con2phys/index.html) questionnaire. Code is in the `con2phys` package (`src/`), and each question has a script in `scripts/` that writes its figures to `report/figures`.

## Dataset

- 18 mice, one recording per mouse (55–101 min, median ~71 min, ~22 h in total), with the 3 brain areas recorded simultaneously in every mouse.
- 54 LFP datasets (18 mice × 3 areas), `n_channels × n_samples` at 500 Hz, spanning the spike recording.
- 1449 units and 44.3 M spikes; every unit has an area label and spikes.
- 10373 trials (408–994 per mouse), with variables A, B, C and event times (`trial_start`, `stim_start`, `outcome`, `trial_end`).

| Area | Units | Units/mouse (min–max) | LFP channels | LFP ch/mouse (min–max) |
|---|---|---|---|---|
| 1 | 649 | 14–69 | 453 | 10–35 |
| 2 | 478 | 5–57 | 593 | 15–50 |
| 3 | 322 | 7–49 | 816 | 37–55 |

![Dataset overview: unit counts per area, firing-rate distributions across all units, and median LFP power spectrum per area for mouse 1 (`scripts/q00_dataset_summary.py`).](figures/q00_dataset_summary.png)

## General analysis

_Shared approaches, inclusion criteria and statistical conventions used across questions._

- Statistical unit: _TBD_ (mouse vs. unit, hierarchical bootstrap for 95% C.I.).
- Unit inclusion criteria: _TBD_.

## Summary of answers

| Question | Answer | Confidence |
|---|---|---|
| [Q1. Lowest firing rate](questions/q01.md) | ✅ Brain area 2 | |
| [Q2. Broadband LFP power](questions/q02.md) | ✅ Brain area 3 | |
| [Q3. Ripple density](questions/q03.md) | ✅ Brain area 3 | |
| [Q4. Pairwise spike interactions](questions/q04.md) | ✅ Not enough data / no differences (area 1 weakest; 2 ≈ 3 at 100 ms, 3 strongest at 3 ms) | |
| [Q5. Undirected connectivity](questions/q05.md) | ✅ Not enough data / no differences (BPR LFP: 1 ⇔ 3; spikes, monopolar coherence: 1 ⇔ 2) | |
| [Q6. Directed connectivity](questions/q06.md) | ✅ Not enough data / no differences (sign consistent: 1 → 2 → 3, 1 → 3; strong only on monopolar LFP) | |
| [Q7. Fast-spiking interneurons](questions/q07.md) | ✅ Brain area 3 | |
| [Q8. Theta phase locking](questions/q08.md) | ✅ Brain area 3 | |
| [Q9. E/I ratio](questions/q09.md) | ✅ Not enough data / no differences | |
| [Q10. Intrinsic timescale](questions/q10.md) | ✅ Brain area 3 | |
| [Q11. Variable A information](questions/q11.md) | ✅ Brain area 3 | |
| [Q12. Variable C decoding](questions/q12.md) | ✅ Stim start ⇒ Outcome | |
| [Q13. Dimensionality](questions/q13.md) | ✅ No differences | |
| [Q14. Modularity](questions/q14.md) | ✅ No differences | |
| [Q15. Signal complexity](questions/q15.md) | ✅ Brain area 1 | |

## Notes on the submission

### Area 3 LFP: the ripple band is filtered out

The area 3 LFP was low-pass filtered during pre-processing (−20 dB at ~118 Hz relative to the 1/f trend, ~−34 dB/octave above). Per channel, a depth-localised band of high-frequency power (50–135 Hz, ~15 channels, consistent with the CA1 pyramidal layer) is visible in 17 of 18 mice, but above ~140 Hz (132–142 Hz across mice) all channels share the same floor and no channel-specific signal is left. Most of the mouse ripple band (150–250 Hz) is therefore lost: the Q3 events (bipolar 120–220 Hz, which cancels the common floor) come from the 120–140 Hz edge of the ripple band and are validated by population spiking bursts, so ripple densities are lower bounds. As the filter attenuates area 3 most, it biases against the Q3 answer (area 3) rather than towards it.

![Area 3 LFP, Welch PSD of every channel relative to the median over channels, one panel per mouse; dashed: Q3 ripple band, 120–220 Hz (`scripts/q03_ripple_band.py`).](figures/q03_ripple_band.png)
