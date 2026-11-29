---
title: "con2phys analysis"
---

Analysis notes and answers to the [con2phys](https://mchini.github.io/con2phys/index.html) questionnaire.
Code is in the `con2phys` package (`src/`), and each question has a script in `scripts/` that writes its
figures to `report/figures`.

## Dataset

- 18 mice, 3 brain areas per mouse.
- Spikes: 1449 units in total (area 1: 649, area 2: 478, area 3: 322), all areas recorded in all 18 mice.
- LFP: one file per area, sampled at 500 Hz, ~56 min per recording.
- Trials: 10373 trials across mice, with variables A, B, C and event times
  (`trial_start`, `stim_start`, `outcome`, `trial_end`).

![Dataset overview: unit counts per area, firing-rate distributions across all units, and median LFP
power spectrum per area for mouse 1 (`scripts/q00_dataset_summary.py`).](figures/2026-11-29_q00_dataset_summary.png)

## General analysis

_Shared approaches, inclusion criteria and statistical conventions used across questions._

- Statistical unit: _TBD_ (mouse vs. unit, hierarchical bootstrap for 95% C.I.).
- Unit inclusion criteria: _TBD_.

## Summary of answers

| Question | Answer | Confidence |
|---|---|---|
| [Q1. Lowest firing rate](questions/q01.md) | Brain area 2 | |
| [Q2. Broadband LFP power](questions/q02.md) | | |
| [Q3. Ripple density](questions/q03.md) | | |
| [Q4. Pairwise spike interactions](questions/q04.md) | | |
| [Q5. Undirected connectivity](questions/q05.md) | | |
| [Q6. Directed connectivity](questions/q06.md) | | |
| [Q7. Fast-spiking interneurons](questions/q07.md) | | |
| [Q8. Theta phase locking](questions/q08.md) | | |
| [Q9. E/I ratio](questions/q09.md) | | |
| [Q10. Intrinsic timescale](questions/q10.md) | | |
| [Q11. Variable A information](questions/q11.md) | | |
| [Q12. Variable C decoding](questions/q12.md) | | |
| [Q13. Dimensionality](questions/q13.md) | | |
| [Q14. Modularity](questions/q14.md) | | |
| [Q15. Signal complexity](questions/q15.md) | | |
