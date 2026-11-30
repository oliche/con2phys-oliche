# con2phys submission

Content of the questionnaire form (`questionnaire.pdf`), one section per page. Full analyses in `report/`, code in `src/` and `scripts/`.

Format, per question: **Answer** (one of the listed options), the quantitative estimates table (rows as in the form), and the **Explanation** text box. Section 2 holds the ratings. Plain text only in the table cells and the explanation (PDF form fields): no markdown, no arrows or math symbols.

# Section 1: Scientific questions

## Q1

> Which brain area has the lowest firing rate over the entire recording?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 2

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 5.98 | [5.34, 6.71] | Hz (geom. mean) |
| Area 2 | 3.33 | [2.94, 3.76] | Hz (geom. mean) |
| Area 3 | 4.44 | [3.88, 5.09] | Hz (geom. mean) |

**Explanation:**

All 1449 units were included, without quality exclusion. The firing rate of each unit is its spike count divided by the recording duration; as a robustness check, we recomputed it over the 60 s bins where the unit is active, with the same result. Areas were compared with a linear mixed model on log10 firing rates (random intercept per mouse), hence geometric means, and effect sizes are computed on log rates since we work with spike counts. Area 2 is the lowest under both estimates; its difference with area 3 is significant but small (Cohen's d = 0.2).

## Q2

> Which brain area has the highest broadband LFP power (1–100 Hz) over the entire recording?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 3

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 48.9 | [46.8, 51.0] | dB re (µV/mm)² |
| Area 2 | 48.9 | [46.8, 51.0] | dB re (µV/mm)² |
| Area 3 | 57.9 | [55.8, 60.0] | dB re (µV/mm)² |

**Explanation:**

All recordings and channels were included. Power is the Welch spectrum integrated over 1–100 Hz, on 5 snippets of 100 s per recording, averaged over channels in dB, and compared with a linear mixed model (random effects for mouse and recording). We report the bipolar signal (voltage gradient between adjacent channels, after correcting a sampling delay between channels), which keeps the local signal and removes the part shared across the probe: area 3 is 9 dB above areas 1 and 2 (d = 2.1). Area 3 is also the highest on the raw (monopolar) signal (3 > 2 > 1), but the area 2 vs 1 difference vanishes in bipolar, so it comes from a shared, non-local signal.

## Q3

> Which brain area (if any) has the highest density of ripples (i.e. "hippocampal" ripples traditionally occurring during sharp wave-ripples)?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 3

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.04 | [-0.33, 0.41] | ripples / min |
| Area 2 | 0.13 | [-0.24, 0.50] | ripples / min |
| Area 3 | 1.27 | [0.90, 1.63] | ripples / min |

**Explanation:**

All recordings and channels over the whole session. A high-frequency noise component shared by all channels and areas dominates the raw LFP, so ripples were detected on the bipolar signal (difference of adjacent channels), excluding the channel pairs that straddle a digitisation-group boundary (1 in 12, noisy). Candidate events: 120–220 Hz envelope above 3 robust SD and peaking above 7 SD, 20–300 ms long, spanning at least 8 adjacent channels but not the whole probe; each was then kept only if the local multi-unit spiking bursts at its peak. Ripple density per recording was compared with a linear mixed model (random intercept per mouse). Only area 3 has ripples (16 of 18 mice, about 1 per minute, d = 1.2 to 1.3 vs areas 1 and 2); areas 1 and 2 have essentially none. The number of ripples is highly conditional on parameters.

## Q4

> In which brain area are pairwise spike train interactions strongest at the 100 ms timescale?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Not enough data / no differences

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 1.04 | [1.01, 1.07] | ratio (observed / expected coincidences) |
| Area 2 | 1.12 | [1.08, 1.15] | ratio (observed / expected coincidences) |
| Area 3 | 1.13 | [1.10, 1.17] | ratio (observed / expected coincidences) |

**Explanation:**

Cross-correlograms of all pairs of units recorded in the same area and mouse (25,000 pairs). Interaction strength of a pair = number of spike pairs within 100 ms of each other (zero lag included, so shared input counts) divided by the count expected from the correlogram flanks at 500 to 1000 ms, which controls for firing rates and for slow co-modulation such as brain state. Log ratios were compared with a linear mixed model (random intercept per mouse and per recording). Area 1 is the weakest (below area 2 in 14 of 18 mice, p = 0.001, and below area 3 in 17 of 18 mice, p = 5e-5). Areas 2 and 3 do not differ across mice (p = 0.43; area 3 above area 2 in only 11 of 18 mice, area 2 varies widely between mice), so no single area is strongest at 100 ms. Area 3 has the highest estimate and stands out clearly at a 3 ms timescale (fast synchrony, p < 1e-6), but not at 100 ms.

## Q5

> Which brain area pair has the strongest undirected functional connectivity?

Options: Brain area 1 ⇔ Brain area 2 | Brain area 1 ⇔ Brain area 3 | Brain area 2 ⇔ Brain area 3 | Not enough data / no differences

**Answer:** Not enough data / no differences

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 ⇔ 2 | 0.010 | [0.006, 0.017] | theta coherence |
| Area 1 ⇔ 3 | 0.037 | [0.023, 0.060] | theta coherence |
| Area 2 ⇔ 3 | 0.014 | [0.009, 0.023] | theta coherence |

**Explanation:**

All 18 mice, all channels and units, whole recordings (cross-area unit pairs with too few spikes excluded). Each area pair was compared with LFP coherence and lagged phase coupling (wPLI), on raw and bipolar LFP (600 epochs of 2 s), and with spike measures (cross-area spike synchrony, coupling of each unit to the other area's population), using mixed models with mouse and recording random effects. The answer depends on the signal: bipolar LFP ranks 1-3 first, mostly at theta (table), whereas spikes rank 1-2 first and show no coupling at all between areas 1 and 3. Raw LFP coherence also ranks 1-2 first, but from a zero-lag component shared across areas (reference, volume conduction) that disappears with bipolar referencing and wPLI. As no pair wins under all definitions, we report no clear difference.

## Q6

> Which brain area pair has the strongest directed functional connectivity?

Options: Brain area 1 ⇒ Brain area 2 | Brain area 3 ⇒ Brain area 2 | Brain area 3 ⇒ Brain area 1 | Not enough data / no differences

**Answer:** Not enough data / no differences

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 ⇒ 2 | 3.18 | [-0.24, 6.61] | net GC (nats Hz) |
| Area 3 ⇒ 2 | -0.79 | [-4.21, 2.64] | net GC (nats Hz) |
| Area 3 ⇒ 1 | -2.24 | [-5.66, 1.19] | net GC (nats Hz) |

**Explanation:**

All 18 mice, whole recordings: 5 evenly spaced channels per area (600 epochs of 2 s) and all cross-area unit pairs. Directed coupling was estimated with spectral Granger causality (GC) on raw and bipolar LFP, corrected by its value on time-reversed data to remove biases from power and noise differences between areas, with the phase slope index, and with spike measures (cross-correlogram and population coupling asymmetries); mixed models with mouse and recording random effects. All measures agree on the direction (area 1 leads 2, 2 leads 3, 1 leads 3), but the effect is large only on raw LFP, which carries a common signal known to bias GC and depends on the correction of sampling delays. On bipolar LFP (table) it is not significant (1 to 2: p = 0.07) and on spikes it is negligible (d = 0.1), so we cannot report a robust directed connection.

## Q7

> Which brain area has the highest density of putative fast-spiking interneurons based on spike waveform and/or spike train features?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 3

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.12 | [0.07, 0.21] | fraction of units |
| Area 2 | 0.24 | [0.19, 0.29] | fraction of units |
| Area 3 | 0.35 | [0.30, 0.41] | fraction of units |

**Explanation:**

All units were included. Spike width (trough to peak) was measured on each unit's mean waveform, and units of 0.4 ms or less were classified as putative fast-spiking: the standard threshold for mouse Neuropixels data (Siegle et al. 2021), which also matches the dip of the bimodal width distribution in area 2. The fraction of fast-spiking units per area was compared with a logistic GEE clustered by mouse. Area 3 has the highest fraction (35% vs 24% and 12%); it exceeds area 1 at all thresholds tested (0.30–0.43 ms), but area 2 only for thresholds of 0.37 ms and above, so the answer is threshold-sensitive.

## Q8

> In which brain area are spikes most strongly phase-locked to its own LFP in the 4–10 Hz range?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 3

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.0002 | [-0.007, 0.008] | PPC (pairwise phase consistency) |
| Area 2 | 0.003 | [-0.005, 0.011] | PPC (pairwise phase consistency) |
| Area 3 | 0.049 | [0.041, 0.057] | PPC (pairwise phase consistency) |

**Explanation:**

All 1449 units, whole recordings. The theta phase (4–10 Hz band-pass, Hilbert transform) was taken from the bipolar LFP of the unit's own area (difference of adjacent channels, after correcting a sampling delay between channels), so that the LFP is local, and corrected for the phase shift of the Neuropixels hardware filters and delay. Locking strength is the pairwise phase consistency between spikes from different 10 s epochs, which is not biased by spike count or bursts, taken as the median over the area's channels; areas were compared with a linear mixed model (random effects for mouse and recording). Area 3 is 15 to 200 times more strongly locked than areas 1 and 2 (d = 1.1 to 1.3); the raw LFP and the uncorrected phases give the same ranking. Shuffling spike times shows weak but real locking in areas 1 and 2. On the raw LFP, areas 1 and 2 carry as much theta as area 3, likely conducted from it, yet their spikes barely lock to it, so the difference is not due to theta amplitude.

## Q9

> Which brain area has the highest excitation-inhibition ratio (i.e., the strongest relative excitation)?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Not enough data / no differences

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.88 | [0.79, 0.93] | E share of spikes |
| Area 2 | 0.67 | [0.58, 0.74] | E share of spikes |
| Area 3 | 0.52 | [0.44, 0.60] | E share of spikes |

**Explanation:**

All units, no exclusion. We used two spike-based proxies, with cell types from spike width (Q7: narrow = putative inhibitory, broad = putative excitatory): the share of spikes emitted by excitatory units (table), and the share of excitatory among putative monosynaptic connections detected in cross-correlograms. Fractions were compared with a logistic GEE clustered by mouse. The proxies disagree (composition: 1 > 2 > 3; connectivity: 3 > 2), and area 3 violates Dale's law (45% of its excitatory connections come from narrow units), so the cell-type assumption fails there. This question allows many proxies, and we chose not to over-interpret them.

## Q10

> Which brain area has the shortest intrinsic neuronal timescale during baseline activity?

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 3

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 132 | [104, 168] | ms |
| Area 2 | 151 | [115, 198] | ms |
| Area 3 | 43 | [32, 58] | ms |

**Explanation:**

Baseline is the spontaneous activity outside the task (before the first trial and after the last, epochs of at least 10 s). For each unit with at least 500 spikes, the autocorrelogram (1 ms to 2 s, normalised to a Poisson expectation) was fitted with an exponential decay from its peak, and the timescales compared with a linear mixed model on log values (random intercept per mouse). Area 3 is the shortest (43 ms vs 130–150 ms, d = 0.65 to 0.92), with the same ranking over the full recording. Absolute values depend on many methodological choices (epochs, binning, fit model).

## Q11

> Which brain area contains most information about variable A? Exclude inter-trial intervals. The specific trial segment on which to base the analysis is not given because it cannot be determined a priori for variable A.

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 3

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.062 | [0.042, 0.082] | AUC above null |
| Area 2 | 0.070 | [0.049, 0.090] | AUC above null |
| Area 3 | 0.100 | [0.079, 0.121] | AUC above null |

**Explanation:**

Variable A is correct vs error (A = 1 when the choice C matches the stimulus side B). All units and 10361 of 10373 trials (missing events excluded), inter-trial intervals excluded. For each unit and trial segment, information is how well its firing rate separates A = 1 from A = 0 trials (|AUC - 0.5|), minus a null from imposter sessions (A sequences of other mice, keeping slow trends); areas were compared with a linear mixed model (random intercepts per mouse and recording). Information is concentrated after the outcome, where area 3 has the most (d = 0.47 vs area 1, 0.31 vs area 2). Population decoders agree when the number of units is matched (10 per recording); with all units the areas do not differ, as area 1 has more units per recording.

## Q12

> During which trial segment is variable C best decoded?

Options: Trial start ⇒ Stim start | Stim start ⇒ Outcome | Outcome ⇒ Trial end | Not enough data / no differences

**Answer:** Stim start ⇒ Outcome

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Trial start ⇒ Stim start | 0.007 | [-0.013, 0.028] | decoder AUC above null |
| Stim start ⇒ Outcome | 0.154 | [0.133, 0.175] | decoder AUC above null |
| Outcome ⇒ Trial end | 0.117 | [0.096, 0.138] | decoder AUC above null |

**Explanation:**

Variable C is the choice (left or right); the 29 no-response trials were excluded, leaving all units and 10332 trials. C was decoded on all trials, without controlling for the stimulus side B, which it matches on 80% of trials. For each recording (mouse x area) and segment, a cross-validated logistic regression decoded C from the firing rates of all units; its AUC was compared with a null from imposter sessions (C sequences of other mice, keeping slow trends), and segments with a linear mixed model (random intercept per recording). C is not decoded before the stimulus, best between stimulus and outcome, and less after the outcome (stimulus to outcome vs outcome to trial end: p = 0.002, d = 0.40). Single units and decoders on 10 matched units agree (p = 3e-4 and 0.01). Per area, the difference holds in areas 1 and 2 but not in area 3.

## Q13

> In which brain area is the dimensionality of neural activity highest? Use the segments from stimulus presentation to outcome to answer this question.

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Not enough data / no differences

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 2.41 | [2.15, 2.66] | dimensions (shared participation ratio) |
| Area 2 | 2.49 | [2.21, 2.78] | dimensions (shared participation ratio) |
| Area 3 | 2.77 | [2.49, 3.06] | dimensions (shared participation ratio) |

**Explanation:**

Spike counts in 50 ms bins from stimulus to outcome of all valid trials (capped at 1 s after the stimulus), for all units with at least 10 spikes in these bins (1434 of 1449). As dimensionality grows with the number of neurons, each recording (mouse x area) was subsampled to 10 units (repeated random draws; 6 and 16 units as checks). Plain PCA is dominated by independent spiking noise (participation ratio close to the number of units), so we measured the dimensionality of the shared activity: factor analysis with the number of factors chosen on held-out trials (table: participation ratio of the shared covariance), and a cross-validated PCA that splits units and trials so that noise cancels. Areas were compared with a linear mixed model (random intercept per mouse). The shared activity spans about 2 to 3 dimensions in all areas. Factor analysis ranks area 3 slightly higher (p = 0.04 vs area 1 only), but area 3 also has the most shared variance (27% vs 11% in area 1), which makes weak factors easier to detect, and the cross-validated PCA shows no difference (p > 0.18). Areas differ in how much activity is shared, not in its dimensionality.

## Q14

> In which brain area is modularity the lowest? Use the entirety of the recording to answer this question.

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Not enough data / no differences

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.047 | [0.035, 0.059] | modularity above null (10 units) |
| Area 2 | 0.041 | [0.029, 0.053] | modularity above null (10 units) |
| Area 3 | 0.050 | [0.038, 0.062] | modularity above null (10 units) |

**Explanation:**

One functional network per recording (mouse x area) over the whole recording: nodes are units, edges are the pairwise interactions of Q4 (coincidences within 100 ms relative to the correlogram flanks), negative values set to zero. Modularity is that of the best partition found by the Louvain algorithm. As modularity depends on network size and is positive even in random networks, each recording was subsampled to 10 units (20 draws; 20 units and full networks as checks), and we subtracted the modularity of randomised networks that keep each unit's total connection strength (Rubinov and Sporns 2011). Areas were compared with a linear mixed model (random intercept per mouse). All networks are only weakly modular (about 2 communities of 10 units, modularity 0.05 above null) and the areas do not differ (p > 0.3, d < 0.35); the lowest area changes with the measure (raw modularity: area 3, above null: area 2), and only the full networks, whose sizes differ across areas, separate area 2 from area 1 (p = 0.02).

## Q15

> In which brain area is the neural signal most complex? Use the segments from stimulus presentation to trial end to answer this question.

Options: Brain area 1 | Brain area 2 | Brain area 3 | Not enough data / no differences

**Answer:** Brain area 1

| Brain Area | Mean | 95% C.I. | Units |
|---|---|---|---|
| Area 1 | 0.63 | [0.39, 0.88] | SD units (LFP and spike complexity, centred within mouse) |
| Area 2 | 0.27 | [0.01, 0.50] | SD units (LFP and spike complexity, centred within mouse) |
| Area 3 | -0.90 | [-1.11, -0.70] | SD units (LFP and spike complexity, centred within mouse) |

**Explanation:**

The first 1.2 s after the stimulus of every valid trial was used (about 1% of trials are shorter and were excluded), so that all signals have the same length; all channels and the 1427 units with at least 50 spikes in these windows. Complexity is the Lempel-Ziv complexity (number of distinct patterns in a binarised signal, Casali et al. 2013, Schartner et al. 2015) divided by that of shuffled copies (1 for a random sequence, lower for a structured one). The LFP was binarised at the mean of its amplitude envelope, on the bipolar signal (difference of adjacent channels, after correcting a sampling delay between channels) so that it is local; spike trains were binned at 10 ms (spike or no spike) and adjusted for firing rate, which increases complexity. The two signals were combined into one value per recording (mouse x area), centred within mouse and scaled to standard deviation units (table), and tested by permuting the area labels within each mouse, jointly for both signals: p = 0.0001 (resolution limit) for any difference, p = 0.0002 for area 1 above the others. Area 1 is the most complex on the bipolar LFP in all 18 mice, and on spikes weakly (above area 3, p = 0.009, not different from area 2).

# Section 2: Meta-information on the answers you provided

Ratings from 1 (low) to 10 (high).

| Question | Confidence | Prior experience | Expected consensus |
|---|---|---|---|
| Q1 | 10 | 7 | 10 |
| Q2 | 9 | 9 | 8 |
| Q3 | 9 | 7 | 3 |
| Q4 | 4 | 5 | 3 |
| Q5 | 6 | 4 | 3 |
| Q6 | 5 | 3 | 2 |
| Q7 | 7 | 6 | 7 |
| Q8 | 8 | 6 | 8 |
| Q9 | 6 | 4 | 2 |
| Q10 | 7 | 5 | 4 |
| Q11 | 4 | 8 | 4 |
| Q12 | 7 | 7 | 7 |
| Q13 | 4 | 2 | 6 |
| Q14 | 4 | 1 | 5 |
| Q15 | 7 | 3 | 5 |
