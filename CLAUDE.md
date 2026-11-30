# con2phys

Answers to the con2phys questionnaire (15 questions, 3 brain areas, 18 mice). Code and report will be submitted: keep them tidy, lean and reusable.

## Layout

- `config.yaml`: `data_path` (`/Volumes/Extreme SSD/con2phys/data`, one folder per mouse 1..18), `report_path` (relative, `report`), `cache_path` (relative, `cache`, gitignored), `fs_lfp`, `presence_ratio_bin_s`. Loaded with `con2phys.load_config()`.
- `src/con2phys/`: reusable package (uv project, `uv_build`)
  - `io.py`: `load_units` (mouse_id, cluster_id, brain_area, n_spikes, firing_rate, presence_ratio, waveform), `load_spikes`, `load_spike_times`, `load_trials`, `load_lfp` (memmap), `load_all_*`
  - `qc.py` (presence ratio), `stats.py` (Cohen's d, `mixed_model_levels`), `cache.py` (`cached`: parquet tables)
  - `lfp.py`: Welch PSD; ADC shift correction `channel_delays` (adjacent-channel phase regression, 10-80 Hz) -> `adc_cycle` -> `adc_step` (fitted step) -> `adc_correct` (`ibldsp.fourier.fshift`)
  - `plotting.py`: `set_style()` (ibl-style `figure_style`), `figsize_mm()`, `save_figure()` (png + pdf to `report/figures`), `AREA_COLORS`
- `scripts/qNN_<topic>.py`: one script per question, `# %%` cells, imports loaders from the package, prints stats and saves figures.
- `scripts/fill_questionnaire.py`: fills the questionnaire PDF form from the `qNN.md` pages (answer, table, summary, ratings) -> `report/questionnaire_completed.pdf`.
- `report/`: Quarto website (plain `.md`, no code execution). `index.md` (dataset overview + summary table of answers), `questions/qNN.md` (answer, Mean/95% C.I./Units table, summary (free-text answer of the form), method, results with figures, caveats, ratings), `meta.md` (ratings). Render with `quarto render report`.
- Questionnaire: `/Volumes/Extreme SSD/con2phys/docs/questionnaire.pdf`.
- GitHub: `oliche/con2phys-oliche` (private). Commit png figures only; pdfs are gitignored.

## Conventions

- Markdown files: one line per paragraph, list item or blockquote; no hard line breaks inside a paragraph.
- Figures: name `qNN_<name>` (no date), sized in mm (180 mm double column), saved via `save_figure`.
- Caching: every script computes its per-sample tables (from LFP, spikes, CCGs...) inside a `compute_*()` function wrapped by `con2phys.cache.cached("qNN_<name>", compute_fn, config)`, which writes `cache/qNN_<name>_<key>.parquet` and reloads it on the next run. Statistics and figure cells only work from these tables, so figure iterations take seconds. No invalidation: delete the parquet files (or pass `refresh=True`) after changing the computation or its parameters. Iterate on figures by re-running the cached script, never by recomputing from raw data.
- Statistics: full population of units as samples (not per-mouse aggregation); linear mixed model on log10 values with random intercept per mouse and a variance component per mouse x area (`stats.mixed_model_levels`), so area differences are tested against their variability across mice, not across units/pairs (a random intercept alone gives p values ~1e-50 to 1e-270 on thousands of units); report geometric means with 95% C.I., pairwise p values and Cohen's d.
- LFP (Q2+): 500 Hz, every other Neuropixels channel (20 um spacing), channel index order within each area. Dependencies: viewephys (raw data viewing, PyQt5 via qtpy), ibl-neuropixel (`ibldsp`, `neuropixel`), spikeinterface, pynapple.
- LFP ADC shift: adjacent-channel delays follow a sawtooth of period 12 kept channels (one ADC cycle). Correction = step fitted per dataset (mouse x area), realign by step x cycle position. Fitted steps cluster per area (~0.100 / 0.033 / 0.067 samples for areas 1 / 2 / 3, vs 1/60 for the uncorrected hardware shift): pre-processing likely mis-applied the 1/12 shift; the user is asking colleagues. Mouse 2 is an outlier. Above ~120 Hz all channels share a zero-lag floor (exclude from delay estimates). Remaining excess at ADC-group boundaries is an additive group-specific component (incoherence across groups, not gain or gap); matters for bipolar/CSD/cross-channel analyses, not per-channel PSD.
- Q1 conventions: firing rate = spike count / recording span (first to last spike of the mouse); robustness estimate over present 60 s bins (`firing_rate / presence_ratio`). No QC exclusion.

## Preferences

- Terse answers and report text; lean code, no superfluous figures or analyses; remove what is not kept.
- The user writes the analysis direction: set up data loading / scaffolding when asked, don't over-anticipate.
- Run scripts after changes and look at the figures before reporting.
- Viewing data: launch viewephys in a background process (`QApplication.exec()`) so windows appear on the user's screen.
- Commit/push only when asked; no co-author lines.
