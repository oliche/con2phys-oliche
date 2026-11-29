# con2phys

Answers to the con2phys questionnaire (15 questions, 3 brain areas, 18 mice). Code and report will be submitted: keep them tidy, lean and reusable.

## Layout

- `config.yaml`: `data_path` (`/Volumes/Extreme SSD/con2phys/data`, one folder per mouse 1..18), `report_path` (relative, `report`), `fs_lfp`, `presence_ratio_bin_s`. Loaded with `con2phys.load_config()`.
- `src/con2phys/`: reusable package (uv project, `uv_build`)
  - `io.py`: `load_units` (mouse_id, cluster_id, brain_area, n_spikes, firing_rate, presence_ratio, waveform), `load_spikes`, `load_spike_times`, `load_trials`, `load_lfp` (memmap), `load_all_*`
  - `qc.py` (presence ratio), `lfp.py` (Welch PSD), `stats.py` (Cohen's d)
  - `plotting.py`: `set_style()` (ibl-style `figure_style`), `figsize_mm()`, `save_figure()` (png + pdf to `report/figures`), `AREA_COLORS`
- `scripts/qNN_<topic>.py`: one script per question, `# %%` cells, imports loaders from the package, prints stats and saves figures.
- `report/`: Quarto website (plain `.md`, no code execution). `index.md` (dataset overview + summary table of answers), `questions/qNN.md` (answer, Mean/95% C.I./Units table, method, results with figures, caveats, ratings), `meta.md` (ratings). Render with `quarto render report`.
- Questionnaire: `/Volumes/Extreme SSD/con2phys/docs/questionnaire.pdf`.
- GitHub: `oliche/con2phys-oliche` (private). Commit png figures only; pdfs are gitignored.

## Conventions

- Figures: name `2026-11-29_qNN_<name>`, sized in mm (180 mm double column), saved via `save_figure`.
- Statistics: full population of units as samples (not per-mouse aggregation); linear mixed model on log10 values with random intercept per mouse; report geometric means with 95% C.I., pairwise p values and Cohen's d.
- Q1 conventions: firing rate = spike count / recording span (first to last spike of the mouse); robustness estimate over present 60 s bins (`firing_rate / presence_ratio`). No QC exclusion.

## Preferences

- Terse answers and report text; lean code, no superfluous figures or analyses; remove what is not kept.
- The user writes the analysis direction: set up data loading / scaffolding when asked, don't over-anticipate.
- Run scripts after changes and look at the figures before reporting.
- Commit/push only when asked; no co-author lines.
