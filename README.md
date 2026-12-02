# con2phys submission

[My Submission Report](https://oliche.github.io/con2phys-oliche/)

[Original Website](https://mchini.github.io/con2phys/index.html)


## Setup

```shell
uv sync
```

Edit `config.yaml` to point `data_path` to the dataset folder (one sub-folder per mouse, `1` to `18`). Alternatively, set the `CON2PHYS_CONFIG` environment variable to the path of another config file.

## Layout

- `src/con2phys/`: reusable package
  - `config.py`: loads `config.yaml`
  - `io.py`: loaders for units, spikes, trials and LFPs (per mouse or all mice)
  - `lfp.py`: LFP processing (power spectra)
  - `qc.py`: unit quality metrics (presence ratio)
  - `stats.py`: effect sizes (Cohen's d)
  - `plotting.py`: IBL plotting style (`ibl-style`) and figure saving (to `report/figures`)
- `report/`: Quarto website, one page per question, figures in `report/figures`
- `scripts/`: one script per question, e.g. `uv run scripts/q00_dataset_summary.py`

## Usage

```python
from con2phys import load_config, load_all_units, load_all_trials, load_spikes, load_lfp

config = load_config()
units = load_all_units(config)          # one row per unit: mouse_id, cluster_id, brain_area, firing_rate, waveform
trials = load_all_trials(config)        # one row per trial
spikes = load_spikes(1, config)         # one row per spike for mouse 1
lfp = load_lfp(1, brain_area=2, config=config)  # (n_channels, n_samples), memory-mapped
```

## Report

Scripts write their figures to `report/figures`; the Quarto pages reference them.

```shell
quarto preview report   # live preview
quarto render report    # build into report/_site
```
