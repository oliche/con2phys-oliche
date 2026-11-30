"""Single-unit information about trial variables: firing rates per trial segment, ROC AUC and null models."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from con2phys.config import Config, load_config
from con2phys.io import load_all_trials, load_spike_times, load_units

EVENTS = ["trial_start", "stim_start", "outcome", "trial_end"]
# trial segments as (start event, end event); "whole" excludes the inter-trial interval
SEGMENTS = {
    "whole": ("trial_start", "trial_end"),
    "pre_stim": ("trial_start", "stim_start"),
    "stim_outcome": ("stim_start", "outcome"),
    "post_outcome": ("outcome", "trial_end"),
}


def valid_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """Keep trials whose events are all defined and strictly increasing (non-empty segments).

    Parameters
    ----------
    trials : pd.DataFrame
        Trial table from :func:`con2phys.io.load_all_trials`.

    Returns
    -------
    pd.DataFrame
        Valid trials, index reset.
    """
    t = trials[EVENTS]
    return trials[t.notna().all(axis=1) & (t.diff(axis=1).iloc[:, 1:] > 0).all(axis=1)].reset_index(drop=True)


def compute_segment_rates(config: Config | None = None) -> dict[str, pd.DataFrame]:
    """Compute the firing rate of every unit in every segment of every valid trial.

    Rates (spike count / segment duration, Hz) rather than counts, since segment durations depend on the trial
    outcome and reaction time. Meant to be wrapped by :func:`con2phys.cache.cached`.

    Parameters
    ----------
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"trials"``: valid trials. ``"rates"``: one row per unit (``mouse_id``, ``cluster_id``,
        ``brain_area``) and one column per segment, holding the rate array over the trials of that mouse, in
        the order of ``"trials"``.
    """
    config = config or load_config()
    trials = valid_trials(load_all_trials(config))
    rates = []
    for mouse_id, tr in trials.groupby("mouse_id"):
        spikes, clusters = load_spike_times(mouse_id, config)
        for c, a in load_units(mouse_id, config)[["cluster_id", "brain_area"]].itertuples(index=False):
            st = spikes[clusters == c]
            row = {"mouse_id": mouse_id, "cluster_id": c, "brain_area": a}
            for s, (e0, e1) in SEGMENTS.items():
                t0, t1 = tr[e0].to_numpy(), tr[e1].to_numpy()
                row[s] = (np.searchsorted(st, t1) - np.searchsorted(st, t0)) / (t1 - t0)
            rates.append(row)
    return {"trials": trials, "rates": pd.DataFrame(rates)}


def auc(ranks: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """ROC AUC of each unit for each binary label vector (Mann-Whitney U / (n1 n0)).

    Probability that the rate of a random trial with label 1 exceeds that of a random trial with label 0 (ties
    count half, through average ranks).

    Parameters
    ----------
    ranks : np.ndarray
        Ranks of the rates across trials (average ranks for ties), shape ``(n_units, n_trials)``.
    labels : np.ndarray
        Binary labels, shape ``(n_labels, n_trials)``.

    Returns
    -------
    np.ndarray
        AUC, shape ``(n_units, n_labels)``.
    """
    n1 = labels.sum(axis=1)
    return (ranks @ labels.T - n1 * (n1 + 1) / 2) / (n1 * (labels.shape[1] - n1))


def null_labels(
    labels: dict[int, np.ndarray], mouse_id: int, n_null: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Surrogate label sequences for one mouse.

    - ``shuffle``: labels permuted across trials (destroys the trial order),
    - ``imposter``: contiguous segments of the same length taken at random offsets in the concatenated label
      sequences of the other mice; keeps slow structure (e.g. errors clustering late in the session), so that
      firing-rate drift alone does not make a unit informative.

    Parameters
    ----------
    labels : dict[int, np.ndarray]
        Binary label sequence of each mouse, in trial order.
    mouse_id : int
        Mouse to generate surrogates for.
    n_null : int
        Number of surrogates per null.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    dict[str, np.ndarray]
        Surrogates per null, shape ``(n_null, n_trials)``.
    """
    a = labels[mouse_id]
    pool = np.concatenate([x for m, x in labels.items() if m != mouse_id])
    starts = rng.integers(0, len(pool) - len(a) + 1, n_null)
    return {
        "shuffle": np.stack([rng.permutation(a) for _ in range(n_null)]),
        "imposter": np.stack([pool[s : s + len(a)] for s in starts]),
    }


def auc_information(
    rates: pd.DataFrame,
    trials: pd.DataFrame,
    label: str,
    n_null: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Information about a binary trial variable carried by the rate of each unit in each segment.

    Information = |AUC - 0.5| (0: none, 0.5: perfect separation, either sign). For each null of
    :func:`null_labels` (the same surrogates for all segments): ``info_<null>`` = information minus its null
    mean and ``sig_<null>`` = information above the ``1 - alpha`` null quantile.

    Parameters
    ----------
    rates, trials : pd.DataFrame
        Tables from :func:`compute_segment_rates`.
    label : str
        Column of ``trials`` with the binary variable; trials where it is NaN are excluded.
    n_null : int
        Number of surrogates per null.
    alpha : float
        Significance level of single units.
    seed : int
        Seed of the random generator.

    Returns
    -------
    pd.DataFrame
        One row per unit and segment: ``mouse_id``, ``cluster_id``, ``brain_area``, ``segment``, ``info`` and
        ``info_<null>``, ``sig_<null>`` per null.
    """
    rng = np.random.default_rng(seed)
    keep = {m: t[label].notna().to_numpy() for m, t in trials.groupby("mouse_id")}
    labels = {m: t.loc[t[label].notna(), label].to_numpy().astype(int) for m, t in trials.groupby("mouse_id")}
    segments = [s for s in SEGMENTS if s in rates.columns]
    res = []
    for m, a in labels.items():
        r = rates[rates["mouse_id"] == m]
        nulls = null_labels(labels, m, n_null, rng)
        y = np.vstack([a, *nulls.values()])
        for s in segments:
            ranks = rankdata(np.stack(r[s].to_numpy())[:, keep[m]], axis=1)
            info = np.abs(auc(ranks, y) - 0.5)
            df = r[["mouse_id", "cluster_id", "brain_area"]].assign(segment=s, info=info[:, 0])
            for k, name in enumerate(nulls):
                null = info[:, 1 + k * n_null : 1 + (k + 1) * n_null]
                df[f"info_{name}"] = info[:, 0] - null.mean(axis=1)
                df[f"sig_{name}"] = info[:, 0] > np.quantile(null, 1 - alpha, axis=1)
            res.append(df)
    return pd.concat(res, ignore_index=True)


def cv_auc(x: np.ndarray, y: np.ndarray, n_folds: int = 5, seed: int = 0) -> float:
    """Cross-validated ROC AUC of an L2 logistic regression decoder.

    Rates are z-scored over all trials (unsupervised, no label leakage). Class weights are balanced; the AUC
    of the out-of-fold decision values is insensitive to the class imbalance.

    Parameters
    ----------
    x : np.ndarray
        Firing rates, shape ``(n_trials, n_units)``.
    y : np.ndarray
        Binary labels, shape ``(n_trials,)``.
    n_folds : int
        Number of stratified folds.
    seed : int
        Seed of the fold split.

    Returns
    -------
    float
        AUC of the decoder (0.5: chance).
    """
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-12)
    decision = np.zeros(len(y))
    clf = LogisticRegression(C=1.0, class_weight="balanced")
    for train, test in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(x, y):
        decision[test] = clf.fit(x[train], y[train]).decision_function(x[test])
    return roc_auc_score(y, decision)


def _decode_recording(
    x: dict[str, np.ndarray], y: np.ndarray, imposter: np.ndarray, n_units: list[int | None], n_subsets: int,
    seed: int,
) -> list[dict]:  # fmt: skip
    """Decode one recording for each segment and unit count, with its imposter null."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, xs in x.items():
        for n in n_units:
            if n is not None and n > xs.shape[1]:
                continue
            subsets = [np.arange(xs.shape[1])] if n is None else [
                rng.choice(xs.shape[1], n, replace=False) for _ in range(n_subsets)]  # fmt: skip
            # each subset is decoded once with the true labels and with its share of the imposter labels
            auc_true = [cv_auc(xs[:, u], y, seed=seed) for u in subsets]
            auc_null = [cv_auc(xs[:, u], yn, seed=seed)
                        for k, u in enumerate(subsets) for yn in imposter[k :: len(subsets)]]  # fmt: skip
            rows.append({
                "segment": s, "units": "all" if n is None else str(n), "n_units": len(subsets[0]),
                "auc": np.mean(auc_true), "auc_null": np.mean(auc_null),
                "p": (1 + np.sum(np.array(auc_null) >= np.mean(auc_true))) / (1 + len(auc_null)),
            })  # fmt: skip
    return rows


def population_decoding(
    rates: pd.DataFrame, trials: pd.DataFrame, label: str, n_units: tuple[int | None, ...] = (None, 10),
    n_subsets: int = 20, n_null: int = 200, seed: int = 0, n_jobs: int = -1,
) -> pd.DataFrame:  # fmt: skip
    """Cross-validated decoding of a binary trial variable from the population of each recording.

    One decoder per recording (mouse x area) and segment (:func:`cv_auc`), on all units and on random subsets
    of a fixed number of units (decoding grows with the number of units, which differs between areas).
    Null: imposter sessions (:func:`null_labels`), each decoded on one unit subset. The corrected AUC is the
    AUC minus the null mean. The p value compares the subset-averaged AUC with single-subset null AUCs, which
    is conservative.

    Parameters
    ----------
    rates, trials : pd.DataFrame
        Tables from :func:`compute_segment_rates`.
    label : str
        Column of ``trials`` with the binary variable; trials where it is NaN are excluded.
    n_units : tuple[int | None, ...]
        Unit counts to decode from, None for all units. Recordings with fewer units are skipped.
    n_subsets : int
        Number of random unit subsets per fixed unit count.
    n_null : int
        Number of imposter sessions per recording, segment and unit count.
    seed : int
        Seed of the random generator.
    n_jobs : int
        Number of parallel jobs (recordings).

    Returns
    -------
    pd.DataFrame
        One row per recording, segment and unit count: ``mouse_id``, ``brain_area``, ``segment``, ``units``,
        ``n_units``, ``auc``, ``auc_null``, ``auc_corrected``, ``p``.
    """
    rng = np.random.default_rng(seed)
    keep = {m: t[label].notna().to_numpy() for m, t in trials.groupby("mouse_id")}
    labels = {m: t.loc[t[label].notna(), label].to_numpy().astype(int) for m, t in trials.groupby("mouse_id")}
    segments = [s for s in SEGMENTS if s in rates.columns]
    jobs, keys = [], []
    for m, y in labels.items():
        imposter = null_labels(labels, m, n_null, rng)["imposter"]
        for a, r in rates[rates["mouse_id"] == m].groupby("brain_area"):
            x = {s: np.stack(r[s].to_numpy()).T[keep[m]] for s in segments}
            jobs.append(delayed(_decode_recording)(x, y, imposter, list(n_units), n_subsets, seed))
            keys.append({"mouse_id": m, "brain_area": a})
    out = Parallel(n_jobs=n_jobs)(jobs)
    df = pd.DataFrame([k | row for k, rows in zip(keys, out, strict=True) for row in rows])
    return df.assign(auc_corrected=df["auc"] - df["auc_null"])
