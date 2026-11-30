"""Q14. In which brain area is modularity the lowest (entire recording)?

Functional network per recording (mouse x area): units are nodes, edges are weighted by the Q4 pairwise
interaction at the 100 ms timescale (CCG count within ±100 ms / expected from the 500-1000 ms flanks, whole
recording). Weight = positive excess (observed / expected - 1, clipped at 0); pairs with fewer than 10
expected coincidences get a zero weight.

Modularity Q (Newman 2006) of the best partition found by Louvain (networkx, resolution 1). Q is biased upwards
in small and noisy graphs and depends on the number of nodes, so:

- every recording is subsampled to N units (20 random draws, N = 10 headline, 20 for robustness, plus the full
  graph; recordings with fewer units are skipped);
- null model: Q of strength-preserving randomisations of the graph (Rubinov & Sporns 2011, 50 surrogates),
  which keep the weight distribution and, approximately, the strength of every node (hub units) and destroy
  the community structure. A plain permutation of the weights also destroys the node strengths and gives
  random graphs more modular than the data. Reported: Q - Q_null (excess modularity).

Statistics on Q - Q_null per recording (mean over draws): linear mixed model with a random intercept per mouse,
means with 95% C.I., pairwise p values and Cohen's d.
"""

# %%
import addcopyfighandler  # noqa: F401
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from con2phys import BRAIN_AREAS, load_config
from con2phys.cache import cached
from con2phys.plotting import AREA_COLORS, figsize_mm, save_figure, set_style
from con2phys.stats import mixed_model_levels

MIN_EXPECTED = 10  # as Q4: pairs with fewer expected coincidences get a zero weight
N_UNITS, N_HEADLINE, N_DRAWS, N_NULL = (10, 20, 0), 10, 20, 50  # n_units 0: full graph, single draw
config = load_config()
set_style()


def weight_matrix(pairs: pd.DataFrame) -> np.ndarray:
    """Symmetric weight matrix (positive excess) of one recording from its Q4 pair table."""
    n = int(pairs["j"].max()) + 1
    w = np.where(pairs["expected"] >= MIN_EXPECTED, pairs["excess"].clip(lower=0), 0).astype(float)
    mat = np.zeros((n, n))
    mat[pairs["i"], pairs["j"]] = mat[pairs["j"], pairs["i"]] = w
    return mat


def strength_preserving_null(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomised weighted graph with the same weights and approximately the same node strengths.

    Rubinov & Sporns (2011), as ``null_model_und_sign`` of the Brain Connectivity Toolbox (positive weights,
    complete graph): edges are filled one at a time, picking a random rank r and assigning the r-th smallest
    remaining weight to the edge of r-th smallest expected weight ``s_i s_j``, the expected weights being
    updated from the remaining strengths after each assignment.

    Parameters
    ----------
    w : np.ndarray
        Symmetric non-negative weight matrix, shape ``(n, n)``.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    np.ndarray
        Randomised symmetric weight matrix, shape ``(n, n)``.
    """
    i, j = np.triu_indices(w.shape[0], k=1)
    wv = np.sort(w[i, j])
    s = w.sum(axis=0)
    out = np.zeros_like(w)
    while len(wv):
        o = np.argsort(s[i] * s[j])[r := rng.integers(len(wv))]
        out[i[o], j[o]] = out[j[o], i[o]] = wv[r]
        s[[i[o], j[o]]] = np.maximum(s[[i[o], j[o]]] - wv[r], 0)
        i, j, wv = np.delete(i, o), np.delete(j, o), np.delete(wv, r)
    return out


def louvain_modularity(w: np.ndarray, seed: int) -> tuple[float, int]:
    """Modularity of the Louvain partition of a weighted graph and its number of communities (0, 1 if no edge)."""
    g = nx.from_numpy_array(w)
    if g.size() == 0:
        return 0.0, 1
    comms = nx.community.louvain_communities(g, weight="weight", seed=seed)
    return nx.community.modularity(g, comms, weight="weight"), len(comms)


def _recording(key: tuple, w_all: np.ndarray, seed: int) -> list[dict]:
    """Modularity and null modularity of one recording for all unit counts and draws."""
    rng = np.random.default_rng(seed)
    n_all, rows = w_all.shape[0], []
    for n in [n for n in N_UNITS if n <= n_all]:
        for draw in range(N_DRAWS if n else 1):
            iu = rng.choice(n_all, n, replace=False) if n else np.arange(n_all)
            w = w_all[np.ix_(iu, iu)]
            q, n_comms = louvain_modularity(w, seed)
            q_null = [louvain_modularity(strength_preserving_null(w, rng), seed)[0] for _ in range(N_NULL)]
            rows.append({"mouse_id": key[0], "brain_area": key[1], "n_units": n or n_all, "full": n == 0,
                         "draw": draw, "q": q, "n_comms": n_comms, "q_null": np.mean(q_null),
                         "strength": w.sum() / len(iu)})  # fmt: skip
    return rows


def compute_modularity() -> dict[str, pd.DataFrame]:
    """Louvain modularity and permutation null per recording, unit count and draw (parallel over recordings).

    Returns
    -------
    dict[str, pd.DataFrame]
        ``"q"``: one row per recording, ``n_units`` and draw (``q``, ``n_comms``, ``q_null``, ``strength``:
        mean node strength).
    """
    pairs = pd.read_parquet(config.cache_path.joinpath("q04_pairs_100ms_pairs.parquet"))
    recs = {k: weight_matrix(p) for k, p in pairs.groupby(["mouse_id", "brain_area"])}
    res = Parallel(n_jobs=-1)(delayed(_recording)(k, w, i) for i, (k, w) in enumerate(recs.items()))
    return {"q": pd.DataFrame([r for rows in res for r in rows])}


# %% modularity per recording (cached)
qdf = cached("q14_modularity", compute_modularity, config)["q"]
qdf["q_excess"] = qdf["q"] - qdf["q_null"]
qdf["size"] = np.where(qdf["full"], "all", qdf["n_units"].astype(str))
per_rec = qdf.groupby(["mouse_id", "brain_area", "size"], as_index=False)[
    ["q", "q_null", "q_excess", "n_comms", "strength"]
].mean()
stats = {}
for (size, value), df in per_rec.melt(
    ["mouse_id", "brain_area", "size"], ["q", "q_excess"], "measure"
).groupby(["size", "measure"]):
    means, contrasts = mixed_model_levels(df, "value", "brain_area", recording=False)
    stats[size, value] = means
    print(f"\n{value}, N = {size}\n{means.to_string(float_format='{:.3g}'.format)}")
    print(contrasts.astype(float).to_string(float_format="{:.2g}".format))
print(per_rec[per_rec["size"] == str(N_HEADLINE)].groupby("brain_area")[["q_null", "n_comms", "strength"]].mean())

# %% figure: Q vs null per recording, Q - Q_null per area and unit count
SIZES = [str(n) for n in N_UNITS if n] + ["all"]
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 3, figsize=figsize_mm(180, 60), layout="constrained")
head = per_rec[per_rec["size"] == str(N_HEADLINE)]
for a in BRAIN_AREAS:
    d = head[head["brain_area"] == a]
    axes[0].plot(d["q_null"], d["q"], ".", color=AREA_COLORS[a], label=f"Area {a}")
lim = [0, head[["q", "q_null"]].max().max() * 1.05]
axes[0].plot(lim, lim, "k--", lw=0.5)
axes[0].set(xlabel="Q null (strength preserving)", ylabel="Q", title=f"N = {N_HEADLINE} units")
axes[0].legend(frameon=False, fontsize="small")
for ax, value, label in zip(axes[1:], ("q", "q_excess"), ("Q", "Q - Q null"), strict=True):
    for k, a in enumerate(BRAIN_AREAS):
        for j, size in enumerate(SIZES):
            x = j + (k - 1) * 0.22
            if size == str(N_HEADLINE):
                y = head.loc[head["brain_area"] == a, value]
                ax.plot(x + rng.uniform(-0.05, 0.05, len(y)), y, ".", ms=3, color=AREA_COLORS[a], alpha=0.5)
            m = stats[size, value].loc[a]
            yerr = [[m["mean"] - m["ci_low"]], [m["ci_high"] - m["mean"]]]
            ax.errorbar(x, m["mean"], yerr=yerr, fmt="o", ms=4, color=AREA_COLORS[a], mec="k", ecolor="k")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set(xticks=range(len(SIZES)), xticklabels=SIZES, xlabel="Units", ylabel=label)
save_figure(fig, "q14_modularity")
plt.show()
