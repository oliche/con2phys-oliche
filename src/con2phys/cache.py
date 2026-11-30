"""Cache of intermediate tables as parquet files."""

from collections.abc import Callable

import pandas as pd

from con2phys.config import Config, load_config


def cached(
    name: str,
    compute: Callable[[], dict[str, pd.DataFrame]],
    config: Config | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load tables from the cache, or compute and cache them.

    Tables are stored as ``cache_path/{name}_{key}.parquet``. There is no invalidation: delete the files, or
    pass ``refresh=True``, after changing the computation or its parameters. Array cells (e.g. spectra) are
    supported and come back as numpy arrays.

    Parameters
    ----------
    name : str
        Cache entry name, prefixed with the question, e.g. ``"q05_lfp"``.
    compute : Callable[[], dict[str, pd.DataFrame]]
        Function returning the tables to cache, by key.
    config : Config | None
        Project configuration, loaded from ``config.yaml`` if None.
    refresh : bool
        If True, recompute and overwrite the cached tables.

    Returns
    -------
    dict[str, pd.DataFrame]
        Tables by key.
    """
    folder = (config or load_config()).cache_path
    files = sorted(folder.glob(f"{name}_*.parquet"))
    if files and not refresh:
        return {f.stem.removeprefix(f"{name}_"): pd.read_parquet(f) for f in files}
    folder.mkdir(parents=True, exist_ok=True)
    tables = compute()
    for key, df in tables.items():
        df.to_parquet(folder.joinpath(f"{name}_{key}.parquet"))
    return tables
