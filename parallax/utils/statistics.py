"""Statistical utilities (bootstrap, conformal helpers)."""
from __future__ import annotations

import numpy as np


def block_bootstrap_ci(
    values_per_cluster: dict,
    statistic_fn,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_seed: int = 42,
) -> tuple[float, float, np.ndarray]:
    """Cluster (block) bootstrap CI.

    Parameters
    ----------
    values_per_cluster : dict
        Mapping of cluster_id -> array-like of observations / residuals.
        Resampling is done at the cluster level (replacement).
    statistic_fn : callable
        Function that accepts a list of cluster arrays and returns a scalar.
    """
    rng = np.random.default_rng(random_seed)
    cluster_ids = list(values_per_cluster.keys())
    boot_stats = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        sampled = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
        boot_stats[b] = statistic_fn([values_per_cluster[c] for c in sampled])
    lo = float(np.quantile(boot_stats, alpha / 2))
    hi = float(np.quantile(boot_stats, 1 - alpha / 2))
    return lo, hi, boot_stats
