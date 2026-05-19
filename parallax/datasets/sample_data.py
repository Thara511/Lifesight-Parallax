"""Synthetic geo-panel data for demos and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_sample_geo_data(
    n_locations: int = 40,
    n_periods: int = 90,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a long-format synthetic geo panel with one primary KPI and two secondaries.

    Includes a shared latent trend so SCM has signal, plus per-location noise.
    """
    rng = np.random.default_rng(seed)
    cities = [f"city_{i:02d}" for i in range(n_locations)]

    t = np.arange(n_periods)
    trend = 100 + 0.4 * t
    weekly = 8 * np.sin(2 * np.pi * t / 7)

    rows = []
    for c in cities:
        intercept = rng.uniform(80, 220)
        slope = rng.uniform(0.2, 0.8)
        noise = rng.normal(0, 6, size=n_periods)
        y = intercept + slope * trend + weekly + noise
        trials = 0.05 * y + rng.normal(0, 1.0, size=n_periods)
        signups = 0.02 * y + rng.normal(0, 0.5, size=n_periods)
        for k in range(n_periods):
            rows.append({
                "location": c,
                "time": int(k),
                "Y": float(y[k]),
                "Y_secondary_trials": float(trials[k]),
                "Y_secondary_signups": float(signups[k]),
            })
    return pd.DataFrame(rows)


def load_synthetic_blackout(
    n_locations: int = 40,
    n_periods: int = 120,
    treatment_period: int = 90,
    treatment_locations: list[str] | None = None,
    true_lift: float = 0.10,
    seed: int = 7,
) -> pd.DataFrame:
    """Inject a known lift into specified locations for ground-truth tests."""
    df = load_sample_geo_data(n_locations=n_locations, n_periods=n_periods, seed=seed)
    if treatment_locations is None:
        treatment_locations = [f"city_{i:02d}" for i in range(3)]
    mask = (df["location"].isin(treatment_locations)) & (df["time"] >= treatment_period)
    # Negative lift = blackout / pause; positive = launch boost.
    df.loc[mask, "Y"] *= (1 + true_lift)
    df.loc[mask, "Y_secondary_trials"] *= (1 + 0.7 * true_lift)
    df.loc[mask, "Y_secondary_signups"] *= (1 + 0.5 * true_lift)
    return df
