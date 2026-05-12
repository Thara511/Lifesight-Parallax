"""GeoData: canonical panel-data container for geo experiments."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class GeoData:
    """Validated long-format panel data for a geo-experiment.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format panel: one row per (location, time).
    location_col, time_col, y_col : str
        Column names for the geo id, time index, and primary KPI.
    secondary_y_cols : list[str]
        Secondary KPI columns.
    covariate_cols : list[str]
        Optional covariate columns passed to SCM/BSTS.
    """

    df: pd.DataFrame
    location_col: str = "location"
    time_col: str = "time"
    y_col: str = "Y"
    secondary_y_cols: list[str] = field(default_factory=list)
    covariate_cols: list[str] = field(default_factory=list)

    # Derived
    locations: list[str] = field(init=False)
    n_locations: int = field(init=False)
    n_periods: int = field(init=False)
    time_values: list = field(init=False)

    def __post_init__(self):
        self.df = self.df.copy()
        self._validate()
        self.locations = sorted(self.df[self.location_col].unique().tolist())
        self.time_values = sorted(self.df[self.time_col].unique().tolist())
        self.n_locations = len(self.locations)
        self.n_periods = len(self.time_values)

    # ------------------------------------------------------------------
    def _validate(self):
        req = [self.location_col, self.time_col, self.y_col]
        missing = [c for c in req if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        for c in self.secondary_y_cols + self.covariate_cols:
            if c not in self.df.columns:
                raise ValueError(f"Column '{c}' not found in DataFrame")

        if self.df[self.y_col].isna().any():
            raise ValueError(f"Primary KPI '{self.y_col}' contains NaN values")

        # Balanced panel check
        counts = self.df.groupby(self.location_col)[self.time_col].nunique()
        if counts.nunique() > 1:
            raise ValueError(
                "Panel is unbalanced: each location must have the same number of periods. "
                f"Counts per location: min={counts.min()}, max={counts.max()}"
            )
        # Sort canonically
        self.df.sort_values([self.location_col, self.time_col], inplace=True)
        self.df.reset_index(drop=True, inplace=True)

    # ------------------------------------------------------------------
    def to_wide(self, y_col: Optional[str] = None) -> pd.DataFrame:
        """Pivot to wide (time × locations) for a given KPI column."""
        col = y_col or self.y_col
        return self.df.pivot(index=self.time_col, columns=self.location_col, values=col)

    def pre_post_split(self, treatment_start, treatment_end=None) -> tuple[pd.Index, pd.Index]:
        """Return (pre_period, post_period) time indices.

        If ``treatment_end`` is provided, the post window is truncated at that
        date (inclusive) — matching ``GeoLift::GeoLift``'s
        ``dplyr::filter(time <= treatment_end_time)`` semantics.
        """
        times = np.array(self.time_values)
        if isinstance(treatment_start, str) and not np.issubdtype(times.dtype, np.datetime64):
            try:
                times = pd.to_datetime(times)
                ts = pd.to_datetime(treatment_start)
                te = pd.to_datetime(treatment_end) if treatment_end is not None else None
            except Exception:
                ts = treatment_start
                te = treatment_end
        else:
            ts = treatment_start
            te = treatment_end
        pre = [t for t in times if t < ts]
        if te is not None:
            post = [t for t in times if ts <= t <= te]
        else:
            post = [t for t in times if t >= ts]
        return pd.Index(pre), pd.Index(post)

    def summary(self) -> pd.DataFrame:
        """Quick summary statistics per location."""
        grp = self.df.groupby(self.location_col)[self.y_col]
        return pd.DataFrame(
            {
                "mean": grp.mean(),
                "std": grp.std(),
                "min": grp.min(),
                "max": grp.max(),
                "n_periods": grp.count(),
            }
        )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"GeoData(n_locations={self.n_locations}, "
            f"n_periods={self.n_periods}, "
            f"y_col='{self.y_col}', "
            f"secondary={self.secondary_y_cols})"
        )
