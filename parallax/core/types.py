"""Shared dataclasses and type aliases."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

import pandas as pd


@dataclass
class LiftEstimate:
    """Standardized output from any estimator (SCM, BSTS, DiD)."""

    method: str  # "SCM" | "BSTS" | "DiD"
    kpi: str
    treatment_location: Union[str, list[str]]  # market name, list, or "aggregate"

    # Point estimates
    absolute_effect: float = 0.0
    relative_effect: float = 0.0  # decimal lift, e.g. 0.10 = 10%
    average_effect: float = 0.0

    # Uncertainty (absolute scale)
    ci_lower: float = 0.0
    ci_upper: float = 0.0
    ci_level: float = 0.95
    relative_ci_lower: float = 0.0
    relative_ci_upper: float = 0.0

    # Significance
    p_value: Optional[float] = None
    posterior_prob: Optional[float] = None

    # Quality
    pre_period_mape: Optional[float] = None
    pre_period_mase: Optional[float] = None  # Hyndman & Koehler 2006; <1 beats naive last-value
    pre_period_rmse: Optional[float] = None
    pre_period_correlation: Optional[float] = None

    # Series
    observed: Optional[pd.Series] = None
    predicted: Optional[pd.Series] = None
    pointwise_effect: Optional[pd.Series] = None
    cumulative_effect: Optional[pd.Series] = None

    # Free-form extras
    extras: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @property
    def is_significant(self) -> bool:
        if self.p_value is not None:
            return self.p_value < (1 - self.ci_level)
        if self.posterior_prob is not None:
            return self.posterior_prob > self.ci_level
        return self.ci_lower * self.ci_upper > 0  # CI excludes 0

    def to_row(self) -> dict:
        """Flat row for a summary table."""
        loc = (
            self.treatment_location
            if isinstance(self.treatment_location, str)
            else ",".join(self.treatment_location)
        )
        return {
            "method": self.method,
            "kpi": self.kpi,
            "treatment": loc,
            "absolute_effect": self.absolute_effect,
            "relative_effect": self.relative_effect,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "relative_ci_lower": self.relative_ci_lower,
            "relative_ci_upper": self.relative_ci_upper,
            "p_value": self.p_value,
            "posterior_prob": self.posterior_prob,
            "pre_period_mape": self.pre_period_mape,
            "pre_period_mase": self.pre_period_mase,
            "significant": self.is_significant,
        }
