"""Abstract base for all Parallax estimators."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from parallax.core.config import ExperimentConfig
from parallax.core.data import GeoData
from parallax.core.types import LiftEstimate


class BaseEstimator(ABC):
    """Common interface for SCM, BSTS, and DiD estimators."""

    method_name: str = "Base"

    def __init__(self):
        self._fitted: bool = False
        self._estimates: Optional[list[LiftEstimate]] = None

    @abstractmethod
    def fit(self, data: GeoData, config: ExperimentConfig) -> "BaseEstimator":
        ...

    @abstractmethod
    def estimate(self) -> list[LiftEstimate]:
        ...

    def plot(self):  # pragma: no cover - optional override
        raise NotImplementedError(f"{type(self).__name__} does not implement .plot()")

    def summary(self) -> str:
        if not self._estimates:
            return f"{self.method_name}: not fitted"
        lines = [f"=== {self.method_name} ==="]
        for est in self._estimates:
            lines.append(
                f"  [{est.kpi} | {est.treatment_location}] "
                f"abs={est.absolute_effect:,.2f}  rel={est.relative_effect:.2%}  "
                f"CI=[{est.relative_ci_lower:.2%}, {est.relative_ci_upper:.2%}]  "
                f"p={est.p_value if est.p_value is not None else float('nan'):.4f}"
            )
        return "\n".join(lines)
