"""Time-series helpers used across estimators."""
from __future__ import annotations

import numpy as np


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error, robust to small denominators."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mase(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler 2006).

    ``MASE = mean(|y - ŷ|) / mean(|y_t - y_{t-1}|)``

    The denominator is the in-sample MAE of a naive last-value forecast,
    so MASE is dimensionless and directly comparable across series.

      * MASE < 1  →  the model beats a naive last-value forecast
      * MASE = 1  →  same as naive
      * MASE > 1  →  worse than naive

    Robust to zero-valued observations (no division by ``y``). Returns
    ``inf`` if the series has no variation (all values equal).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return float("inf")
    naive_mae = float(np.mean(np.abs(np.diff(y_true))))
    if naive_mae < 1e-12:
        return float("inf")
    return float(np.mean(np.abs(y_true - y_pred)) / naive_mae)


def safe_correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])
