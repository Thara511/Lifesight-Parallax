"""Incrementality-adjusted profitability metrics."""
from __future__ import annotations

from typing import Optional


def compute_ia_roas(incremental_revenue: float, spend: Optional[float]) -> Optional[float]:
    """Incrementality-Adjusted ROAS = ΔRevenue / Spend."""
    if spend is None or spend == 0:
        return None
    return incremental_revenue / spend


def compute_ia_ltv_cac(
    incremental_revenue: float,
    spend: Optional[float],
    ltv_multiplier: Optional[float],
) -> Optional[float]:
    """IA LTV:CAC = (ΔRevenue × LTV multiplier) / Spend."""
    roas = compute_ia_roas(incremental_revenue, spend)
    if roas is None or ltv_multiplier is None:
        return None
    return roas * ltv_multiplier
