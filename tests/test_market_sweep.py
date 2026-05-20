"""Ranking-policy contract for MarketSelector.sweep / MarketCandidate.rank_tuple.

Pins the lexicographic gate we validated on the goodr data:
trustworthy (MASE/BIAS-clean AND R2 >= min_r2) -> adequate (clears an MDE
bar AND power >= min_power) -> cheapest (market_share * duration) -> highest
R2 -> lowest MDE -> no PT flag -> fewest markets.
"""
import warnings

import numpy as np

import parallax
from parallax.pretest.market_selection import MarketCandidate
from parallax.datasets.sample_data import load_synthetic_blackout


def _mk(name, *, r2, cost, trustworthy, adequate, mde=0.05, pt=False, k=1):
    return MarketCandidate(
        treatment_locations=[name] if k == 1 else [f"{name}{i}" for i in range(k)],
        control_locations=["c0", "c1", "c2"],
        r2_combined=r2, r2_total=r2, r2_seasonal=float("nan"),
        mase=0.5, bias=0.0, mase_flag=False, bias_flag=False,
        parallel_trends_p=0.5, parallel_trends_flag=pt,
        mde=mde, power_at_target=0.9, investment_needed=0.0,
        market_share=0.05, cost=cost,
        is_trustworthy=trustworthy, is_adequate=adequate,
    )


def test_lexicographic_order_matches_validated_policy():
    # Mirrors the goodr scenario: a cheap tiny market with garbage R2 must
    # never outrank a trustworthy+adequate design, no matter how cheap.
    west_virginia = _mk("WV", r2=-2.963, cost=0.016, trustworthy=False, adequate=True)
    cheap_ok      = _mk("PA", r2=0.792, cost=0.294, trustworthy=True,  adequate=True)
    mid_ok_hi_r2  = _mk("MO", r2=0.764, cost=0.440, trustworthy=True,  adequate=True)
    mid_ok_lo_r2  = _mk("AR", r2=0.565, cost=0.440, trustworthy=True,  adequate=True, pt=True)
    underpowered  = _mk("DE", r2=0.90,  cost=0.010, trustworthy=True,  adequate=False)
    biased        = _mk("CT", r2=0.987, cost=0.020, trustworthy=False, adequate=True)

    pool = [west_virginia, biased, mid_ok_lo_r2, underpowered, cheap_ok, mid_ok_hi_r2]
    pool.sort(key=lambda c: c.rank_tuple)
    order = [c.treatment_locations[0] for c in pool]

    # 1. trustworthy+adequate first, cheapest -> then R2 tiebreak
    assert order[0] == "PA"                       # cheapest trustworthy+adequate
    assert order[1] == "MO" and order[2] == "AR"  # equal cost -> higher R2 wins
    # 2. trustworthy-but-underpowered sits below all trustworthy+adequate
    assert order[3] == "DE"
    # 3. untrustworthy (bad R2 / BIAS) sinks to the bottom regardless of cost
    assert set(order[4:]) == {"WV", "CT"}
    # WV (cost 0.016) before CT (cost 0.020) within the untrustworthy tier
    assert order[4] == "WV" and order[5] == "CT"


def test_negative_r2_demoted_even_at_lowest_floor():
    bad = _mk("X", r2=-0.3, cost=0.01, trustworthy=False, adequate=True)
    good = _mk("Y", r2=0.6, cost=0.50, trustworthy=True, adequate=True)
    pool = [bad, good]
    pool.sort(key=lambda c: c.rank_tuple)
    assert pool[0].treatment_locations == ["Y"]  # trust beats cost


def test_sweep_gate_respects_min_r2():
    warnings.filterwarnings("ignore")
    df = load_synthetic_blackout(true_lift=0.10, treatment_period=90)
    gd = parallax.GeoData(df=df, location_col="location", time_col="time", y_col="Y")

    common = dict(
        data=gd, durations=[8], targets=[0.10], k_range=[1, 2],
        seasonal_period=2, max_combinations_per_k=12, min_power=0.80,
        mde_bars=(0.05, 0.10),
    )
    strict = parallax.MarketSelector.sweep(min_r2=0.50, **common)
    loose = parallax.MarketSelector.sweep(min_r2=-1.0, **common)

    assert isinstance(strict, parallax.MarketSweepResult)
    # Every considered candidate must satisfy the full trustworthy+adequate gate
    for c in strict.considered:
        assert c.is_trustworthy and c.is_adequate
        assert not c.mase_flag and not c.bias_flag
        assert np.isfinite(c.r2_combined) and c.r2_combined >= 0.50
    # Loosening the floor can only admit more (monotone), never fewer
    assert len(loose.considered) >= len(strict.considered)
    # to_dataframe shape the notebook depends on
    cols = list(strict.to_dataframe().columns)
    assert cols == ["Dur(wk)", "Target", "Markets", "k", "MDE", "MDE≤",
                    "Power", "R2", "Share", "Flags", "OK?"]
