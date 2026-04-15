# LifeX patch notes for upstream GeoLift

These are the minimal source-level fixes applied by the LifeX project to the
vendored copy of `facebookincubator/GeoLift` so that the R package produces
confidence intervals consistent with its own point estimates and a market-
selection ranking that cannot be gamed by cancelling errors across lookback
windows.

The three bugs below were reported by multiple users on the upstream issue
tracker and confirmed against the author of `augsynth` — the R package
GeoLift depends on.

---

## 1. Wrong test statistic for the two-sided test

**File**: `R/pre_test_power.R`, `type_of_test()`.

**Before**:

```r
if (side_of_test == "two_sided") {
  stat_func <- function(x) sum(abs(x))
}
```

`sum(abs(x))` is `augsynth`'s default. It is not a test on the cumulative
ATT — it tests whether the treated series deviated from the synthetic control
in *level or dispersion*, which is an appropriate null for political-science
placebo studies but not for the lift measurement GeoLift is used for.
Consequence: the CI returned by `GeoLift()` frequently does not contain the
point estimate.

**After**: `stat_func <- function(x) abs(sum(x))` — the absolute value of
the sum, which is the correct two-sided statistic for `H0: cumulative
ATT = 0 vs HA: cumulative ATT != 0`. A new `side_of_test = "two_sided_legacy"`
preserves the old behaviour for reproducibility.

## 2. Two-sided CI composed from two one-sided tests

**File**: `R/post_test_analysis.R` (new function `TwoSidedCI`).

Even with the correct statistic, a single-shot conformal inversion does not
*guarantee* a CI that contains the point estimate when the grid misses it.
The robust construction is to run two one-sided tests, each at level `alpha/2`,
and assemble `[lower_from_positive_test, upper_from_negative_test]`. This is
now the default used by `GeoLift(..., ConfidenceIntervals = TRUE)`.

The legacy single-shot path is still accessible via
`GeoLift(..., ci_method = "single")`.

## 3. `lookback_window` error cancellation

**File**: `R/pre_test_power.R`, inside `GeoLiftMarketSelection`.

**Before**:

```r
dplyr::summarise(
  ...,
  AvgDetectedLift = mean(detected_lift)
)
...
resultsM$abs_lift_in_zero <- round(abs(AvgDetectedLift - EffectSize), 3)
```

Taking `abs()` only after averaging means a candidate market that detects
`+15%` in one lookback window and `-15%` in another gets `abs_lift_in_zero ~ 0`
— which then ranks it at the top. Positive and negative errors cancel.

**After**: the per-simulation absolute error is averaged during the
`summarise` step as a new column `MeanAbsLiftError`, and
`abs_lift_in_zero` is populated from it. `AvgDetectedLift` is retained
for reporting.

---

## Why LifeX cares

The `lifex` Python package uses GeoLift-style algorithms (ported to pure
Python) for its SCM leg and its `MarketSelector`. The Python port was
written against the corrected algorithms above — these patches align the
vendored R source so that (a) users who still want to use the R package can
run an apples-to-apples comparison, and (b) anyone reading this directory as
the algorithmic reference for LifeX sees the correct statistic.

## Acknowledgement

Thanks to the upstream bug report (see GeoLift GitHub issues) that
diagnosed the `sum(abs(x))` vs `abs(sum(x))` mix-up and the `lookback_window`
cancellation.
