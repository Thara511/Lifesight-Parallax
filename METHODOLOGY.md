# Parallax — Methodology Report

How the geo-experiment pipeline works end to end, as currently implemented.
Pipeline order: **Load data → EDA & exclusion → Market selection → Design → Run (triangulated estimate) → Profitability**.

---

## 1. Data loading & column mapping

- Input: one row per `(geo, time, KPI)`. Sample dataset = synthetic blackout with a known +10% lift (used to sanity-check numbers).
- Column roles (geo / time / primary KPI / optional secondary KPI) are auto-guessed by name and user-adjustable.
- For market selection, daily data is **aggregated to weekly** (sum per geo-week); missing geo×time cells are **zero-filled** so panels are balanced.

---

## 2. EDA — per-geo diagnostics

For each geo a battery of statistics is computed on its KPI series and its relationship to the rest of the panel.

| Metric | Definition |
|---|---|
| `share`, `share_z` | Geo's fraction of total panel KPI; z-score across geos |
| `cv`, `cv_z` | Coefficient of variation (σ/μ); z-score across geos |
| `corr` | Contemporaneous correlation with rest-of-panel (self excluded) |
| `max_xcorr`, `best_lag` | Max \|cross-correlation\| with rest-of-panel over lags −4…+4, and the lag achieving it |
| `seas_corr` | Correlation of the geo's STL seasonal component vs the panel's STL seasonal (period = 7, robust STL) |
| `adf_p` | Augmented Dickey-Fuller p-value, trend-stationary spec (`regression="ct"`) |
| `eg_p` | Engle-Granger cointegration p-value vs rest-of-panel (computed **only** for nonstationary geos, ≥20 obs) |
| `zero_rate`, `outliers`, `n_obs` | Fraction of zero periods; count of \|within-series z\|>3; non-zero observation count |

### Diagnostic flags (thresholds)

| Flag | Rule | Rationale |
|---|---|---|
| `tiny` / `huge` | `share_z < −1.5` / `> 2.5` | Too small to matter / dominates the donor pool |
| `noisy` | `cv_z > 1.5` | Volatility well above peers |
| `uncorrelated` | `max_xcorr < 0.3` | No lead/lag relationship to the panel — SCM cannot reconstruct it |
| `lagged(±k)` | `best_lag ≠ 0` and `max_xcorr − |corr| > 0.15` | Leads/lags the panel (informative, flagged not penalised) |
| `sparse` | `zero_rate > 0.20` | Too many zero periods for stable fitting |
| `spiky` | `outliers > 2` | Anomaly-prone |
| `nonstationary` | `adf_p > 0.20` | Trending series |
| `not_cointegrated` | nonstationary **and** `eg_p > 0.10` | Trends, with no shared long-run path to the panel — SCM weights unreliable |
| `short-history` | `n_obs < max(8, 0.5·n_periods)` | Insufficient history |
| `seasonal_mismatch` | `seas_corr < 0.3` | Seasonal shape differs from panel — biases the counterfactual |

The cross-lag metric deliberately replaces raw contemporaneous correlation for the "uncorrelated" decision so geos that merely lead/lag the panel are not wrongly excluded.

### Recommendation engine

Each flagged geo is scored into a priority tier:

- **⚠ Strong (remove):** any of `not_cointegrated`, `huge`, `uncorrelated`, `sparse`+history issues, or **≥3 flags**.
- **↳ Consider:** `seasonal_mismatch`, standalone data-quality flags, or **2 flags**.
- Single mild flags (e.g. lone `noisy`, lone `nonstationary`) are surfaced but not recommended for removal.

Reasons are shown per geo; "Tick recommended" pre-selects the strong+consider set. Applying the filter removes those geos from **all** downstream steps (verified post-filter).

---

## 3. Parallel-trends check

A standalone PASS/CAUTION/FAIL assessment, independent of any estimator:

- For each geo, regress its **share of the panel** on time (`scipy.stats.linregress`).
- `drift = slope·(n−1) / mean_share` (total share change as a fraction of the geo's average share).
- A geo **fails** if `p < 0.05` **and** `|drift| > 0.25` (statistically significant and economically meaningful).
- Verdict: **PASS** (0 fail), **CAUTION** (≤20% of geos fail — they are named), **FAIL** (>20% fail).
- Visuals: per-geo drift lollipop with a ±25% acceptance band, plus share-over-time lines for only the violating geos.

Rationale: under parallel trends a geo holds a stable share of the panel; a sloping share is the practical signature of a violation.

---

## 4. Market selection

Selects treatment-market groups by **out-of-sample SCM fit**, swept over user-chosen parameter combinations.

**Cross-validation:** non-overlapping rolling-origin folds (default 3). Each holdout = `treatment_periods` long; training expands leftward; newest fold first. For each candidate (treatment subset, k = 1…max_k), SCM weights are solved on training and evaluated on the held-out window.

**Per-candidate metrics**
- `r2_total` = 1 − Var(treated − counterfactual) / Var(treated) on the holdout.
- `r2_seasonal` = R² on the STL seasonal component of the holdout.
- `r2_combined` = 0.5·seasonal + 0.5·total (rationale: CI width ∝ σ_resid/√T, and σ_resid² = (1−R²)·σ_treated² → higher R² ⇒ lower MDE).
- `MASE` = error vs a random-walk naive forecast (gate: >1 ⇒ SCM beats nothing).
- `bias` = mean(treated − CF) / mean(treated) on holdout (flag if \|bias\| > 2%).
- `parallel_trends_p` = a **model-free** DiD interaction test on the full pre-period (breaks circular validation).
- **Power / MDE:** effect injection on the held-out window; MDE = smallest injected effect reaching power ≥ 0.8 (two-sided z-test, σ from pre-period residuals).
- `abs_lift_in_zero` = mean \|detected lift\| under zero true effect across lookback windows (placebo robustness).

**Hard filter:** candidates whose treatment share > `max_market_share` (default 50%) are dropped.

**Ranking key** (GeoLift-style): `(flag_count, MDE asc, −R² , abs_lift_in_zero)`. Number of treatment markets `k` is a column, not a ranking term.

**Parameter sweep:** Test duration and target lift are multi-select. The selector runs for the **cartesian product** of chosen durations × target lifts; results are merged into one table tagged with `Dur(wk)` and `Target`, ranked by smallest MDE so design trade-offs are directly comparable.

---

## 5. Estimators (run at experiment time)

Three independent methods estimate the same effect:

**SCM** — donor weights via constrained QP (`quadprog`): minimise pre-period reconstruction error subject to `Σw=1, w≥0`. Augmentation options: augsynth-style ridge (CV-tuned λ) or ElasticNet de-biasing. Inference by **conformal permutation** (1000 perms; statistic = |Σ residuals|; CI inverted by grid search over the null effect).

**DiD** — two-way OLS `y ~ treat*post` with **location-clustered** SEs, plus a location-block bootstrap (1000); the reported CI is the union of analytical and bootstrap. Pre-trend placebo on a median split.

**BSTS** — Bayesian structural time series via `tfcausalimpact` (local level + 7-period seasonality + control regression); fallback `BayesianRidge`. Effect = observed − posterior-predicted counterfactual.

---

## 6. Triangulation & profitability

- **Quality gates:** SCM/BSTS pass if pre-period `MASE < 1.0`; DiD passes if `parallel_trends_p > 0.10`. Failing methods are dropped.
- **Aggregate:** median relative effect across passing methods; concordance checks on sign agreement, CI overlap, and effect dispersion.
- **Profitability:** `IA-ROAS = incremental_revenue / spend`; `IA-LTV:CAC = IA-ROAS × ltv_multiplier`, from the median absolute effect.

---

## Key assumptions & limitations

- SCM/DiD/BSTS all rely (explicitly or implicitly) on **parallel pre-trends** and **no unobserved shocks** hitting treated and donors differentially — hence the heavy EDA + parallel-trends gating before any estimate.
- Market selection ranks by **out-of-sample SCM fit only**; the parallel-trends test is a model-free gate, not the ranking metric.
- Cointegration is only meaningful for nonstationary series, so `eg_p` is intentionally `NaN` for stationary geos (not a bug).
- The parameter sweep cost scales with the number of duration×lift combinations (warned above 16).
