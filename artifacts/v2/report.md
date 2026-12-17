# Calibrated Allocation v2 — Development Profile Report

**Label:** exploratory/development suite on the same frozen 50-stock panel and 2019–2026 test path previously used by the v1 confirmatory study. This report does **not** replace the pre-registered v1 negative result and is not a fresh out-of-sample confirmation.

- **Seeds:** 20261217, 20261218, 20261219
- **Test months:** 94
- **Runtime:** 1332.4 s
- **Git commit at run:** `bed7a60f4577887a81a4c0646d37d908ac740709`
- **Generated:** 2026-12-17T23:39:53.196894

## What v2 adds

- Ridge plug-in comparator with alpha selected on a training tail only.
- State-conditioned scale-head pre-training by pinball regression on training residuals.
- Mondrian (ex-ante volatility-regime) adaptive conformal multipliers.
- Multi-seed DFL/MSE replication with seed mean/std/min/max.
- Cost sensitivity (0/5/10/20/50 bps) from fixed weights and gross returns.
- Holm-adjusted paired block-bootstrap contrasts.
- Automatic report, manifest with SHA-256 hashes, and environment capture.

## Panel validation

Months **262**, assets **50**, asset features **11**, state features **7**, minimum covariance eigenvalue **3.683**. Target cross-sectional mean absolute deviation: **0.000**.

## Stronger baseline and seed training

Ridge alpha selected on the training tail: **1000.0**; validation MSE **28.365**.

| seed | MSE best epoch | DFL-det best | DFL-ad best | scale pinball | seconds |
|---|---|---|---|---|---|
| 20261217 | 1 | 3 | 4 | 0.0893 | 311.8 |
| 20261218 | 1 | 3 | 6 | 0.1050 | 564.0 |
| 20261219 | 1 | 7 | 2 | 0.1069 | 423.6 |

### Test forecast quality

| seed | model | test R² | test rank IC |
|---|---|---|---|
| 20261217 | mse | 0.0004 | 0.0283 |
| 20261217 | dfl_deterministic | 0.0001 | 0.0225 |
| 20261217 | dfl_adaptive | 0.0004 | 0.0335 |
| 20261218 | mse | 0.0008 | 0.0343 |
| 20261218 | dfl_deterministic | 0.0007 | 0.0335 |
| 20261218 | dfl_adaptive | 0.0006 | 0.0303 |
| 20261219 | mse | -0.0007 | -0.0281 |
| 20261219 | dfl_deterministic | -0.0010 | -0.0313 |
| 20261219 | dfl_adaptive | -0.0007 | -0.0308 |

## Seed-averaged performance

Metrics below average monthly net returns across seeds for each strategy and use the common 0.30 L1 turnover cap, 10 bps baseline cost, and seed-averaged turnover.

| Strategy | Sharpe | Ann. geo % | Vol % | Max DD % | CVaR 5% | 1-way TO |
|---|---|---|---|---|---|---|
| equal_weight | 0.865 | 17.42 | 17.24 | -22.45 | -9.73 | 0.028 |
| michaud | 0.861 | 18.63 | 18.87 | -29.65 | -9.64 | 0.148 |
| herc | 0.816 | 15.07 | 15.40 | -19.56 | -8.21 | 0.135 |
| hrp | 0.763 | 13.40 | 14.33 | -18.65 | -7.21 | 0.126 |
| mvo_robust_full_fixed | 0.670 | 11.50 | 13.63 | -17.94 | -6.05 | 0.095 |
| mvo_ridge_plugin | 0.631 | 12.24 | 16.14 | -19.22 | -8.60 | 0.147 |
| dfl_deterministic | 0.620 | 10.74 | 13.65 | -17.66 | -6.47 | 0.032 |
| dfl_adaptive_calibrated | 0.609 | 10.84 | 14.12 | -21.03 | -6.55 | 0.104 |
| dfl_adaptive_mondrian | 0.608 | 10.82 | 14.12 | -21.04 | -6.54 | 0.104 |
| mvo_plugin | 0.607 | 10.56 | 13.65 | -17.80 | -6.56 | 0.032 |
| mvo_robust_factor_fixed | 0.607 | 10.80 | 14.13 | -21.33 | -6.50 | 0.106 |
| dfl_adaptive_raw | 0.602 | 10.73 | 14.12 | -21.15 | -6.58 | 0.098 |
| black_litterman | 0.599 | 10.38 | 13.56 | -17.90 | -6.62 | 0.028 |
| minvar_rmt | 0.584 | 10.22 | 13.67 | -18.68 | -7.25 | 0.027 |
| minvar_lw_linear | 0.555 | 9.72 | 13.52 | -18.45 | -6.63 | 0.025 |
| minvar_lw_nonlinear | 0.550 | 9.62 | 13.45 | -18.29 | -6.58 | 0.025 |

### Seed variability (Sharpe)

| Strategy | N seeds | Mean | Std | Min | Max |
|---|---|---|---|---|---|
| equal_weight | 3 | 0.865 | 0.000 | 0.865 | 0.865 |
| mvo_plugin | 3 | 0.604 | 0.018 | 0.587 | 0.622 |
| dfl_deterministic | 3 | 0.616 | 0.023 | 0.598 | 0.642 |
| dfl_adaptive_calibrated | 3 | 0.609 | 0.003 | 0.607 | 0.613 |
| mvo_ridge_plugin | 3 | 0.631 | 0.000 | 0.631 | 0.631 |
| dfl_adaptive_mondrian | 3 | 0.608 | 0.004 | 0.604 | 0.611 |

## Paired block bootstrap + Holm (seed-averaged returns)

| Contrast | ΔSharpe | 95% CI | Δ ret %/yr | p raw | p Holm | Holm<.05 |
|---|---|---|---|---|---|---|
| dfl_adaptive_vs_plugin | 0.002 | [-0.165, 0.153] | 0.32 | 0.9720 | 1.0000 | False |
| dfl_deterministic_vs_plugin | 0.013 | [-0.003, 0.028] | 0.17 | 0.1090 | 0.8720 | False |
| ridge_plugin_vs_plugin | 0.024 | [-0.193, 0.230] | 1.90 | 0.8170 | 1.0000 | False |
| dfl_adaptive_vs_ridge_plugin | -0.022 | [-0.290, 0.233] | -1.58 | 0.8710 | 1.0000 | False |
| dfl_deterministic_vs_ridge_plugin | -0.012 | [-0.222, 0.213] | -1.73 | 0.9290 | 1.0000 | False |
| dfl_mondrian_vs_adaptive | -0.001 | [-0.006, 0.003] | -0.02 | 0.6440 | 1.0000 | False |
| dfl_adaptive_vs_equal_weight | -0.256 | [-0.684, 0.110] | -6.32 | 0.1810 | 1.0000 | False |
| ridge_plugin_vs_equal_weight | -0.234 | [-0.619, 0.074] | -4.74 | 0.1660 | 1.0000 | False |

## Cost sensitivity (Sharpe, seed-averaged)

```text
cost_bps                  0.0    5.0    10.0   20.0   50.0
strategy                                                  
dfl_adaptive_calibrated  0.627  0.618  0.609  0.592  0.539
dfl_deterministic        0.625  0.622  0.620  0.614  0.598
equal_weight             0.869  0.867  0.865  0.861  0.850
mvo_plugin               0.612  0.610  0.607  0.602  0.585
mvo_ridge_plugin         0.653  0.642  0.631  0.609  0.544
```

Full table: `cost_sensitivity.csv`.

## Subperiod robustness (seed-averaged, 10 bps)

```text
strategy               dfl_adaptive_calibrated  dfl_deterministic  equal_weight  mvo_plugin  mvo_ridge_plugin
window                                                                                                       
excl_2020_2021                           0.525              0.606         0.786       0.596             0.592
excl_covid_crash                         0.518              0.580         0.844       0.569             0.589
first_half_2019_2022                     0.651              0.621         0.775       0.605             0.602
full                                     0.609              0.620         0.865       0.607             0.631
second_half_2023_2026                    0.560              0.628         1.064       0.621             0.670
```

## Conformal calibration and radius diagnostics

| seed | factor cov | Mondrian cov | full score cov | raw radius CV | final radius CV | raw radius mean cal | final radius mean |
|---|---|---|---|---|---|---|---|
| 20261217 | 0.702 | 0.745 | 0.011 | 0.3994 | 0.3994 | 2.577 | 2.788 |
| 20261218 | 0.904 | 0.883 | 0.011 | 0.2909 | 0.2909 | 2.511 | 3.498 |
| 20261219 | 0.883 | 0.915 | 0.011 | 0.2431 | 0.2431 | 2.573 | 3.284 |

## Interpretation and limits

- **This is development evidence, not confirmation.** The same test path was already used by v1; the v1 confirmatory verdict remains REJECT for adoption.
- If the radius head now varies with state, that fixes the v1 degeneracy as an engineering/methodological demonstration, but coverage remains for the projected realized-return residual, not the conditional mean or full 50-d parameter.
- Multi-seed spread quantifies training-seed sensitivity, not sampling uncertainty across market histories; it does not fix survivorship bias or the single 2019–2026 path.
- Cost sensitivity assumes proportional linear costs and fixed weights; it does not model market impact, capacity, or re-optimization under different costs.
- Holm adjustment covers only the declared v2 bootstrap family; other diagnostics remain exploratory.
- No claim here establishes investability or superiority over 1/N on a fresh universe.

## Files

`results.json`, `environment.json`, `manifest.json`, `performance_by_seed.csv`, `performance_summary.csv`, `performance_seed_averaged.csv`, `monthly_returns_by_seed.csv`, `monthly_returns_seed_averaged.csv`, `bootstrap_holm.csv`, `cost_sensitivity.csv`, `subperiod_robustness.csv`, `weights.npz`.

