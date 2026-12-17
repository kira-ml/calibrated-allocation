# Calibrated Allocation v3 — Research-Grade Development Report

**Label:** exploratory/development suite on the same frozen 50-stock panel and 2019–2026 test path previously used by v1/v2. This is **not** a fresh confirmatory holdout and does not replace the pre-registered v1 REJECT verdict.

- **Seeds:** 20261217, 20261218, 20261219
- **Test months:** 94
- **Runtime:** 2250.3 s
- **Git state:** `a619a81d114d5b993b589b1b86385daf395c713d`
- **Generated:** 2026-12-18T01:19:53.123673

## What v3 adds to v0.2

- Statistical factor covariance: top-k PCA systematic component plus diagonal residual.
- New risk-model strategies: `minvar_factor`, `mvo_ridge_factor`.
- Weighted conformal CQR (exponential age weights) and causal online ACI radius updates.
- Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR) with trial-count deflation.
- Solver hierarchy: Clarabel primary, OSQP QP fallback, SCS final fallback, plus primal feasibility validation.
- 20 strategies, 3 model seeds, Holm-adjusted contrasts, cost/subperiod sensitivity, manifest.

## Factor risk model

Top-k factors **5**; mean effective rank 7.27 → 6.85 (1 = one factor, N = isotropic). Ridge alpha: **1000.0**; tail validation MSE **28.365**.

## Seed-averaged performance (20 strategies, 10 bps, common cap)

| Strategy | Sharpe | Ann. geo % | Vol % | Max DD % | CVaR 5% | 1-way TO |
|---|---|---|---|---|---|---|
| equal_weight | 0.865 | 17.42 | 17.24 | -22.45 | -9.73 | 0.028 |
| michaud | 0.861 | 18.63 | 18.87 | -29.65 | -9.64 | 0.148 |
| herc | 0.816 | 15.07 | 15.40 | -19.56 | -8.21 | 0.135 |
| hrp | 0.763 | 13.40 | 14.33 | -18.65 | -7.21 | 0.126 |
| mvo_robust_full_fixed | 0.670 | 11.50 | 13.63 | -17.94 | -6.05 | 0.095 |
| mvo_ridge_factor | 0.635 | 12.20 | 15.93 | -19.51 | -8.49 | 0.147 |
| mvo_ridge_plugin | 0.631 | 12.24 | 16.14 | -19.22 | -8.60 | 0.147 |
| minvar_factor | 0.620 | 10.64 | 13.43 | -17.60 | -6.47 | 0.028 |
| dfl_deterministic | 0.620 | 10.74 | 13.65 | -17.66 | -6.47 | 0.032 |
| dfl_adaptive_aci | 0.611 | 10.87 | 14.13 | -21.19 | -6.51 | 0.107 |
| dfl_adaptive_weighted | 0.609 | 10.84 | 14.12 | -21.03 | -6.55 | 0.104 |
| dfl_adaptive_calibrated | 0.609 | 10.84 | 14.12 | -21.03 | -6.55 | 0.104 |
| dfl_adaptive_mondrian | 0.608 | 10.82 | 14.12 | -21.04 | -6.54 | 0.104 |
| mvo_plugin | 0.607 | 10.56 | 13.65 | -17.80 | -6.56 | 0.032 |
| mvo_robust_factor_fixed | 0.607 | 10.80 | 14.13 | -21.33 | -6.50 | 0.106 |
| dfl_adaptive_raw | 0.602 | 10.73 | 14.12 | -21.15 | -6.58 | 0.098 |
| black_litterman | 0.599 | 10.38 | 13.56 | -17.90 | -6.62 | 0.028 |
| minvar_rmt | 0.584 | 10.22 | 13.67 | -18.68 | -7.25 | 0.027 |
| minvar_lw_linear | 0.555 | 9.72 | 13.52 | -18.45 | -6.63 | 0.025 |
| minvar_lw_nonlinear | 0.550 | 9.62 | 13.45 | -18.29 | -6.58 | 0.025 |

## Multiple-testing-aware Sharpe inference

| Strategy | PSR | DSR | SR0 annual | Trials |
|---|---|---|---|---|
| michaud | 0.991 | 0.968 | 0.181 | 20 |
| equal_weight | 0.990 | 0.967 | 0.181 | 20 |
| herc | 0.987 | 0.958 | 0.181 | 20 |
| hrp | 0.982 | 0.945 | 0.181 | 20 |
| mvo_robust_full_fixed | 0.972 | 0.919 | 0.181 | 20 |
| mvo_ridge_factor | 0.960 | 0.894 | 0.181 | 20 |
| minvar_factor | 0.961 | 0.894 | 0.181 | 20 |
| mvo_ridge_plugin | 0.959 | 0.893 | 0.181 | 20 |
| dfl_deterministic | 0.960 | 0.892 | 0.181 | 20 |
| dfl_adaptive_aci | 0.958 | 0.889 | 0.181 | 20 |
| dfl_adaptive_weighted | 0.958 | 0.887 | 0.181 | 20 |
| dfl_adaptive_calibrated | 0.958 | 0.887 | 0.181 | 20 |
| dfl_adaptive_mondrian | 0.958 | 0.887 | 0.181 | 20 |
| mvo_robust_factor_fixed | 0.957 | 0.886 | 0.181 | 20 |
| mvo_plugin | 0.956 | 0.885 | 0.181 | 20 |
| dfl_adaptive_raw | 0.956 | 0.884 | 0.181 | 20 |
| black_litterman | 0.954 | 0.880 | 0.181 | 20 |
| minvar_rmt | 0.948 | 0.869 | 0.181 | 20 |
| minvar_lw_linear | 0.941 | 0.854 | 0.181 | 20 |
| minvar_lw_nonlinear | 0.940 | 0.852 | 0.181 | 20 |

## Paired block bootstrap + Holm (seed-averaged returns)

| Contrast | ΔSharpe | 95% CI | Δ ret %/yr | p raw | p Holm | Holm<.05 |
|---|---|---|---|---|---|---|
| dfl_adaptive_vs_plugin | 0.002 | [-0.165, 0.153] | 0.32 | 0.9720 | 1.0000 | False |
| dfl_deterministic_vs_plugin | 0.013 | [-0.003, 0.028] | 0.17 | 0.1090 | 1.0000 | False |
| ridge_plugin_vs_plugin | 0.024 | [-0.193, 0.230] | 1.90 | 0.8170 | 1.0000 | False |
| ridge_factor_vs_ridge_plugin | 0.004 | [-0.061, 0.082] | -0.07 | 0.8750 | 1.0000 | False |
| minvar_factor_vs_minvar_lw | 0.065 | [-0.021, 0.132] | 0.83 | 0.1140 | 1.0000 | False |
| dfl_adaptive_vs_ridge_factor | -0.026 | [-0.287, 0.220] | -1.51 | 0.8340 | 1.0000 | False |
| dfl_weighted_vs_adaptive | 0.000 | [-0.000, 0.000] | 0.00 | 0.9610 | 1.0000 | False |
| dfl_aci_vs_adaptive | 0.002 | [-0.011, 0.013] | 0.03 | 0.7770 | 1.0000 | False |
| dfl_adaptive_vs_equal_weight | -0.256 | [-0.684, 0.110] | -6.32 | 0.1810 | 1.0000 | False |
| ridge_plugin_vs_equal_weight | -0.234 | [-0.619, 0.074] | -4.74 | 0.1660 | 1.0000 | False |

## Shift-aware conformal calibration

| seed | pooled | Mondrian | weighted | online ACI | full score | raw CV | ACI q init→final |
|---|---|---|---|---|---|---|---|
| 20261217 | 0.702 | 0.745 | 0.702 | 0.798 | 0.011 | 0.399 | 1.28→1.72 |
| 20261218 | 0.904 | 0.883 | 0.904 | 0.968 | 0.011 | 0.291 | 1.51→1.20 |
| 20261219 | 0.883 | 0.915 | 0.883 | 0.968 | 0.011 | 0.243 | 1.47→1.16 |

## Robustness: cost and subperiod (seed-averaged)

```text
cost_bps                  0.0    5.0    10.0   20.0   50.0
strategy                                                  
dfl_adaptive_aci         0.630  0.620  0.611  0.593  0.539
dfl_adaptive_calibrated  0.627  0.618  0.609  0.592  0.539
dfl_adaptive_weighted    0.627  0.618  0.609  0.592  0.539
equal_weight             0.869  0.867  0.865  0.861  0.850
mvo_plugin               0.612  0.610  0.607  0.602  0.585
mvo_ridge_factor         0.657  0.646  0.635  0.613  0.546
mvo_ridge_plugin         0.653  0.642  0.631  0.609  0.544
```

```text
strategy               dfl_adaptive_aci  dfl_adaptive_calibrated  equal_weight  mvo_ridge_factor  mvo_ridge_plugin
window                                                                                                            
excl_2020_2021                    0.521                    0.525         0.786             0.581             0.592
excl_covid_crash                  0.516                    0.518         0.844             0.580             0.589
first_half_2019_2022              0.660                    0.651         0.775             0.612             0.602
full                              0.611                    0.609         0.865             0.635             0.631
second_half_2023_2026             0.552                    0.560         1.064             0.670             0.670
```

## Interpretation and limits

- v3 is a **development suite on the v1 test path**; no result here is a fresh confirmatory claim.
- PSR/DSR are computed from seed-averaged returns with trial count equal to the declared 20-strategy v3 family; they are descriptive, not a substitute for a holdout.
- Factor covariance uses top-k spectral systematic risk plus diagonal residual; it is a statistical factor model, not a fundamental risk model.
- Weighted CQR and online ACI are shift-aware diagnostics; online ACI uses only past realized residuals at each decision date, but has no finite-sample guarantee under arbitrary shift.
- Coverage remains for projected realized-return residuals, not conditional means or full 50-d parameters.
- Costs are linear and weights are fixed between rebalances; no market impact/capacity model is included.

## Files
`results.json`, `environment.json`, `manifest.json`, `performance_by_seed.csv`, `performance_summary.csv`, `performance_seed_averaged.csv`, `multiple_testing.csv`, `bootstrap_holm.csv`, `cost_sensitivity.csv`, `subperiod_robustness.csv`, `monthly_returns_*.csv`, `weights.npz`.

