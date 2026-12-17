# Generated Result Tables

All figures are out-of-sample over 94 test months (2019-01 to 2026-10), net of 10 bps trading cost. The oracle uses look-ahead realized next-month returns.

## Performance

| Strategy | Sharpe | Ann. geo net % | Ann. vol % | Max DD % | CVaR 5% (%) | 1-way TO | Cost drag %/yr | Eff. N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| equal_weight | 0.865 | 17.42 | 17.24 | -22.45 | -9.73 | 0.028 | 0.07 | 50.0 |
| minvar_lw_linear | 0.555 | 9.72 | 13.52 | -18.45 | -6.63 | 0.025 | 0.06 | 14.7 |
| minvar_lw_nonlinear | 0.550 | 9.62 | 13.45 | -18.29 | -6.58 | 0.025 | 0.06 | 14.4 |
| minvar_rmt | 0.584 | 10.22 | 13.67 | -18.68 | -7.25 | 0.027 | 0.06 | 13.7 |
| hrp | 0.763 | 13.40 | 14.33 | -18.65 | -7.21 | 0.126 | 0.30 | 34.7 |
| herc | 0.816 | 15.07 | 15.40 | -19.56 | -8.21 | 0.135 | 0.32 | 42.4 |
| black_litterman | 0.605 | 10.53 | 13.68 | -17.82 | -6.62 | 0.025 | 0.06 | 15.6 |
| michaud | 0.861 | 18.63 | 18.87 | -29.65 | -9.64 | 0.148 | 0.35 | 20.7 |
| mvo_plugin | 0.622 | 10.82 | 13.74 | -17.79 | -6.49 | 0.028 | 0.07 | 15.6 |
| mvo_robust_full_fixed | 0.671 | 11.51 | 13.63 | -17.93 | -6.05 | 0.095 | 0.23 | 14.4 |
| mvo_robust_factor_fixed | 0.608 | 10.86 | 14.20 | -21.64 | -6.50 | 0.107 | 0.26 | 11.0 |
| dfl_deterministic | 0.642 | 11.12 | 13.74 | -17.34 | -6.41 | 0.028 | 0.07 | 15.4 |
| dfl_adaptive_raw | 0.608 | 10.86 | 14.21 | -21.56 | -6.54 | 0.105 | 0.25 | 11.0 |
| dfl_adaptive_calibrated | 0.608 | 10.86 | 14.19 | -21.55 | -6.53 | 0.107 | 0.26 | 11.0 |
| oracle_mu | 3.151 | 88.35 | 20.37 | -8.32 | -5.37 | 0.150 | — | — |

## Paired moving-block bootstrap (2000 resamples, block 6)

| Comparison | Δ Sharpe | 95% CI Sharpe | P(ΔSharpe>0) | Δ ann. excess % | 95% CI return | P(Δret>0) |
|---|---:|---|---:|---:|---|---:|
| dfl_adaptive_vs_plugin | -0.014 | [-0.221, 0.167] | 0.453 | 0.09 | [-2.37, 2.66] | 0.536 |
| dfl_deterministic_vs_plugin | 0.020 | [0.005, 0.037] | 0.994 | 0.27 | [0.07, 0.50] | 0.999 |
| dfl_adaptive_vs_deterministic | -0.033 | [-0.247, 0.151] | 0.385 | -0.18 | [-2.73, 2.43] | 0.462 |
| dfl_adaptive_vs_minvar_lw | 0.053 | [-0.146, 0.229] | 0.712 | 1.13 | [-1.23, 3.52] | 0.827 |
| dfl_adaptive_vs_hrp | -0.155 | [-0.432, 0.085] | 0.118 | -2.32 | [-5.83, 1.08] | 0.102 |
| dfl_adaptive_vs_black_litterman | 0.004 | [-0.216, 0.196] | 0.530 | 0.36 | [-2.10, 3.01] | 0.620 |
| dfl_adaptive_vs_equal_weight | -0.257 | [-0.690, 0.113] | 0.092 | -6.30 | [-12.70, -0.09] | 0.022 |
| plugin_vs_equal_weight | -0.243 | [-0.610, 0.057] | 0.061 | -6.39 | [-12.02, -1.25] | 0.005 |
| robust_full_vs_plugin | 0.049 | [-0.094, 0.179] | 0.771 | 0.61 | [-1.31, 2.36] | 0.744 |
| robust_factor_vs_plugin | -0.014 | [-0.223, 0.169] | 0.450 | 0.10 | [-2.39, 2.68] | 0.539 |
| dfl_adaptive_vs_robust_factor | 0.000 | [-0.004, 0.005] | 0.534 | -0.01 | [-0.08, 0.05] | 0.443 |

## Forecast quality

| Model | Split | R² vs zero | MSE | Mean rank IC | Rank IC IR (ann.) |
|---|---|---:|---:|---:|---:|
| mse | train | 0.0004 | 47.314 | 0.0236 | 0.374 |
| mse | calib | 0.0011 | 38.971 | 0.0161 | 0.232 |
| mse | test | 0.0004 | 63.127 | 0.0283 | 0.474 |
| dfl_deterministic | train | 0.0004 | 47.315 | 0.0341 | 0.530 |
| dfl_deterministic | calib | 0.0006 | 38.992 | 0.0136 | 0.202 |
| dfl_deterministic | test | 0.0001 | 63.143 | 0.0225 | 0.364 |
| dfl_adaptive | train | 0.0005 | 47.310 | 0.0300 | 0.487 |
| dfl_adaptive | calib | 0.0016 | 38.952 | 0.0385 | 0.595 |
| dfl_adaptive | test | 0.0004 | 63.125 | 0.0308 | 0.528 |

## Conformal coverage (test, nominal 90%)

| Object | Coverage | Mean score | Mean radius | N |
|---|---:|---:|---:|---:|
| dfl_adaptive_factor | 0.968 | 1.997 | 3.718 | 94 |
| dfl_adaptive_full_score_under_factor_radius | 0.000 | 7.335 | 3.718 | 94 |
| mvo_plugin_fixed_factor | 0.968 | 1.997 | 3.711 | 94 |
| mvo_plugin_fixed_full | 0.957 | 7.335 | 10.240 | 94 |

### DFL-adaptive factor coverage by test year

| Year | Coverage | N | Mean score | Mean radius |
|---|---:|---:|---:|---:|
| 2019 | 1.000 | 12 | 1.545 | 3.717 |
| 2020 | 0.917 | 12 | 2.005 | 3.720 |
| 2021 | 0.917 | 12 | 1.946 | 3.715 |
| 2022 | 1.000 | 12 | 2.257 | 3.725 |
| 2023 | 1.000 | 12 | 1.945 | 3.719 |
| 2024 | 1.000 | 12 | 1.535 | 3.715 |
| 2025 | 1.000 | 12 | 2.068 | 3.719 |
| 2026 | 0.900 | 10 | 2.813 | 3.715 |

### DFL-adaptive factor coverage by ex-ante vol regime

| Regime | Coverage | N | Mean score | Mean radius |
|---|---:|---:|---:|---:|
| high_vol | 0.958 | 24 | 2.083 | 3.724 |
| low_vol | 0.971 | 70 | 1.968 | 3.716 |

## Optimizer's curse: forecast-realized optimism gap

| Strategy | Predicted gain %/yr | Realized gain %/yr | Optimism gap %/yr | t-stat | Realized/predicted | % predicted unrealized |
|---|---:|---:|---:|---:|---:|---:|
| black_litterman | -0.30 | -6.67 | 6.37 | 1.813 | 22.320 | -2132.0 |
| mvo_plugin | -0.20 | -6.39 | 6.19 | 1.724 | 32.151 | -3115.1 |
| mvo_robust_full_fixed | -0.32 | -5.62 | 5.30 | 1.409 | 17.458 | -1645.8 |
| mvo_robust_factor_fixed | -0.35 | -6.10 | 5.75 | 1.419 | 17.263 | -1626.3 |
| dfl_deterministic | -0.08 | -6.12 | 6.03 | 1.652 | 72.298 | -7129.8 |
| dfl_adaptive_raw | -0.36 | -6.11 | 5.75 | 1.420 | 16.898 | -1589.8 |
| dfl_adaptive_calibrated | -0.36 | -6.11 | 5.75 | 1.420 | 16.893 | -1589.3 |

## Oracle-μ regret (per-month, same w_prev, look-ahead)

| Strategy | Mean regret %/mo | Ann. regret % | Median %/mo | P90 %/mo | Worst %/mo |
|---|---:|---:|---:|---:|---:|
| equal_weight | 4.364 | 52.37 | 4.026 | 6.608 | 15.125 |
| minvar_lw_linear | 4.165 | 49.98 | 3.816 | 6.502 | 16.186 |
| minvar_lw_nonlinear | 4.168 | 50.02 | 3.814 | 6.532 | 16.318 |
| minvar_rmt | 4.122 | 49.46 | 3.707 | 6.279 | 16.250 |
| hrp | 4.257 | 51.09 | 3.858 | 6.165 | 15.563 |
| herc | 4.313 | 51.75 | 3.968 | 6.165 | 15.304 |
| black_litterman | 4.155 | 49.86 | 3.771 | 6.483 | 16.223 |
| michaud | 4.341 | 52.09 | 4.074 | 6.411 | 13.205 |
| mvo_plugin | 4.135 | 49.61 | 3.791 | 6.446 | 16.265 |
| mvo_robust_full_fixed | 4.095 | 49.14 | 3.853 | 6.239 | 16.541 |
| mvo_robust_factor_fixed | 3.967 | 47.60 | 3.553 | 6.421 | 16.377 |
| dfl_deterministic | 4.114 | 49.36 | 3.782 | 6.456 | 16.244 |
| dfl_adaptive_raw | 3.966 | 47.59 | 3.500 | 6.426 | 16.365 |
| dfl_adaptive_calibrated | 3.965 | 47.59 | 3.538 | 6.419 | 16.373 |

## Weight instability under forecast noise

| Strategy | Noise 1-way instability | Median | +5% signal sensitivity | Noise/signal | Calibration RMSE % | Perturb sigma % |
|---|---:|---:|---:|---:|---:|---:|
| black_litterman | 0.1621 | 0.1561 | 0.0153 | 10.586 | 6.24 | 1.25 |
| mvo_plugin | 0.1654 | 0.1594 | 0.0211 | 7.848 | 6.24 | 1.25 |
| mvo_robust_full_fixed | 0.0763 | 0.0786 | 0.0018 | 43.257 | 6.24 | 1.25 |
| mvo_robust_factor_fixed | 0.1221 | 0.1232 | 0.0055 | 22.395 | 6.24 | 1.25 |
| dfl_deterministic | 0.1642 | 0.1583 | 0.0211 | 7.767 | 6.24 | 1.25 |
| dfl_adaptive_raw | 0.1293 | 0.1288 | 0.0056 | 23.280 | 6.24 | 1.25 |
| dfl_adaptive_calibrated | 0.1171 | 0.1167 | 0.0050 | 23.524 | 6.24 | 1.25 |
