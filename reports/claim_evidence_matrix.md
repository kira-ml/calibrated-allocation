# Claim–Evidence Matrix (final)

Each row maps a material claim to its artifact, label, verdict status, size/uncertainty, and the limitation that governs interpretation. Claim labels: observed, derived, inferred, assumed.

| ID | Claim | Label | Evidence / location | Status | Effect size and uncertainty | Key limitation / independence |
|---|---|---|---|---|---|---|
| C1 | DFL-adaptive (conformal) vs plug-in MVO: net Sharpe difference | Observed | `bootstrap.dfl_adaptive_vs_plugin` | Inconclusive | ΔSharpe -0.014; 95% CI [-0.221, 0.167]; P(Δ>0) 0.453; Δann excess 0.09% | Paired block bootstrap; single survivor universe/path |
| C2 | DFL deterministic vs plug-in MVO: net Sharpe difference | Observed | `bootstrap.dfl_deterministic_vs_plugin` | Supported | ΔSharpe 0.020; 95% CI [0.005, 0.037]; P(Δ>0) 0.994 | Same as C1 |
| C2b | DFL deterministic vs 1/N (post-hoc): is the small edge economically dominant? | Observed (post-hoc) | `extra_bootstrap.dfl_det_vs_equal_weight` | Not dominant | Delta Sharpe -0.224; CI [-0.596, 0.085]; P(Delta>0) 0.087; Delta ann excess -6.12% | Point estimate favors 1/N; CI includes zero; 1/N Sharpe 0.865 vs DFL-det 0.642 |
| C3 | Plug-in MVO forecast-realized optimism gap (empirical optimizer's-curse proxy) | Observed | `optimism.mvo_plugin` | Inconclusive (confounded) | Predicted gain -0.20%/yr; realized -6.39%/yr; gap 6.19%/yr; t 1.724 | Predicted gain is negative: early-stopped MSE forecasts are near zero, so the gap reflects a risk tilt losing to the 2019–2026 mega-cap rally, not clean selection bias. The clean curse evidence is exploratory C9/C10. |
| C4 | Adaptive conformal radius covers projected factor error at ~90% nominal | Observed (test) + Derived (finite-sample under exchangeability) | `conformal.coverage.dfl_adaptive_factor` | Supported | Test coverage 0.968 (n=94); mean score 1.997; mean radius 3.718 | Exchangeability violated by regime shift; marginal not conditional |
| C5 | Factor-projected radius does NOT cover the full 50-d parameter | Observed | `conformal.coverage.dfl_adaptive_full_score_under_factor_radius` | Supported limitation | Full-space coverage under factor radius 0.000; mean full score 7.335 vs radius 3.718 | Full-space baseline covers its own score at 0.957 |
| C6 | Full-dimensional conformal robust MVO does NOT collapse to 1/N; it stays diversified and slightly beats plug-in | Observed | `performance.mvo_robust_full_fixed`, `bootstrap.robust_full_vs_plugin` | Not supported as collapse | Sharpe 0.671; turnover 0.095; effective N 14.4; vs plugin Delta Sharpe 0.049 CI [-0.094, 0.179] | Full radius quantile 10.240; 1/N effective N=50.0; still below 1/N (0.865) |
| C7 | DFL-adaptive reduces absolute weight instability to forecast noise vs plug-in MVO | Observed | `instability.*`, `instability_local.json` | Supported (absolute), not selective | Noise one-way instability: plugin 0.1654, DFL-adaptive 0.1171, DFL-det 0.1642; at 0.1xRMSE: plugin 0.162, adaptive 0.0755. Noise/signal ratio: plugin 7.85, adaptive 23.5 | Robust penalty also cuts signal sensitivity (0.005 vs 0.021), so stability is not noise-selective; sigma = 0.2xRMSE |
| C8 | Out-of-sample forecast skill (descriptive control) | Observed | `forecast_quality` | Descriptive | MSE test R² 0.0004, rank IC 0.0283; DFL-det R² 0.0001, IC 0.0225; DFL-ad R² 0.0004, IC 0.0308 | Cross-sectional monthly signal is small |
| C9 | Overfit 400-epoch MSE plug-in has a large optimism gap; realized gain is ~0.5% of claimed | Observed (exploratory) | `overfit_diagnostic.json` | Exploratory | Overfit plug-in Sharpe 0.773 (< 1/N 0.865), predicted gain 17.29%/yr, realized 0.09%/yr, gap 17.20%/yr; best lambda 1.25 Sharpe 0.818; ridge plug-in Sharpe 0.661 | Post-hoc test-set diagnostic, not confirmatory; shrinkage curve is non-monotonic (lambda=0 Sharpe 0.555), so it illustrates the curse rather than a clean shrinkage optimum |
| C10 | Synthetic DGP at ρ=0.005: share of plug-in claimed gain that is illusory | Derived (assumed DGP) | `curse_synthetic.json` | Illustrative | 99.3% of claimed gain illusory; curse share of oracle gain 74.4%; best λ=0.0 | Assumption-calibrated Gaussian DGP, not an estimate of real-world effect |

## Subperiod robustness (post-hoc, descriptive)

| Window | N | DFL-adaptive Sharpe | Plug-in Sharpe | ΔSharpe |
|---|---:|---:|---:|---:|
| full | 94 | 0.608 | 0.622 | -0.014 |
| excl_2020_2021 | 70 | 0.520 | 0.617 | -0.097 |
| excl_covid_crash | 83 | 0.515 | 0.580 | -0.065 |
| first_half_2019_2022 | 48 | 0.655 | 0.592 | 0.063 |
| second_half_2023_2026 | 46 | 0.552 | 0.672 | -0.120 |
