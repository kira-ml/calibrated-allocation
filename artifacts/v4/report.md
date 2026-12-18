# Calibrated Allocation v4 - Sector & Capacity Implementation Report

**Label:** exploratory implementation-overlay analysis on the verified saved v3 policies and the same frozen 2019-2026 test path. No model retraining; not a fresh confirmatory claim. The v1 confirmatory verdict remains REJECT for adoption.

- **Seeds:** 20261217, 20261218, 20261219
- **Strategies:** 20
- **Test months:** 94 (2019-01-31 to 2026-10-31)
- **Runtime:** 453.1 s
- **Source commit at run:** `f67a509f9a0ee2a6edb64587cfeb3f425a7447bb` (manifest dirty flag: False; dirty paths are listed in manifest.json)
- **Generated:** 2026-12-18T23:04:40.195874
- **Saved v3 manifest verified:** True (13 outputs hashed); sector map CSV read and checked against `config.SECTOR_BY_TICKER`

## Implementation model

- **Sector cap:** 25% per static GICS-like sector, enforced **post-trade at each rebalance**, not pathwise intra-month. Between rebalances, drift can push pre-trade exposure over the cap and it is corrected at the next rebalance. If pre-trade aggregate over-cap exposure exceeds the phase-in budget, aggregate excess is reduced by at most 14 percentage points per month, proportionally across breaching sectors, so minimum L1 turnover for compliance is 2 x reduction <= 0.28, inside the 0.30 L1 turnover cap. When initial excess is at most the budget, bounds collapse to the 25% cap.
- **Reference AUM and impact:** $1.0bn reference AUM; per-asset temporary-impact proxy in monthly percent `0.5 * eta * sigma_i * (AUM / ADV_i) * dw_i^2`, with `eta=0.10` (an **uncalibrated** modeling coefficient), `sigma_i = sqrt(diag(Ledoit-Wolf cov))` in monthly percent, and ADV equal to the trailing 63-trading-day median adjusted-close-times-reported-volume dollar volume. This is a convex quadratic proxy, not the full Almgren-Chriss optimal-execution model; an eta sensitivity grid is reported below.
- **Overlay QP:** tracks the saved v3 target with quadratic tracking weight `100.0` (chosen before the full run after a single-seed smoke diagnostic found weight 10 allowed weak tracking; disclosed development-stage choice), prices 10 bps linear trading cost and temporary impact, and enforces full investment, 0-10% position bounds, the 0.30 L1 turnover cap, and phase-in sector bounds. Costs/returns are monthly percent. The overlay is therefore a new combined constraint/cost-aware QP policy, not a pure projection of base targets.
- **Overlay solves:** 5760; phase/cap bound binding on 82.3% of test strategy-months (94 months x strategies x seeds); maximum L1 turnover 0.3000 (cap 0.30); turnover-cap violations: 0. Post-trade test-sector breach frequency: 0.0000. Pre-trade drift breach frequency across strategies: 0.548; largest pre-trade sector exposure observed: 0.308.
- **Sector labels:** static coarse GICS-like map loaded from `data/sector_map.csv`; not a point-in-time GICS history.

## Feasibility of a hard 25% cap under the v3 turnover cap

Base columns are computed on the saved v3 test-month weights before the overlay. `min L1 comply` is the lower bound `2 * sum_k max(0, sector_k - cap)` ignoring box limits (box constraints can only raise it); if it exceeds 0.30, no portfolio can satisfy the sector cap in that month without violating turnover. This motivates the phase-in design.

| Strategy | Base breach freq | Base avg max sector | Median min L1 comply | Max min L1 comply | Frac min L1 > 0.30 |
|---|---|---|---|---|---|
| dfl_adaptive_calibrated | 1.000 | 0.383 | 0.307 | 0.600 | 0.560 |
| dfl_adaptive_weighted | 1.000 | 0.383 | 0.307 | 0.600 | 0.557 |
| dfl_adaptive_aci | 1.000 | 0.384 | 0.310 | 0.600 | 0.557 |
| dfl_adaptive_mondrian | 1.000 | 0.383 | 0.306 | 0.600 | 0.550 |
| minvar_rmt | 1.000 | 0.387 | 0.324 | 0.488 | 0.543 |
| mvo_robust_factor_fixed | 1.000 | 0.384 | 0.305 | 0.597 | 0.528 |
| dfl_adaptive_raw | 1.000 | 0.383 | 0.300 | 0.593 | 0.507 |
| minvar_lw_nonlinear | 1.000 | 0.361 | 0.282 | 0.524 | 0.447 |
| minvar_factor | 1.000 | 0.375 | 0.286 | 0.533 | 0.426 |
| minvar_lw_linear | 1.000 | 0.354 | 0.251 | 0.505 | 0.394 |
| michaud | 0.989 | 0.366 | 0.206 | 0.621 | 0.362 |
| dfl_deterministic | 0.972 | 0.342 | 0.228 | 0.445 | 0.309 |
| black_litterman | 0.975 | 0.340 | 0.227 | 0.449 | 0.301 |
| mvo_plugin | 0.965 | 0.337 | 0.220 | 0.426 | 0.280 |
| mvo_robust_full_fixed | 1.000 | 0.332 | 0.183 | 0.485 | 0.170 |
| mvo_ridge_factor | 0.660 | 0.297 | 0.082 | 0.526 | 0.096 |
| mvo_ridge_plugin | 0.660 | 0.296 | 0.084 | 0.481 | 0.085 |
| hrp | 0.436 | 0.244 | 0.000 | 0.145 | 0.000 |
| herc | 0.000 | 0.209 | 0.000 | 0.000 | 0.000 |
| equal_weight | 0.000 | 0.220 | 0.000 | 0.000 | 0.000 |

## Performance (seed-averaged series)

**Central value** is the annualized net Sharpe of the **seed-averaged monthly net return series**; the parenthetical value is the standard deviation of **per-seed Sharpes** (these are related but not identical statistics; see `performance_seed_averaged.csv` vs `performance_summary.csv`). `Base + impact` prices impact at $1.0bn on fixed v3 weights; `Overlay` is the combined sector/cost/impact-aware QP policy at the same reference AUM.

| Strategy | Base linear | Base + impact @ ref | Overlay @ ref |
|---|---|---|---|
| equal_weight | 0.865 (0.000) | 0.865 (0.000) | 0.874 (0.000) |
| michaud | 0.861 (0.000) | 0.859 (0.000) | 0.872 (0.000) |
| herc | 0.816 (0.000) | 0.815 (0.000) | 0.822 (0.000) |
| hrp | 0.763 (0.000) | 0.762 (0.000) | 0.779 (0.000) |
| mvo_robust_full_fixed | 0.670 (0.000) | 0.669 (0.000) | 0.756 (0.001) |
| dfl_deterministic | 0.620 (0.023) | 0.619 (0.023) | 0.698 (0.029) |
| dfl_adaptive_calibrated | 0.609 (0.003) | 0.605 (0.003) | 0.693 (0.003) |
| dfl_adaptive_weighted | 0.609 (0.003) | 0.605 (0.003) | 0.693 (0.003) |
| dfl_adaptive_aci | 0.611 (0.002) | 0.607 (0.002) | 0.693 (0.001) |
| dfl_adaptive_mondrian | 0.608 (0.004) | 0.604 (0.004) | 0.691 (0.003) |
| mvo_plugin | 0.607 (0.018) | 0.606 (0.018) | 0.691 (0.030) |
| mvo_robust_factor_fixed | 0.607 (0.005) | 0.602 (0.005) | 0.691 (0.005) |
| minvar_factor | 0.620 (0.000) | 0.620 (0.000) | 0.689 (0.000) |
| dfl_adaptive_raw | 0.602 (0.007) | 0.599 (0.007) | 0.688 (0.006) |
| black_litterman | 0.599 (0.009) | 0.598 (0.009) | 0.685 (0.007) |
| mvo_ridge_plugin | 0.631 (0.000) | 0.624 (0.000) | 0.684 (0.000) |
| mvo_ridge_factor | 0.635 (0.000) | 0.627 (0.000) | 0.681 (0.000) |
| minvar_rmt | 0.584 (0.000) | 0.584 (0.000) | 0.674 (0.000) |
| minvar_lw_nonlinear | 0.550 (0.000) | 0.550 (0.000) | 0.650 (0.000) |
| minvar_lw_linear | 0.555 (0.000) | 0.554 (0.000) | 0.649 (0.000) |

### Overlay risk and cost detail

| Strategy | Sharpe | Geom ret %/yr | Vol %/yr | Max DD % | One-way turnover | Impact drag %/yr |
|---|---|---|---|---|---|---|
| equal_weight | 0.874 | 17.56 | 17.19 | -22.20 | 0.015 | 0.00 |
| michaud | 0.872 | 17.94 | 17.74 | -25.05 | 0.121 | 0.02 |
| herc | 0.822 | 15.17 | 15.39 | -19.69 | 0.108 | 0.01 |
| hrp | 0.779 | 13.73 | 14.43 | -18.95 | 0.097 | 0.01 |
| mvo_robust_full_fixed | 0.756 | 12.95 | 13.86 | -19.16 | 0.087 | 0.02 |
| dfl_deterministic | 0.698 | 12.16 | 14.03 | -18.68 | 0.036 | 0.01 |
| dfl_adaptive_calibrated | 0.693 | 12.28 | 14.35 | -21.66 | 0.105 | 0.05 |
| dfl_adaptive_weighted | 0.693 | 12.28 | 14.35 | -21.66 | 0.105 | 0.05 |
| dfl_adaptive_aci | 0.693 | 12.29 | 14.37 | -21.77 | 0.108 | 0.05 |
| dfl_adaptive_mondrian | 0.691 | 12.26 | 14.35 | -21.71 | 0.105 | 0.05 |
| mvo_plugin | 0.691 | 12.04 | 14.01 | -18.68 | 0.036 | 0.01 |
| mvo_robust_factor_fixed | 0.691 | 12.25 | 14.35 | -21.91 | 0.107 | 0.05 |
| minvar_factor | 0.689 | 11.95 | 13.92 | -19.27 | 0.032 | 0.01 |
| dfl_adaptive_raw | 0.688 | 12.20 | 14.36 | -21.80 | 0.100 | 0.04 |
| black_litterman | 0.685 | 11.90 | 13.95 | -18.70 | 0.032 | 0.01 |
| mvo_ridge_plugin | 0.684 | 13.31 | 16.33 | -20.23 | 0.145 | 0.10 |
| mvo_ridge_factor | 0.681 | 13.12 | 16.12 | -20.66 | 0.145 | 0.10 |
| minvar_rmt | 0.674 | 11.92 | 14.27 | -20.32 | 0.030 | 0.00 |
| minvar_lw_nonlinear | 0.650 | 11.33 | 13.88 | -19.60 | 0.030 | 0.01 |
| minvar_lw_linear | 0.649 | 11.34 | 13.93 | -19.52 | 0.029 | 0.00 |

## Sector concentration and tracking

| Strategy | Base avg max sector | Overlay post-trade avg max sector | Base breach freq | Overlay post-trade breach freq | Phase/cap bound bind freq | Mean L1 vs base target |
|---|---|---|---|---|---|---|
| mvo_robust_full_fixed | 0.332 | 0.250 | 1.000 | 0.000 | 0.989 | 0.208 |
| minvar_factor | 0.375 | 0.250 | 1.000 | 0.000 | 1.000 | 0.315 |
| dfl_adaptive_calibrated | 0.383 | 0.250 | 1.000 | 0.000 | 1.000 | 0.333 |
| dfl_adaptive_mondrian | 0.383 | 0.250 | 1.000 | 0.000 | 1.000 | 0.333 |
| dfl_adaptive_raw | 0.383 | 0.250 | 1.000 | 0.000 | 1.000 | 0.329 |
| dfl_adaptive_weighted | 0.383 | 0.250 | 1.000 | 0.000 | 1.000 | 0.333 |
| mvo_robust_factor_fixed | 0.384 | 0.250 | 1.000 | 0.000 | 1.000 | 0.336 |
| minvar_rmt | 0.387 | 0.250 | 1.000 | 0.000 | 1.000 | 0.322 |
| minvar_lw_nonlinear | 0.361 | 0.250 | 1.000 | 0.000 | 1.000 | 0.303 |
| minvar_lw_linear | 0.354 | 0.250 | 1.000 | 0.000 | 1.000 | 0.278 |
| dfl_adaptive_aci | 0.384 | 0.250 | 1.000 | 0.000 | 1.000 | 0.335 |
| michaud | 0.366 | 0.250 | 0.989 | 0.000 | 0.989 | 0.240 |
| black_litterman | 0.340 | 0.249 | 0.975 | 0.000 | 0.972 | 0.238 |
| dfl_deterministic | 0.342 | 0.249 | 0.972 | 0.000 | 0.961 | 0.242 |
| mvo_plugin | 0.337 | 0.249 | 0.965 | 0.000 | 0.947 | 0.231 |
| mvo_ridge_factor | 0.297 | 0.239 | 0.660 | 0.000 | 0.606 | 0.147 |
| mvo_ridge_plugin | 0.296 | 0.240 | 0.660 | 0.000 | 0.596 | 0.145 |
| hrp | 0.244 | 0.234 | 0.436 | 0.000 | 0.404 | 0.056 |
| herc | 0.209 | 0.208 | 0.000 | 0.000 | 0.000 | 0.046 |
| equal_weight | 0.220 | 0.221 | 0.000 | 0.000 | 0.000 | 0.038 |

### Pre-trade drift exposure before rebalancing

The 25% cap is enforced post-trade at each rebalance. Strong sector moves during the month can push pre-trade exposure above 25%; these are measured from saved `prev__` weights at rebalance dates.

| Strategy | Pre-trade avg max sector | Pre-trade max sector | Pre-trade >25% freq |
|---|---|---|---|
| minvar_lw_nonlinear | 0.253 | 0.267 | 0.713 |
| minvar_lw_linear | 0.253 | 0.267 | 0.713 |
| minvar_factor | 0.253 | 0.268 | 0.691 |
| mvo_robust_full_fixed | 0.253 | 0.267 | 0.684 |
| dfl_adaptive_mondrian | 0.252 | 0.274 | 0.667 |
| mvo_robust_factor_fixed | 0.252 | 0.274 | 0.663 |
| dfl_adaptive_calibrated | 0.252 | 0.274 | 0.660 |
| dfl_adaptive_weighted | 0.252 | 0.274 | 0.660 |
| minvar_rmt | 0.253 | 0.269 | 0.660 |
| dfl_adaptive_aci | 0.252 | 0.274 | 0.660 |
| dfl_adaptive_raw | 0.252 | 0.274 | 0.656 |
| black_litterman | 0.252 | 0.267 | 0.649 |
| dfl_deterministic | 0.251 | 0.265 | 0.649 |
| michaud | 0.255 | 0.308 | 0.638 |
| mvo_plugin | 0.252 | 0.266 | 0.631 |
| mvo_ridge_factor | 0.240 | 0.267 | 0.383 |
| mvo_ridge_plugin | 0.240 | 0.268 | 0.351 |
| hrp | 0.234 | 0.264 | 0.202 |
| equal_weight | 0.223 | 0.268 | 0.021 |
| herc | 0.208 | 0.245 | 0.000 |

Mean test-month post-trade breach frequency across strategies: 0.000 (base 0.833). Mean pre-trade drift breach frequency: 0.548; largest pre-trade sector exposure 0.308. In this run the largest pre-trade excess was below the 14pp monthly phase-in budget, so bounds equaled the 25% cap and post-trade compliance held; larger breaches would phase over multiple rebalances by design.

## Paired moving-block bootstrap (overlay minus capacity-priced base)

Seed-averaged monthly net return differences, moving-block bootstrap (block 6 months). The intervals are descriptive percentiles conditional on the 3 saved model seeds and one historical path; `p raw` is a two-sided percentile-tail summary, not a null-centred formal test, and `p Holm` adjusts within the 20-strategy contrast family (strategies are correlated, so this is conservative and descriptive).

| Strategy | Delta Sharpe | 95% CI | P(>0) | p raw | p Holm |
|---|---|---|---|---|---|
| equal_weight | 0.009 | [-0.001, 0.020] | 0.965 | 0.0710 | 1.0000 |
| minvar_lw_linear | 0.095 | [-0.006, 0.232] | 0.963 | 0.0740 | 1.0000 |
| minvar_lw_nonlinear | 0.100 | [-0.011, 0.249] | 0.958 | 0.0840 | 1.0000 |
| minvar_rmt | 0.090 | [-0.032, 0.257] | 0.921 | 0.1580 | 1.0000 |
| hrp | 0.017 | [0.002, 0.038] | 0.994 | 0.0130 | 0.2600 |
| herc | 0.007 | [-0.001, 0.018] | 0.949 | 0.1020 | 1.0000 |
| black_litterman | 0.086 | [0.001, 0.208] | 0.977 | 0.0470 | 0.8930 |
| michaud | 0.012 | [-0.153, 0.163] | 0.599 | 0.8030 | 1.0000 |
| mvo_plugin | 0.085 | [0.000, 0.201] | 0.976 | 0.0490 | 0.8930 |
| mvo_robust_full_fixed | 0.087 | [-0.001, 0.202] | 0.974 | 0.0530 | 0.9010 |
| mvo_robust_factor_fixed | 0.089 | [-0.044, 0.262] | 0.902 | 0.1960 | 1.0000 |
| dfl_deterministic | 0.079 | [-0.007, 0.197] | 0.961 | 0.0790 | 1.0000 |
| dfl_adaptive_raw | 0.089 | [-0.036, 0.256] | 0.912 | 0.1750 | 1.0000 |
| dfl_adaptive_calibrated | 0.088 | [-0.041, 0.259] | 0.905 | 0.1900 | 1.0000 |
| mvo_ridge_plugin | 0.060 | [-0.009, 0.148] | 0.955 | 0.0910 | 1.0000 |
| dfl_adaptive_mondrian | 0.087 | [-0.041, 0.258] | 0.903 | 0.1930 | 1.0000 |
| minvar_factor | 0.069 | [-0.052, 0.223] | 0.865 | 0.2710 | 1.0000 |
| mvo_ridge_factor | 0.054 | [-0.006, 0.133] | 0.954 | 0.0930 | 1.0000 |
| dfl_adaptive_weighted | 0.088 | [-0.041, 0.259] | 0.905 | 0.1900 | 1.0000 |
| dfl_adaptive_aci | 0.086 | [-0.047, 0.259] | 0.896 | 0.2070 | 1.0000 |

The base-impact-versus-base-linear contrast is deterministic cost accounting on the same trades, so its bootstrap tail probability is mechanically near zero; those rows are kept in `overlay_delta.csv` for accounting but are not inferential p-values.

## Impact-parameter sensitivity and capacity curves

`eta=0.10` is an **uncalibrated** modeling assumption. Because the impact cost is exactly linear in `eta`, the grid below shows how the capacity reading depends on it; all rows re-price fixed weights and do not re-optimize the overlay.

### Maximum annualized impact drag across strategies (% of NAV)

| Path | AUM | eta=0.1 | eta=0.5 | eta=1 | eta=2.5 |
|---|---|---|---|---|---|
| base | $1.0bn | 0.13 | 0.64 | 1.28 | 3.19 |
| base | $10.0bn | 1.28 | 6.38 | 12.76 | 31.89 |
| overlay | $1.0bn | 0.10 | 0.51 | 1.02 | 2.55 |
| overlay | $10.0bn | 1.02 | 5.09 | 10.18 | 25.45 |

### Most impact-sensitive strategy: ridge + factor covariance (Base weights) Sharpe

| AUM | eta=0.1 | eta=0.5 | eta=1 | eta=2.5 |
|---|---|---|---|---|
| $1.0bn | 0.627 | 0.595 | 0.555 | 0.435 |
| $10.0bn | 0.555 | 0.235 | -0.166 | -1.335 |

### Most impact-sensitive strategy: ridge + factor covariance (Overlay weights) Sharpe

| AUM | eta=0.1 | eta=0.5 | eta=1 | eta=2.5 |
|---|---|---|---|---|
| $1.0bn | 0.681 | 0.656 | 0.624 | 0.530 |
| $10.0bn | 0.624 | 0.372 | 0.056 | -0.884 |

### Fixed reference-eta capacity curves (mean Sharpe across seeds)

Only key strategies are shown; all 20 strategies and both paths are in `capacity_summary.csv`.

**Base v3 weights, impact re-priced**

| Strategy | $0.1bn | $0.5bn | $1.0bn | $2.5bn | $5.0bn | $10.0bn |
|---|---|---|---|---|---|---|
| equal_weight | 0.865 | 0.865 | 0.865 | 0.865 | 0.865 | 0.865 |
| michaud | 0.861 | 0.860 | 0.859 | 0.857 | 0.853 | 0.845 |
| mvo_plugin | 0.603 | 0.603 | 0.603 | 0.602 | 0.600 | 0.597 |
| mvo_ridge_factor | 0.634 | 0.631 | 0.627 | 0.615 | 0.595 | 0.555 |
| dfl_adaptive_calibrated | 0.609 | 0.607 | 0.605 | 0.599 | 0.588 | 0.567 |
| dfl_adaptive_aci | 0.611 | 0.609 | 0.607 | 0.600 | 0.589 | 0.567 |

**Overlay weights optimized at reference AUM, impact re-priced**

| Strategy | $0.1bn | $0.5bn | $1.0bn | $2.5bn | $5.0bn | $10.0bn |
|---|---|---|---|---|---|---|
| equal_weight | 0.874 | 0.874 | 0.874 | 0.874 | 0.874 | 0.874 |
| michaud | 0.873 | 0.872 | 0.872 | 0.870 | 0.867 | 0.860 |
| mvo_plugin | 0.689 | 0.689 | 0.689 | 0.688 | 0.687 | 0.684 |
| mvo_ridge_factor | 0.686 | 0.684 | 0.681 | 0.671 | 0.656 | 0.624 |
| dfl_adaptive_calibrated | 0.696 | 0.695 | 0.693 | 0.688 | 0.680 | 0.664 |
| dfl_adaptive_aci | 0.696 | 0.694 | 0.693 | 0.688 | 0.679 | 0.663 |

## Interpretation and limits

- This is an implementation overlay on fixed v3 target policies under an exploratory analysis, not retrained DFL under constraints.
- **Attribution is not identified.** The overlay QP is a new combined policy: sector bounds plus cost/impact-aware damped tracking. Even strategies whose sector cap never binds (1/N, HERC) change slightly because the cost-aware tracking term alters turnover; concentrated strategies also reallocate materially. The reported Sharpe differences therefore mix sector-cap reallocation, damped rebalancing/cost savings, and impact savings; they are not a pure sector-cap effect, and a pure-projection or cap-disabled decomposition was not run. Tracking weight 100 was raised from 10 after a single-seed smoke diagnostic of tracking error; that development-stage choice is disclosed.
- **The 25% cap is a rebalance-date post-trade constraint, not pathwise intra-month compliance.** Drift between rebalances pushes pre-trade exposure above 25% in a substantial fraction of test months (see table). Larger breaches than the 14pp monthly phase-in budget would require multiple rebalances to reach compliance.
- **Impact magnitude is assumption-dependent.** `eta=0.10` is uncalibrated; at `eta=1` the maximum $1bn drag is about 1.28%/yr and the $10bn drag is about 12.8%/yr on base weights, materially changing the capacity conclusion. The quadratic temporary-impact proxy omits permanent/nonlinear impact, intraday execution, taxes, borrow/short, and uses adjusted-close-times-volume ADV rather than consolidated tape. Capacity curves re-price fixed weights and are not adaptive re-optimizations at each AUM.
- **Inference is descriptive.** Bootstrap intervals have 94 months, 3 model seeds, one survivorship-biased historical path, correlated strategies, and percentile-tail p-values that are not null-centred; Holm adjustments are descriptive. The v1 REJECT verdict remains controlling.

## Files
`results.json`, `environment.json`, `manifest.json`, `report.md`, `performance_by_seed.csv`, `performance_summary.csv`, `performance_seed_averaged.csv`, `overlay_delta.csv`, `sector_exposure.csv`, `sector_exposure_by_seed.csv`, `capacity_curves.csv`, `capacity_summary.csv`, `impact_sensitivity.csv`, `impact_sensitivity_by_seed.csv`, `monthly_returns_overlay.csv`, `overlay_weights.npz`.

