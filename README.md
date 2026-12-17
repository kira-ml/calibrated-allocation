# Calibrated Allocation

**Decision-Focused Learning with Differentiable Optimization: Killing the Optimizer's Curse**

This repository contains a reproducible research pipeline asking whether training a return
forecaster through a differentiable, cost-aware convex portfolio layer improves
out-of-sample net portfolios relative to training the forecaster on MSE and optimizing
separately.

> **Headline result (pre-registered test, 94 months, 2019-01 to 2026-10):** the adaptive
> conformal DFL layer did **not** beat plug-in MVO (Sharpe 0.608 vs 0.622; ΔSharpe
> −0.014, 95% CI [−0.221, +0.167]). Deterministic DFL had a tiny edge over plug-in
> (0.642 vs 0.622; ΔSharpe +0.020, CI [+0.005, +0.037]) but both were dominated by 1/N
> (0.865), Michaud (0.861), HERC (0.816), and HRP (0.763). Conformal factor coverage was
> 96.8% but the learned radius was effectively constant and full-space coverage under the
> factor radius was 0%. **Decision: do not adopt on this evidence.** See
> `reports/research_brief.md` for the calibrated claim, counter-evidence, and reversal
> conditions. Absolute performance is inflated by survivorship bias and must not be read
> as an investable return.

## What is built

```text
asset features X_t (11) ──► ForecastNet ──► μ̂_t ──────────────┐
market state z_t (7) ─────► ScaleNet ─────► r_raw(z_t) ──┐    │
                                                          ▼    ▼
past daily returns ──► Ledoit–Wolf Σ_t ──► factor projection P_k Σ_t^{1/2}
                                                          │
                                                          ▼
        w_t = argmax  μ̂_t'w − (γ/2) w'Σ_t w − κ||w−w_{t−1}||_1 − r_t ||P_k Σ_t^{1/2} w||_2
              s.t. 1'w = 1, 0 ≤ w ≤ 0.10, ||w−w_{t−1}||_1 ≤ 0.30
                                                          │
                     implicit KKT differentiation ◄───────┘
                                                          │
        DFL loss = −realized net utility + λ·pinball(projected Mahalanobis residual − r_t)
```

- **Differentiable layer:** CVXPYlayers wraps the SOCP; gradients come from implicit
  differentiation of the KKT system, not from unrolling solver iterations. The L1
  turnover term is made smooth by auxiliary buy/sell variables.
- **Adaptive ambiguity:** the radius head is a small state-dependent network; the shape is
  a top-5 factor projection of the Ledoit–Wolf covariance. Split conformal calibration on
  2016–2018 sets the final radius with the finite-sample `(n+1)` correction. Full-space
  coverage under the factor radius is reported separately and is **not** claimed.
- **Training loss:** MSE for the plug-in baseline (early-stopped on the last 24 months of
  the training window); realized net utility through the layer for DFL deterministic and
  DFL adaptive. No test-set tuning.
- **Common turnover cap (not ex-post matched):** every strategy faces the same 0.30 L1
  turnover cap and pays 10 bps per unit traded; MVO-type strategies include the cost in the
  objective, tracking baselines are projected onto the constraints. Realized one-way
  turnover still differs (0.025–0.148).
- **Baselines:** 1/N; minimum variance with Ledoit–Wolf linear, Ledoit–Wolf analytical
  nonlinear, and RMT/Marchenko–Pastur-cleaned covariance; HRP; HERC; Black–Litterman;
  Michaud resampling (20 draws); plug-in MVO; fixed robust MVO with full and factor conformal sets.

## Data and splits

- **Universe:** 50 liquid US large caps with complete Yahoo Finance adjusted-price history
  from 2002 to November 2026, selected by 2003–2004 median dollar volume. The fixed
  universe is **survivorship-biased**; all absolute metrics are upward-biased and relative
  comparisons assume the bias is a common shock.
- **Target:** next-month cross-sectionally demeaned total return, percent.
- **Splits:** train 2005-01 to 2015-12 (132 months); conformal calibration 2016-01 to
  2018-12 (36 months); test 2019-01 to 2026-10 (94 months). Two pre-test warm-up months
  (2018-11 and 2018-12) establish drifted pre-trade weights `w_prev`.

## Reproduce

```powershell
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py          # optional; cached raw data are committed
python scripts/run_experiment.py         # pre-registered run (CPU; ~15-25 min), writes artifacts
python scripts/make_tables.py            # reports/generated_tables.md
python scripts/robustness.py             # post-hoc subperiod Sharpes
python scripts/overfit_diagnostic.py     # exploratory 400-epoch MSE + ridge diagnostics
python scripts/curse_synthetic.py        # assumption-calibrated optimizer's-curse DGP
python scripts/instability_local.py      # post-hoc local noise sensitivity
pytest
```

## Repository layout

```text
src/calibrated_allocation/   data, covariance, portfolio layer, models, conformal, metrics
scripts/                     run_experiment, download_data, curse_synthetic, make_tables
data/raw/                    cached Yahoo Finance prices, volume, risk-free yield
data/processed/              point-in-time panel cache
artifacts/                   results.json, performance.csv, weights.npz, figures
reports/                     research contract, brief, ledger, source log, red-team memo
tests/                       leakage, solver, conformal, baselines, and metrics tests
WORKLOG.md                   running state and next action
DECISIONS.md                 material decisions and reversals
```

## Key references

- Michaud (1989), *Financial Analysts Journal* 45(1), 31–42, on error maximization.
- Donti, Amos & Kolter (2017), task-based end-to-end learning; Amos & Kolter (2017), OptNet;
  Agrawal et al. (2019), differentiable convex optimization layers.
- Ledoit & Wolf (2004, 2020), linear and analytical nonlinear covariance shrinkage.
- López de Prado (2016), HRP; Raffinot (2018), HERC; Black & Litterman (1992).
- Romano, Patterson & Candès (2019), conformalized quantile regression.
- Full metadata and verification status: `reports/source_log.md`.

## Tests

`pytest` covers the convex constraints, differentiable-layer gradient and CVXPY agreement,
point-in-time feature/covariance invariance to future prices, finite-sample conformal
coverage, covariance PSD, baseline identities, and metric identities.
