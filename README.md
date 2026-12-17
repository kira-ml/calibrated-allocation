# Calibrated Allocation

**Decision-Focused Learning with Differentiable Optimization: Killing the Optimizer's Curse**

This repository studies whether training a return forecaster through a differentiable,
cost-aware convex portfolio layer improves out-of-sample net portfolios relative to
training the forecaster on MSE and optimizing separately.

## Core design

- **Universe:** 50 liquid US large-cap equities with complete adjusted-price history from
  2002 to November 2026, selected by 2003–2004 median dollar volume. The fixed universe is
  survivorship-biased; this is disclosed as a limitation.
- **Prediction target:** next-month cross-sectionally demeaned total return (percent).
- **Portfolio layer:** long-only, fully invested, 10% position cap, common 30% L1 turnover
  cap, 10 bps proportional trading cost, risk aversion 5. The layer solves an SOCP; the
  differentiable implementation uses CVXPYlayers (implicit KKT differentiation, not
  unrolled solver iterations).
- **Adaptive ambiguity:** a state-dependent radius head conditioned on market volatility,
  dispersion, correlation, effective breadth, and forecast dispersion. The ambiguity shape
  is a factor-projected covariance ellipsoid. The radius is calibrated with split conformal
  prediction at 90% nominal coverage.
- **Training objectives:** MSE for the plug-in forecaster; realized net utility through the
  optimization layer for decision-focused (DFL) models. An adaptive DFL variant adds a
  pinball loss on projected Mahalanobis residuals for radius calibration.
- **Splits:** train 2005-01 to 2015-12, calibration 2016-01 to 2018-12, test 2019-01 to
  2026-10. Hyperparameters are fixed before test evaluation.

## Baselines

1/N; minimum variance with Ledoit–Wolf linear shrinkage, Ledoit–Wolf nonlinear shrinkage,
and Marchenko–Pastur/RMT cleaning; HRP; HERC; Black–Litterman; Michaud resampling; fixed
robust MVO with a conformal ellipsoid; plug-in MVO on MSE forecasts.

## Repository layout

```text
src/calibrated_allocation/   data, covariance, portfolio, models, conformal, metrics
scripts/                     reproducible entry points
data/raw/                    cached Yahoo Finance prices, volume, and risk-free yield
data/processed/              point-in-time panel cache
artifacts/                   experiment outputs, tables, figures
reports/                     research contract, research brief, ledger, red-team memo
tests/                       leakage, solver, conformal, and metric tests
WORKLOG.md                   running state and next action
DECISIONS.md                 material decisions and reversals
```

## Reproduce

```powershell
pip install -r requirements.txt
pip install -e .
python scripts/run_experiment.py
pytest
```

## Status

Research pipeline under construction. Results and the calibrated research brief will be
added after the pre-registered test run. No test-set result has been inspected yet.
