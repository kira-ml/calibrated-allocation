# Red-Team Memo (to be completed after independent review)

## Pre-mortem: how this conclusion could be wrong

1. **Survivorship and universe construction.** The universe requires complete 2002–2026
   history and 2003–2004 dollar volume. This is a survivor panel. Absolute Sharpes are
   inflated; momentum/quality tilts may interact with survival. Relative conclusions are
   only as good as the assumption that survival is a common shock.
2. **Single historical path.** 94 test months is one draw. The paired block bootstrap
   measures sampling noise under stationarity, not regime shift or structural break.
3. **MSE baseline fairness.** Early stopping selected epoch 1 and near-zero forecasts.
   If the MSE network is too weak, DFL could look good merely by adding signal that a
   better MSE model would also find. Conversely, if the MSE network is too strong or
   overfit, plug-in MVO is a straw man. Both early-stopped and overfit diagnostics are
   reported.
4. **Test-set peeking through design.** The final test was not inspected before the
   amendment to early stopping, but the researcher saw training-log overfitting. The
   amendment is documented. Any further post-hoc analysis (overfit diagnostic, synthetic
   curse) must be labeled exploratory and excluded from the confirmatory claim.
5. **Conformal exchangeability.** Calibration 2016–2018 and test 2019–2026 are not
   exchangeable under regime shift. Marginal coverage is not conditional coverage.
   The factor projection covers only five systematic directions; full-space coverage is
   not claimed for the factor set.
6. **Robust collapse / conservatism.** Full-dimensional conformal DRO is expected to be
   dominated by the ambiguity penalty and collapse toward minimum variance. If the
   factor-projected version merely picks low-beta/low-factor-vol stocks, it may not be
   hedging forecast uncertainty in an economically meaningful way.
7. **Solver and gradient pathologies.** CVXPYlayers uses implicit differentiation; at
   degenerate active sets the Jacobian can be non-unique. SCS fallback may be inaccurate.
   Layer-vs-CVXPY agreement and finite-difference gradient tests reduce but do not
   eliminate this risk.
8. **Optimizer's curse measurement.** The forecast-realized optimism gap uses realized
   next-month demeaned returns as a noisy proxy for true μ; it includes irreducible noise
   and is not a structural estimate of selection bias. Oracle regret uses look-ahead
   returns and is an optimistic upper bound on ex-ante regret.
9. **Cost and turnover matching.** The common 0.30 L1 turnover cap is a design choice.
   Results may be sensitive to the cap; 10 bps linear cost ignores impact and capacity.
10. **Multiplicity.** Secondary strategy comparisons are exploratory and unadjusted;
    only the primary DFL-adaptive vs plug-in comparison is pre-registered.
11. **Nonlinear shrinkage implementation.** `nonlinshrink` is a third-party wrapper of
    the analytical formula, not the authors' code. RMT cleaning and HERC are simplified
    implementations; they are comparators, not exact reproductions of every paper.

## Severe tests and checks

- [x] Point-in-time invariance test: future prices multiplied by 5 do not change
  features, state, or covariance at the cut date; only targets change.
- [x] Split isolation: train/calibration/test indices checked; state standardization on
  train only; no test fitting.
- [x] Layer vs CVXPY forward agreement and finite-difference gradient check.
- [x] Conformal synthetic coverage test and test-set coverage by year/regime.
- [x] Explicit full-dimensional robust baseline to test collapse.
- [x] Early-stopping amendment for the MSE baseline.
- [ ] Independent verifier run of tests and reproduction.
- [ ] Independent red-team review of the claim and artifact consistency.
- [ ] Overfit-MSE diagnostic with shrinkage curve (exploratory).
- [ ] Controlled synthetic optimizer's-curse diagnostic (assumption-calibrated).
- [ ] Sensitivity check: exclude 2020–2021 or cap variation (if feasible).

## Strongest counter-case

The strongest case against the project claim is that the early-stopped MSE forecast is
near zero, so plug-in MVO is essentially minimum variance; a well-regularized separable
pipeline is already robust to the optimizer's curse. In that world, DFL adds complexity
without a robust net-Sharpe gain, and the honest conclusion is to prefer a parsimonious
shrinkage/min-variance baseline. A second counter-case is that any DFL gain is a
single-path artifact or comes from higher hidden turnover/risk that the cap does not
neutralize. Both are tested directly by the matched-turnover and bootstrap results.

## "Too good to be true" checks

- Check whether DFL test Sharpe is accompanied by higher turnover, higher concentration,
  larger drawdown, or worse CVaR.
- Check whether forecast rank IC actually improves out of sample, or whether the gain
  comes only from the robust layer's risk tilt.
- Check whether the conformal radius is nearly constant (no real state dependence).
- Check whether the result survives excluding the 2020–2021 COVID period.
- Check whether the overfit MSE baseline shows the expected optimism gap and whether
  shrinkage improves it, validating the measurement rather than the headline claim.
