# Research Brief — Decision-Focused Learning with Differentiable Optimization

**Project:** Killing the Optimizer's Curse? Decision-focused allocation with a
differentiable convex layer and conformal ambiguity.
**Date:** 2026-12-17
**Repository:** https://github.com/kira-ml/calibrated-allocation (private)
**Artifacts:** `artifacts/results.json`, `artifacts/performance.csv`,
`artifacts/generated_tables.md` sources, `reports/generated_tables.md`,
`artifacts/weights.npz`, figures in `artifacts/`.
**Protocol:** `reports/research_contract.md` (including amendments A1 and A2),
`reports/source_log.md`, `reports/ai_decision_record.md`, `reports/red_team_memo.md`.

## 1. Bottom line

**Verdict: [VERDICT — to be filled from test results].**

[One-paragraph calibrated answer with the primary Sharpe difference, interval, and
counter-metrics.]

**Claim labels:** the performance, coverage, regret, optimism, and instability numbers
below are **observed** on one 94-month out-of-sample path for a fixed survivor universe;
the conformal coverage guarantee is **derived** under exchangeability; statements about
the true conditional mean and real-world investability are **inferred/assumed**; the
synthetic curse numbers are **derived from an assumed DGP**.

## 2. Question and decision

Does training a return forecaster through a cost-aware, turnover-capped differentiable
convex portfolio layer improve out-of-sample net Sharpe and reduce optimizer's-curse
regret at matched turnover relative to an MSE-trained plug-in MVO pipeline, and does a
state-dependent conformal ambiguity radius preserve nominal coverage?

The decision is whether to replace a separable ML→MVO pipeline with a DFL allocation
layer for a 50-stock US large-cap mandate. The status quo is the separable pipeline; the
main alternatives are simpler shrinkage/minimum-variance baselines. The stop rule was to
run the pre-registered pipeline once and stop at the computed test evidence; no test-set
tuning was allowed.

## 3. Method

### 3.1 Data and splits

- **Universe.** 50 liquid US large caps with complete Yahoo Finance adjusted-price
  history from 2002-01 through 2026-11, selected by median dollar volume in 2003–2004.
  This is a fixed **survivor** universe: absolute performance is upward-biased and
  survival may interact with signal returns. Relative comparisons assume survival is a
  common shock. No CRSP/WRDS or point-in-time index membership was available.
- **Splits.** Train 2005-01 to 2015-12 (132 months); conformal calibration 2016-01 to
  2018-12 (36 months); test 2019-01 to 2026-10 (94 months); two pre-test warm-up months
  (2018-11 and 2018-12) establish pre-trade weights.
- **Target.** Next-month cross-sectionally demeaned total return in percent. The
  risk-free rate is the 13-week T-bill yield observed at the rebalance date.
- **Features.** 11 trailing asset characteristics (1m reversal, 3m/6m/12-1 momentum, 12m
  volatility, 6m downside volatility, 12m beta, 6m market correlation, 1m max return, 6m
  skew, log 3m dollar volume), cross-sectionally rank-normalized at each date. Seven
  trailing market-state features condition the radius head: 1m/12m market return, 21d
  market volatility, 21d cross-sectional dispersion, 63d average correlation, effective
  breadth, and average 12m volatility.
- **No look-ahead.** Features, state, covariance, and universe rule are point-in-time
  except the disclosed universe eligibility. A test perturbs all future prices with
  heterogeneous random multipliers and confirms features, state, covariance, monthly
  history, and rf at the cut date are unchanged.

### 3.2 Models and the differentiable layer

- **Forecaster.** Shared two-hidden-layer MLP (11→64→32→1, GELU, dropout 0.10), output
  cross-sectionally demeaned.
- **Portfolio problem.**
  `max_w μ̂'w − (γ/2) w'Σw − κ||w−w_pre||_1 − r_t ||L'w||_2`
  subject to `1'w = 1`, `0 ≤ w ≤ 0.10`, and `||w−w_pre||_1 ≤ 0.30`, where `Σ` is
  the monthly Ledoit–Wolf linear-shrinkage covariance in percent-squared, `γ = 0.05`
  (equivalent to 5 in decimal-return units), `κ = 0.10` percentage points per unit
  traded (10 bps), and `w_pre` is the drifted pre-trade weight from the prior month.
  `L = Σ^{1/2} P_k` is the top-5 factor projection for the adaptive/factor robust models;
  the risk term always uses the full covariance via `R = Σ^{1/2}`.
- **Layer.** CVXPYlayers wraps the SOCP; gradients use implicit KKT differentiation, not
  unrolled solver iterations. L1 turnover is split into buy/sell variables. Tests compare
  the layer against CVXPY with mismatched full `R` and factor `L`, and check gradients
  against finite differences at an interior optimum.
- **DFL training.** The forecaster is initialized from the MSE model and fine-tuned
  through the layer on negative realized net utility with the same risk penalty and
  drift-adjusted turnover. One-step truncated BPTT detaches `w_prev`; 24-month chunks
  bound memory. Epoch count is selected on the last 24 months of the training window
  (patience 8, max 25), then refit on all 132 training months. MSE uses the same
  training-tail early stopping (patience 60).
- **Adaptive ambiguity.** The scale head conditions on market state and forecast
  dispersion, outputting a positive `r_raw(z_t)`. A pinball loss (τ = 0.90, weight 0.05)
  trains the scale head on projected Mahalanobis residuals, with point forecasts detached.
  Split conformal calibration on 2016–2018 uses the exact finite-sample order statistic
  `k = ceil((n+1)(1−α))` of the score ratio `score / r_raw`, so the final radius is
  `r_t = q_hat · r_raw(z_t)`. Full-dimensional coverage is reported as a diagnostic and
  is not claimed for the factor-projected set.

### 3.3 Baselines and comparison discipline

- 1/N; minimum variance with Ledoit–Wolf linear, Ledoit–Wolf analytical nonlinear
  (`nonlinshrink`), and Marchenko–Pastur/RMT-cleaned covariance; HRP; HERC;
  Black–Litterman (equilibrium weights 1/N, τ = 0.25); Michaud resampling (20 bootstrap
  draws from trailing 36 monthly returns); plug-in MVO on MSE forecasts; fixed robust MVO
  with conformal full-space and factor-projected radii; DFL deterministic; DFL adaptive
  raw and conformally calibrated.
- **Matched turnover.** Every strategy faces the same 0.30 L1 turnover cap and the same
  10 bps cost; MVO-type strategies include cost in the objective, tracking baselines are
  projected onto the constraints. Turnover is measured against drifted pre-trade weights,
  so 1/N pays real rebalancing cost.
- **Inference.** Paired moving-block bootstrap (block 6, 2000 resamples) for Sharpe and
  mean-return differences. Only the primary `dfl_adaptive_calibrated` vs `mvo_plugin`
  comparison is pre-registered; all other comparisons are exploratory and unadjusted.

### 3.4 Pre-registration amendments (before test inspection)

- **A1.** First full run was terminated during training after the training log showed the
  unregularized MSE network overfitting (in-sample loss 41.3 vs target variance 51.8;
  ridge R² out of sample ≈0.4%). Added training-tail early stopping for MSE. No test
  metric was read.
- **A2.** Second run was terminated after memory growth/slowdown and after a static code
  review found the layer used the factor ambiguity shape as its risk quadratic form.
  Separated full risk `R` from ambiguity shape `L`; added chunked DFL training and
  training-tail early stopping; moved turnover/cost to drifted pre-trade weights; fixed
  the conformal off-by-one; fixed Black–Litterman perturbation; set perturbation scale to
  0.2×RMSE with 10 draws. No test metric was read.

## 4. Evidence

<!-- RESULTS_SECTION -->

## 5. Alternatives and counter-case

The strongest counter-case is that the pre-registered MSE baseline, after honest early
stopping, shrinks forecasts to near zero because monthly cross-sectional signal-to-noise
is tiny. In that world, plug-in MVO is essentially a covariance-driven minimum-variance
portfolio and is already protected against the optimizer's curse by forecast shrinkage.
The fair conclusion would then be that the curse is a property of *unshrunk* forecasts,
and the parsimonious cure is shrinkage or a strong risk model—not architectural
complexity. The overfit-MSE and shrinkage diagnostics directly test this mechanism.

A second counter-case is that any DFL advantage is a single-path artifact or comes from
higher risk/turnover that the common cap does not neutralize. Counter-metrics, matched
turnover, subperiod robustness, and the paired bootstrap address this; none substitutes
for a survivor-bias-free, multi-market replication.

## 6. Uncertainty and limitations

- **Survivorship and vendor adjustment.** Absolute Sharpes are inflated; Yahoo Finance
  adjusted close has not been audited against CRSP/WRDS. The universe requires complete
  2002–2026 history, which is look-ahead in universe construction.
- **One path, 94 months.** Bootstrap intervals assume approximate stationarity. Regime
  shift (2019–2026 includes COVID, 2022 drawdown, and a 2023–2025 mega-cap rally) limits
  external validity.
- **Conformal exchangeability.** Calibration 2016–2018 and test 2019–2026 are not
  exchangeable under regime shift. Coverage is marginal over the test path, not
  conditional on every state. The factor-projected set covers only five systematic
  directions; full-space coverage under the factor radius is reported and not claimed.
- **Partial ambiguity / DRO collapse.** Full-dimensional conformal DRO is expected to be
  conservative. The factor projection mitigates but may discard economically relevant
  idiosyncratic error directions.
- **Proxy for true μ.** Conformal residuals and optimism gaps use realized next-month
  demeaned returns as a noisy proxy for the conditional mean. Oracle-μ regret uses
  look-ahead returns and is an optimistic bound on ex-ante regret.
- **Cost and cap.** 10 bps linear cost, no market impact or capacity; the 0.30 L1 cap is
  a design choice and is not varied in the main run. Subperiod robustness is post hoc.
- **Implied differentiation.** Active-set degeneracy and SCS fallback (in the installed
  CVXPYlayers version) can introduce numerical error. Tests and layer-vs-CVXPY checks
  reduce but do not eliminate this risk.
- **Post-hoc analyses.** Overfit-MSE/ridge diagnostics, local perturbation sensitivity,
  subperiod robustness, and synthetic curse simulations are exploratory and excluded
  from the confirmatory claim.

## 7. Reversal and review

The headline verdict reverses if: the primary Sharpe difference is non-positive or its
bootstrap interval spans zero; conformal coverage is materially below nominal and cannot
be fixed without destroying state variation; the DFL gain disappears after excluding
2020–2021 or under the common turnover cap; or a point-in-time, survivorship-free
replication (CRSP/WRDS, 1963–2026, or international markets) shows no gain. The decision
will be reviewed after independent verification and red-team sign-off, and again before
any capital allocation.

## 8. AI-assisted choices

AI materially shaped: selection of the 50-name Yahoo Finance survivor universe;
factor-projected ambiguity as the headline (full ellipsoid as diagnostic); fixed
chronological splits; realized-net-utility loss instead of SPO+; common turnover cap;
and the two pre-registration amendments documented above. The static reviewer caught the
layer risk/ambiguity bug before test inspection. Full record:
`reports/ai_decision_record.md`.

## 9. Next action and stop condition

- **Owner:** project owner (user) and systematic research lead.
- **Action:** review the verdict and artifacts; if the verdict is REJECT/INCONCLUSIVE,
  retain the simple shrinkage/min-variance baseline and treat DFL as a research prototype.
  If ADOPT, run a survivor-free point-in-time replication and a cap/cost sensitivity
  before any capital.
- **Stop condition:** stop once the independent verifier confirms tests and artifact
  consistency, the red-team memo records residual objections, and the research brief
  states the reversal condition. No further test-set searches.

## 10. Reproducibility

- **Data snapshot:** `data/raw/prices.csv`, `volume.csv`, `rf_yield.csv` (Yahoo Finance,
  downloaded 2026-12-17); processed panel `data/processed/panel.npz`.
- **Environment:** Python 3.10.0, NumPy 1.26.4, pandas 2.3.0, SciPy 1.15.3, PyTorch
  2.14.1+cpu, CVXPY 1.7.5, CVXPYlayers 0.1.9, Clarabel 0.11.1, nonlinshrink 0.7.
- **Seeds:** global seed 20261217; model seeds derived in `models.py`; Michaud resamples
  keyed by panel index; bootstrap seeds fixed.
- **Commands:** `pip install -r requirements.txt`, `pip install -e .`,
  `python scripts/run_experiment.py`, `python scripts/make_tables.py`, `pytest`.
- **Compute:** CPU only; single-threaded small dense solves with chunked DFL training.
- **Not reproducible:** Yahoo Finance may revise adjusted prices after download;
  CVXPYlayers' diffcp backend uses SCS fallback in this wheel; the exact wall-clock result
  may vary at solver tolerances.
