# Research Contract (pre-registered before test-set evaluation)

**Date fixed:** 2026-12-17, before the full experiment was run.
**Project:** Decision-Focused Learning with Differentiable Optimization: Killing the
Optimizer's Curse.
**Repository:** https://github.com/kira-ml/calibrated-allocation (private at time of writing).
**Git commit at design freeze:** see `git log` for the commit preceding the final results
commit.

## Six-line contract

- **Decision.** Choose whether to replace a separable ML→MVO pipeline with a
  decision-focused differentiable allocation layer for a 50-stock US large-cap mandate.
  Owner: systematic portfolio research lead (project owner: user).
- **Question.** Does end-to-end training through a cost-aware, turnover-capped convex
  portfolio layer improve out-of-sample net Sharpe and reduce optimizer's-curse regret at
  matched turnover relative to MSE-trained plug-in MVO, and does a conformally calibrated
  state-dependent ambiguity radius preserve nominal coverage?
- **Mode.** Scientific / empirical (primary), with technical investigation of the
  differentiable-layer and robust-optimization pathologies.
- **Stakes.** False positive: adopting a complex layer that adds no net value and hides
  turnover or leakage. False negative: discarding a genuine alignment gain. Delay: low
  marginal cost relative to a false deployment claim.
- **Scope.** 50 liquid US large-cap equities with complete Yahoo Finance adjusted-price
  history 2002-01 to 2026-11, selected by 2003–2004 median dollar volume. Monthly
  rebalance. Train 2005-01 to 2015-12 (132 months); calibration 2016-01 to 2018-12 (36
  months); test 2019-01 to 2026-10 (94 months). Returns are total returns in percent;
  risk-free rate is the 13-week T-bill yield observed at the rebalance date.
- **Stop rule.** Run the pre-registered pipeline once; stop when the test metrics,
  conformal coverage, and paired bootstrap intervals are computed. No test-set tuning. If
  evidence is insufficient or contradicts the claim, report the negative result.

## Estimand and rung

- **Rung:** predictive + causal-ish comparative decision evaluation. We estimate the
  out-of-sample difference in net economic outcomes between *fixed policies* (training
  procedures), not a structural causal effect of "using DFL" in arbitrary hands.
- **Primary estimand:** difference in annualized net Sharpe ratio between
  `dfl_adaptive_calibrated` and `mvo_plugin`, with paired moving-block bootstrap 95%
  interval (block length 6 months, 2000 resamples).
- **Secondary estimands:** difference in mean annualized net excess return; average
  one-way turnover; mean oracle-μ regret; forecast-realized optimism gap; weight
  instability under forecast perturbation; empirical coverage of the conformal ambiguity
  set.

## Hypotheses (registered before test evaluation)

| ID | Claim | Prediction if true | Disconfirmer | Prior |
|---|---|---|---|---|
| H1 | Decision-focused fine-tuning improves net risk-adjusted performance at matched turnover over plug-in MVO. | DFL deterministic and/or adaptive > plug-in on net Sharpe; bootstrap CI excludes zero or probability > 0.95. | DFL ≤ plug-in or CI spans zero. | Plausible; prior ~35–45% that a clear, robust positive survives costs and constraints. |
| H2 | MSE-pretrained plug-in MVO exhibits optimizer's curse: positive forecast-realized optimism gap and positive oracle-μ regret. | Plug-in predicted gain over 1/N materially exceeds realized gain; regret > 0. | Optimism gap ≤ 0 or economically negligible. | High; Michaud critique and selection logic. |
| H3 | A state-dependent conformal ambiguity radius achieves ~90% marginal coverage of the projected forecast-error parameter out-of-sample. | Test coverage near 0.90 with no severe undercoverage. | Coverage materially below 0.90 or radius degenerate/constant. | Moderate; exchangeability is violated by regime shift, so coverage may drift. |
| H4 | Full-dimensional conformal robust MVO is pathologically conservative, while partial/factor-projected or deterministic variants avoid the worst collapse. | Full robust weights near min-variance/equal-weight; factor variant less conservative. | Full robust remains economically differentiated. | Moderate-to-high; known DRO brittleness. |
| H5 | Learned/robust ambiguity reduces weight instability to forecast noise relative to plug-in MVO. | Lower noise one-way weight change for DFL adaptive or robust than plug-in. | No reduction or higher instability. | Moderate. |

**Post-test operational notes (not changes to the registered hypotheses):** H1's “matched
turnover” was operationalized as a common 0.30 L1 turnover cap and 10 bps cost, not exact
ex-post turnover matching (realized one-way turnover 0.025–0.148). H3's “projected
forecast-error parameter” was operationalized as the projected realized-return residual
`y − μ̂`; realized-return noise dominates that residual, so the test is not coverage of the
conditional mean. H3's disconfirmer "radius degenerate/constant" was met. H2 was not cleanly
identified because the early-stopped plug-in's predicted gain was negative. These
operationalization gaps are disclosed in the brief and red-team memo.

## Design and pre-registered analysis

- **Features.** 11 cross-sectional asset characteristics (short-term reversal, 3m/6m/12-1
  momentum, 12m volatility, 6m downside volatility, 12m beta, 6m correlation to equal-weight
  market, 1m maximum return, 6m skew, log 3m dollar volume), rank-normalized each month.
  7 market-state features for the radius head: 1m/12m market return, 21d market volatility,
  21d cross-sectional dispersion, 63d average correlation, effective breadth, average 12m
  volatility. State features standardized on training only.
- **Forecast model.** Shared 2-hidden-layer MLP (11→64→32→1, GELU, dropout 0.10); output
  cross-sectionally demeaned. Target: next-month cross-sectionally demeaned return.
- **Optimization layer.** Long-only, sum=1, position cap 10%, L1 turnover cap 0.30 (15%
  one-way), 10 bps proportional cost, risk aversion γ=5 in decimal units (0.05 in percent
  units). SOCP robust penalty `r ||L' w||_2` with `L L'` equal to the full or top-5 factor
  projected Ledoit–Wolf covariance. Implicit differentiation via CVXPYlayers.
- **Training.** MSE: 400 full-batch AdamW epochs, lr 2e-3, weight decay 1e-4. DFL
  deterministic: 25 epochs through the layer, lr 5e-4, objective negative realized net
  utility with the same risk penalty. DFL adaptive: same plus pinball loss (τ=0.90,
  weight 0.05) on projected Mahalanobis residuals of the scale head. Hyperparameters fixed
  before the test run; no test-set tuning.
- **Conformal calibration.** Calibration 2016–2018, α=0.10. Adaptive radius:
  `r_t = q_hat * r_raw(z_t)` where `q_hat` is the finite-sample split-conformal quantile
  of `score_t / r_raw(z_t)`, score = projected Mahalanobis residual, using the `(n+1)`
  correction. Fixed robust baselines use the calibration quantile of the score directly.
- **Turnover matching.** All strategies face the same 0.30 L1 turnover cap and the same
  10 bps cost model. MVO-type strategies also include the cost in the objective; tracking
  baselines (1/N, HRP, HERC, Michaud) are projected onto the common constraints.
- **Comparators.** 1/N; minimum variance with Ledoit–Wolf linear, Ledoit–Wolf analytical
  nonlinear, and Marchenko–Pastur/RMT-cleaned covariance; HRP; HERC; Black–Litterman
  (equilibrium weights 1/N, τ=0.25); Michaud resampling (30 bootstrap draws over trailing
  36 monthly returns); plug-in MVO on MSE forecasts; fixed robust MVO with full and
  factor-projected conformal sets.
- **Primary metric:** annualized net Sharpe ratio (monthly excess over 13-week T-bill).
  **Counter-metrics:** net geometric return, max drawdown, CVaR 5%, average one-way
  turnover, average cost drag, effective N, oracle-μ regret, optimism gap, weight
  instability, conformal coverage. No single metric decides adoption.
- **Uncertainty:** paired moving-block bootstrap (block 6, 2000 resamples) for Sharpe and
  mean-return differences; conformal coverage by year and ex-ante volatility regime.
- **Multiplicity:** the primary comparison is single and pre-registered; the other
  bootstrap comparisons are exploratory and reported unadjusted.

## Decision rule

- **ADOPT (research support):** DFL adaptive or deterministic beats plug-in MVO on net
  Sharpe, the paired bootstrap 95% CI for the Sharpe difference lies mostly above zero (or
  probability > 0.95), and no counter-metric (turnover, drawdown, CVaR, effective N,
  coverage) shows a material violation. This is necessary, not sufficient, for deployment.
- **REJECT:** DFL fails to beat plug-in on net Sharpe or the estimated gain is within
  noise / dominated by a simpler baseline.
- **INCONCLUSIVE:** point estimate favors DFL but the interval spans zero, or results
  depend materially on one period or specification.

## Reversal and review

- Reversal if: test Sharpe CI includes zero and point estimate ≤ 0; conformal coverage is
  materially below nominal (e.g., <0.80) and not fixable without destroying variation; or
  the gain disappears after transaction costs, turnover matching, or exclusion of the
  COVID-19 window.
- Review date: after the first independent verification and red-team pass, and again if the
  universe is extended to point-in-time constituents or a survivor-bias-free dataset.

## Pre-registration amendment A1 — MSE early stopping (before test inspection)

**When:** 2026-12-17, after the first full run was launched and terminated during DFL
training.

**Observation that triggered it:** The training log showed the MSE network's in-sample loss
at 41.33 against a target variance of about 51.8 (≈20% in-sample R²). A quick ridge
regression feature-alignment diagnostic on the same features showed calibration R² ≈0.42%
and **test R² ≈0.04% (0.0004)** — I initially misread this as 0.4% in earlier notes. The
test component of this ridge diagnostic is a **disclosed test-set peek**; it was not a
pre-registered strategy metric and did not directly select the final model, but it did
inform the decision that the MSE MLP was overfitting. No pre-registered strategy's test
metrics from the terminated run were read.

**Amendment:** Select the MSE epoch count by early stopping on the last 24 months of the
training window (2014-01 to 2015-12), patience 60, then refit on all 132 training months
using the selected epoch count. No calibration or test data is used in training. Early
stopping selected epoch 1, so the pre-registered MSE baseline is effectively an
initialization-scale network (see limitation below). The terminated run's test outputs were
discarded. This amendment changes only the plug-in MSE baseline (and the DFL
initialization), not the hypotheses, splits, calibration protocol, portfolio constraints,
or decision rule.

**Record:** Initial run log is overwritten by the amended run; commit history shows the
code change. The ridge test peek is disclosed in the brief and red-team memo. Confidence in
the negative result does not depend on it: exploratory stronger plug-in baselines (ridge
plug-in Sharpe 0.661; 400-epoch overfit MSE plug-in Sharpe 0.773) also trail 1/N (0.865),
and the primary adaptive DFL vs plug-in comparison is null-to-negative.

## Pre-registration amendment A2 — DFL early stopping, chunked BPTT, and pre-test bug fixes

**When:** 2026-12-17, after the second run was terminated during DFL training and after an
independent static code review. No test-period metric has been read.

**Trigger:** (a) DFL training was slow and memory grew because the full 132-month autograd
graph was retained; (b) training loss degraded after roughly epoch 10; (c) the reviewer
found a critical layer bug: the factor-projected ambiguity shape `L` was also used as the
risk quadratic form in the differentiable layer, so DFL was trained with a rank-5 risk
model while inference used the full covariance; (d) conformal order statistic was
off-by-one and conservative; (e) cost/turnover was computed against the prior target
weights rather than drifted pre-trade weights; (f) Black-Litterman perturbation
double-transformed the view. All were corrected before the final run.

**Amendments/corrections:**
1. Layer now takes an independent full risk factor `R = Sigma^{1/2}` for
   `(gamma/2)||R'w||^2` and ambiguity shape `L` only in `r||L'w||_2`. Training and
   inference now solve the same risk problem.
2. DFL training uses chunked gradient accumulation (24-month chunks, one-step detached
   `w_prev`) to bound memory, and the same 24-month training-tail early stopping as MSE
   (patience 8, max 25 epochs, refit on all 132 training months for the selected epoch
   count). Adaptive pinball/scale input is detached from the forecast net so the pinball
   term trains the scale head only.
3. Turnover, cost, and turnover cap are evaluated against drifted pre-trade weights
   `w_pre = w_{t-1}(1+r_t/100) / (1+w_{t-1}'r_t/100)` in training, backtest, oracle, and
   diagnostics. This removes the free rebalancing cost previously given to 1/N.
4. Conformal quantile is the exact `k`-th order statistic, `k=ceil((n+1)(1-alpha))`,
   returning `+inf` if `k>n`. Calibration diagnostics are restricted to calibration months
   or clearly labeled test diagnostics.
5. Black-Litterman noise perturbation is applied to the raw view, then transformed once.
6. Perturbation diagnostic: scale 0.2 x calibration RMSE, 10 draws per strategy (secondary
   diagnostic; local-scale post-hoc sensitivity may be reported separately).
7. Dispersion standardization uses ddof=0 consistently (NumPy and Torch).

**Record:** All changes were made before reading any test metric from the final run.
Commit history records the diff. No hypothesis, split, calibration protocol, or decision
rule was changed.

## Pre-registration amendment A3 — compute-budget and equivalent layer factorization

**When:** 2026-12-17, before reading any test-period metric from the final run.

**Trigger:** With the corrected two-matrix layer, a full DFL deterministic fit took 22
minutes and adaptive training ran at ~60 s/epoch, risking timeout before artifacts were
written. The risk and ambiguity problems were mathematically unchanged; only their
parameterization and the training/search budget were adjusted.

**Amendment:**
1. The ambiguity shape enters the layer as a compact factor `B` of shape `k x N` with
   `||B w||_2 = ||L'w||_2` (`k=5` for factor adaptive, `k=N` for full). Deterministic
   DFL uses a QP-only layer with the same full risk `R`.
2. DFL search budget: max 15 epochs, patience 4 (was max 25, patience 8), still with
   training-tail early stopping and refit on all training months for the selected epoch.
3. Bootstrap resamples 2000 (unchanged); Michaud resamples 20 (was 30); perturbation
   diagnostic 5 draws (was 10), scale 0.2 x RMSE (unchanged).

No hypothesis, data split, conformal protocol, portfolio constraint, or decision rule is
changed.

## Known limitations registered up front

1. **Survivorship bias.** The universe is chosen from names with complete 2002–2026
   history and 2003–2004 dollar volume. This biases all strategies upward and may interact
   with momentum/quality signals; it does not eliminate relative-comparison value but
   limits external validity.
2. **Yahoo Finance data.** Adjusted close may embed dividends/splits with vendor-specific
   adjustments; no CRSP/WRDS validation. Volume is consolidated and may have gaps.
3. **Proxy for true μ.** Conformal coverage uses next-month realized demeaned return as a
   noisy proxy for the conditional mean; exchangeability over 2019–2026 is not guaranteed.
4. **Partial ambiguity.** The headline conformal set is projected onto 5 systematic factors;
   full-parameter coverage is reported separately and is not claimed for the factor set.
5. **Small sample.** 132 training months and 36 calibration months; 94 test months. Deep
   nonlinearity is used sparingly; intervals are wide.
6. **Hyperparameters fixed without nested validation.** This protects test validity but
   may understate what a tuned DFL model could do; no test-set search was performed.
7. **Cost model.** 10 bps per unit traded is linear and excludes market impact, borrow
   costs, taxes, and capacity; turnover cap is a pragmatic common constraint.
