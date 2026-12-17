# Research Brief — Decision-Focused Learning with Differentiable Optimization

**Project:** Killing the Optimizer's Curse? Decision-focused allocation with a
differentiable convex layer and conformal ambiguity.
**Date:** 2026-12-17
**Repository:** https://github.com/kira-ml/calibrated-allocation (private)
**Artifacts:** `artifacts/results.json`, `artifacts/performance.csv`,
`artifacts/generated_tables.md` sources, `reports/generated_tables.md`,
`artifacts/weights.npz`, figures in `artifacts/`.
**Protocol:** `reports/research_contract.md` (including amendments A1, A2, and A3),
`reports/source_log.md`, `reports/ai_decision_record.md`, `reports/red_team_memo.md`,
`reports/verification_record.md`.

## 1. Bottom line

**Verdict: REJECT for adoption of the adaptive conformal DFL layer; inferential status of
the primary Sharpe difference is inconclusive (point estimate negative, interval spans
zero). The small positive DFL deterministic-vs-plug-in edge is nominal and exploratory,
not robust to multiple testing, and does not beat simple 1/N or hierarchical baselines.
Decision: do not adopt the decision-focused layer for this mandate; prefer 1/N, Michaud,
or HERC. Confidence: low-to-moderate, limited by a weak (effectively untrained) plug-in
comparator, a disclosed test-set ridge diagnostic in amendment A1, a survivor-biased
universe, and one test path.**

The pre-registered primary comparison — `dfl_adaptive_calibrated` vs plug-in MVO — is a
null-to-slightly-negative result: net Sharpe 0.608 vs 0.622, ΔSharpe −0.014 (95% paired
block-bootstrap CI [−0.221, +0.167]), annualized excess return +0.09% (CI [−2.37, +2.66]).
DFL deterministic beats the weak plug-in by a little (Sharpe 0.642 vs 0.622, ΔSharpe
+0.020, nominal CI [+0.005, +0.037]) with lower drawdown and the same low turnover; this is
one of 11 unadjusted exploratory bootstrap contrasts (two-sided p ≈0.012; not significant
after Bonferroni/Holm across 11). 1/N (Sharpe 0.865), Michaud (0.861), HERC (0.816), and
HRP (0.763) dominate both. Exploratory stronger plug-in baselines also beat the weak
plug-in pointwise but still trail 1/N: ridge Sharpe 0.661, overfit 400-epoch MSE Sharpe
0.773.

The conformal factor radius covers the projected **realized-return residual** at 96.8%
(above nominal), but the learned radius is effectively constant at its initialization
(3.355 raw → 3.718 calibrated; yearly means 3.715–3.725), so the “adaptive” claim is not
supported and the method is behaviorally a fixed factor-projected robust MVO. Coverage is
**not** coverage of the conditional mean: realized-return noise dominates the residual.
Full-space coverage under the factor radius is 0%. The optimizer's curse is clearly visible
in unshrunk forecasts (exploratory 400-epoch MSE plug-in claims 17.29%/yr predicted gain
over 1/N and realizes 0.09%/yr; 99.5% illusory), but the pre-registered baseline selected
epoch 1 and is effectively an initialization-scale network, so the clean curse mechanism
does not explain its underperformance.

**Claim labels:** the performance, coverage, regret, optimism, and instability numbers
below are **observed** on one 94-month out-of-sample path for a fixed survivor universe;
the conformal coverage guarantee for realized-return residuals is **derived** under
exchangeability; statements about the true conditional mean and real-world investability
are **inferred/assumed**; the synthetic curse numbers are **illustrative under an assumed
DGP**.

## 2. Question and decision

Does training a return forecaster through a cost-aware, turnover-capped differentiable
convex portfolio layer improve out-of-sample net Sharpe and reduce optimizer's-curse
regret under a common turnover cap relative to an MSE-trained plug-in MVO pipeline, and does a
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
- **Common turnover cap (not ex-post matched).** Every strategy faces the same 0.30 L1
  turnover cap and the same 10 bps cost; MVO-type strategies include cost in the
  objective, tracking baselines are projected onto the constraints. Turnover is measured
  against drifted pre-trade weights, so 1/N pays real rebalancing cost. Realized one-way
  turnover differs across strategies (0.025?0.148), so this is a common constraint, not
  exact turnover matching.
- **Inference.** Paired moving-block bootstrap (block 6, 2000 resamples) for Sharpe and
  mean-return differences. Only the primary `dfl_adaptive_calibrated` vs `mvo_plugin`
  comparison is pre-registered; all other comparisons are exploratory and unadjusted.

### 3.4 Pre-registration amendments (before test inspection)

- **A1.** First full run was terminated during training after the training log showed the
  unregularized MSE network overfitting (in-sample loss 41.3 vs target variance 51.8).
  A ridge feature-alignment diagnostic inspected calibration R² ≈0.42% and test R²
  ≈0.04% (0.0004). This was a disclosed test-set peek, not a pre-registered strategy
  metric and not used to select the final model, but it informed the early-stopping
  amendment. Added training-tail early stopping for MSE. No pre-registered strategy test
  metric from the terminated run was read.
- **A2.** Second run was terminated after memory growth/slowdown and after a static code
  review found the layer used the factor ambiguity shape as its risk quadratic form.
  Separated full risk `R` from ambiguity shape `L`; added chunked DFL training and
  training-tail early stopping; moved turnover/cost to drifted pre-trade weights; fixed
  the conformal off-by-one; fixed Black–Litterman perturbation; set perturbation scale to
  0.2×RMSE with 5 draws. No test metric was read.
- **A3.** With the corrected two-matrix layer, DFL training exceeded the compute budget.
  The ambiguity term was reparameterized with an equivalent compact k×N factor B (k=5),
  deterministic DFL used a QP-only layer, and the search budget was capped at 15 epochs /
  patience 4, with 20 Michaud resamples and 5 perturbation draws. No test metric was read.

## 4. Evidence

### 4.1 Performance (94 test months, net of 10 bps costs, common turnover cap)

| Strategy | Sharpe | Ann. geo net % | Ann. vol % | Max DD % | CVaR 5% | 1-way TO | Eff. N |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/N | **0.865** | 17.42 | 17.24 | −22.45 | −9.73 | 0.028 | 50.0 |
| Michaud resampling | 0.861 | 18.63 | 18.87 | −29.65 | −9.64 | 0.148 | 20.7 |
| HERC | 0.816 | 15.07 | 15.40 | −19.56 | −8.21 | 0.135 | 42.4 |
| HRP | 0.763 | 13.40 | 14.33 | −18.65 | −7.21 | 0.126 | 34.7 |
| Robust MVO, full fixed | 0.671 | 11.51 | 13.63 | −17.93 | −6.05 | 0.095 | 14.4 |
| DFL deterministic | 0.642 | 11.12 | 13.74 | −17.34 | −6.41 | 0.028 | 15.4 |
| Plug-in MVO (MSE) | 0.622 | 10.82 | 13.74 | −17.79 | −6.49 | 0.028 | 15.6 |
| DFL adaptive (conformal) | 0.608 | 10.86 | 14.19 | −21.55 | −6.53 | 0.107 | 11.0 |
| Robust MVO, factor fixed | 0.608 | 10.86 | 14.20 | −21.64 | −6.50 | 0.107 | 11.0 |
| Min-variance LW linear | 0.555 | 9.72 | 13.52 | −18.45 | −6.63 | 0.025 | 14.7 |
| Oracle-μ (look-ahead) | 3.151 | 88.35 | 20.37 | −8.32 | −5.37 | 0.150 | — |

Full table: `reports/generated_tables.md`; figures:
`artifacts/cumulative_returns.png`, `artifacts/drawdowns.png`,
`artifacts/weight_sensitivity.png`, `artifacts/conformal_coverage.png`. The oracle uses
realized next-month returns and is not implementable; its 88%/yr return is a look-ahead
upper bound.

**Primary comparison (pre-registered).** `dfl_adaptive_calibrated` vs `mvo_plugin`:
ΔSharpe **−0.014**, 95% block-bootstrap CI [−0.221, +0.167], P(ΔSharpe > 0) = 0.453;
Δ annualized excess return +0.09%, CI [−2.37, +2.66]. The adaptive conformal model did not
improve on plug-in MVO. It was slightly worse on drawdown (−21.6% vs −17.8%) and turnover
(10.7% vs 2.8% one-way) with essentially the same return.

**Secondary comparison.** `dfl_deterministic` vs `mvo_plugin`: ΔSharpe **+0.020**, nominal
CI [+0.005, +0.037], P(Δ > 0) = 0.994; Δ annualized excess return +0.27%, CI [+0.07,
+0.50]. This is a small, consistent edge across subperiods (ΔSharpe +0.016 in 2019–2022,
+0.022 in 2023–2026, +0.023 excluding 2020–2021), but it is economically tiny, **both
remain well below 1/N**, and it is one of 11 unadjusted exploratory bootstrap contrasts
(two-sided p ≈ 0.012; not significant after Bonferroni/Holm). The plug-in comparator is
also weak: early stopping selected epoch 1, so it is effectively an initialization-scale
network; exploratory stronger plug-ins (ridge Sharpe 0.661; overfit 400-epoch MSE 0.773)
beat it pointwise but still trail 1/N (0.865). Post-hoc, DFL deterministic vs 1/N:
ΔSharpe −0.224, CI [−0.596, +0.085], P(Δ > 0) = 0.087; it is not dominant. The
pre-registered ADOPT clause is literally met only by this secondary, unadjusted
deterministic comparison; the decision rejects adoption because the primary adaptive
comparison fails, the effective-adaptive claim fails, and simpler baselines dominate.

**Subperiod fragility of the adaptive model.** DFL adaptive vs plug-in: ΔSharpe +0.063 in
2019–2022 but −0.120 in 2023–2026, −0.097 excluding 2020–2021, and −0.065 excluding the
COVID crash. The sign is not robust.

### 4.2 Conformal coverage and the “adaptive” radius

| Object | Test coverage (nominal 90%) | Mean score | Mean radius |
|---|---:|---:|---:|
| DFL adaptive, factor-projected, realized-return residual | **0.968** (91/94) | 1.997 | 3.718 |
| Plug-in fixed, factor-projected | 0.968 | 1.997 | 3.711 |
| Plug-in fixed, full 50-d | 0.957 | 7.335 | 10.240 |
| Full 50-d score under factor radius | **0.000** (0/94) | 7.335 | 3.718 |

The factor-projected set covers the projected **realized-return residual** `y − μ̂` at
~97% (above the 90% nominal target; calibration uses the 34th of 36 scores, finite-sample
guarantee 34/37 ≈ 91.9% for that residual under exchangeability). Coverage was 0.900–1.000
by test year and 0.958 in high-vol vs 0.971 in low-vol regimes. This is **not** coverage of
the conditional mean `μ* − μ̂`: realized-return noise (~6.2%) is far larger than the
forecast scale (~0.04% for the early-stopped MSE net), so the residual is dominated by
return noise. The full-space score is **never** covered by the factor radius; the factor
set must not be sold as full-parameter coverage. A full-space conformal set covers its own
score at 0.957, but its radius (10.24) is far larger.

**The learned radius is effectively constant at its initialization.** `ScaleNet` starts
at `sqrt(5)×1.5 = 3.354`; raw calibration radius averages 3.355; conformal multiplier
1.108; final radius averages 3.718 and ranges only 3.715–3.725 in yearly means. DFL
adaptive and fixed factor robust MVO give essentially identical weights and performance
(ΔSharpe 0.000, CI [−0.004, +0.005]). H3’s own disconfirmer (“radius degenerate/constant”)
is met: the state-dependent adaptation claim is **not supported**; the result is a fixed
factor-projected conformal robust MVO, not an adaptive one.

### 4.3 Optimizer's curse: what is and is not identified

- **Pre-registered plug-in MVO is not a clean curse case.** Its predicted gain over 1/N is
  **−0.20%/yr**, realized gain −6.39%/yr, gap +6.19%/yr (t = 1.72). Because the
  early-stopped MSE net is effectively at initialization (prediction std 0.04% vs target
  std 6.2%), the portfolio is a low-volatility/risk tilt, not an alpha bet; the gap mostly
  reflects that risk tilt losing to the 2019–2026 mega-cap rally. It is **not** evidence of
  forecast over-optimism.
- **Exploratory overfit-MSE diagnostic (400 epochs, no early stopping).** Train R² 0.160
  and rank IC 0.288; test R² −0.033 and IC 0.024. Its plug-in optimizer claims
  **17.29%/yr** gross predicted gain over 1/N but realizes **0.09%/yr** — **99.5% of the
  claimed gain is illusory** (gap 17.20%/yr). Its Sharpe is 0.773, still below 1/N (0.865).
  A ridge plug-in claims +3.52%/yr, realizes −4.03%/yr (gap 7.55%/yr), Sharpe 0.661. Both
  stronger exploratory plug-ins beat the untrained plug-in but trail 1/N.
- **Illustrative synthetic DGP (not calibrated to the fitted forecast scale).** With a
  deliberately chosen forecast dispersion of 0.2× return dispersion (≈31× the early-stopped
  MSE forecast scale) and reliability ρ = 0.005 (0.5% forecast R²), 99.3% of the plug-in’s
  claimed gain is illusory and the curse accounts for 74.4% of oracle gain. The
  true-utility-maximizing shrinkage is **λ = 0** (ignore the forecast; risk-only). The
  99.3% figure is a property of the assumed DGP, not a real-world estimate; the overfit-MSE
  diagnostic is the real-data illustration.

**Interpretation.** The optimizer’s curse is real when forecasts are unshrunk or trained
to in-sample fit. However, training-tail early stopping selected epoch 1, so the
pre-registered plug-in is effectively an initialization-scale network, not a competent
trained comparator. The larger problem is that **cross-sectional monthly forecast skill is
tiny** (test R² 0.0001–0.0004; rank IC 0.02–0.03), so covariance risk tilts dominate and
lose to 1/N during a mega-cap-led market. The experiment therefore does not establish that
DFL fails against a *well-trained* plug-in; it establishes that the pre-registered adaptive
architecture fails, that its learned radius is constant, and that even stronger exploratory
plug-ins do not beat 1/N.

### 4.4 Regret, forecast quality, and weight stability

- **Forecast quality (test):** MSE R² 0.0004, IC 0.0283; DFL deterministic R² 0.0001, IC
  0.0225; DFL adaptive R² 0.0004, IC 0.0308. DFL adaptive has the best rank IC, but the
  difference is tiny and does not translate into portfolio gain.
- **Oracle-μ regret (look-ahead, same w_pre):** mean 3.97–4.36%/month across strategies.
  DFL adaptive 3.966%/month vs plug-in 4.135%/month (a 0.17 pp/month reduction), but the
  oracle is an 88%/yr look-ahead upper bound; the level is dominated by irreducible
  forecast error, so the ranking is weak evidence.
- **Weight instability under forecast noise (0.2×RMSE):** one-way change plug-in 0.165,
  DFL deterministic 0.164, DFL adaptive 0.117, full robust 0.076. At a local 0.1×RMSE
  perturbation: plug-in 0.162 vs DFL adaptive 0.0755. However, the robust layer also cuts
  sensitivity to a +5% signal change (0.005 vs 0.021), so the noise-to-signal ratio is
  **worse** for adaptive (23.5 vs 7.8). It buys stability partly by being less responsive
  to signal, not by selectively filtering noise.
- **Turnover/cost:** all strategies are below the 0.30 L1 cap; average one-way turnover
  ranges 0.025–0.148. Annual cost drag is 0.06–0.35%. Turnover differences are therefore
  not the source of the ranking, though this is a common cap, not exact ex-post matching.

### 4.5 What would change the verdict

The primary negative result is specific to (a) a 2019–2026 test path dominated by US
mega-cap concentration where 1/N was hard to beat, (b) a low-signal 50-stock cross-section,
and (c) an early-stopped MSE baseline that shrinks forecasts nearly to zero. It does not
show that DFL is useless when forecasts have genuine skill, when the universe is
survivor-free, or when the portfolio objective includes liabilities/benchmark-relative
constraints. Those are the replications that would change the decision.

## 5. Alternatives and counter-case

The strongest counter-case is that the pre-registered plug-in comparator is effectively
untrained: early stopping selected epoch 1, so the MSE net sits at initialization scale and
plug-in MVO is essentially a covariance-driven low-volatility portfolio. A competent
separable pipeline using ridge or an overfit-then-shrunk MLP would be a stronger status quo;
exploratory ridge (Sharpe 0.661) and 400-epoch MSE (0.773) plug-ins beat the untrained
plug-in pointwise but still trail 1/N (0.865). The fair conclusion is therefore narrower:
the pre-registered *adaptive conformal* architecture fails, its learned radius is constant,
and this sample does not show DFL beating a well-trained plug-in—let alone 1/N.

A second counter-case is that any DFL advantage is a single-path artifact or comes from
higher risk/turnover that the common cap does not neutralize. Counter-metrics, common
turnover cap, subperiod robustness, and the paired bootstrap address this; none substitutes
for seed replication and a survivor-bias-free, multi-market replication.

## 6. Uncertainty and limitations

- **Survivorship and vendor adjustment.** Absolute Sharpes are inflated; Yahoo Finance
  adjusted close has not been audited against CRSP/WRDS. The universe requires complete
  2002–2026 history, which is look-ahead in universe construction.
- **One path, 94 months.** Bootstrap intervals assume approximate stationarity. Regime
  shift (2019–2026 includes COVID, 2022 drawdown, and a 2023–2025 mega-cap rally) limits
  external validity.
- **Weak plug-in comparator.** Training-tail early stopping selected epoch 1, so the
  pre-registered MSE net is effectively at initialization; the DFL-deterministic edge is
  against a weak comparator. Exploratory ridge (Sharpe 0.661) and 400-epoch MSE (0.773)
  plug-ins beat it pointwise but still trail 1/N (0.865).
- **Disclosed test-set peek in A1.** A ridge feature-alignment diagnostic inspected test
  R² (≈0.04%) before the early-stopping amendment. It was not a strategy metric and did not
  select the final model, but it means “no test metric was read” is too strong; the peek is
  disclosed in the contract and this brief, and lowers confidence.
- **Conformal target and exchangeability.** Calibration 2016–2018 and test 2019–2026 are
  not exchangeable under regime shift. The conformal set covers the projected
  realized-return residual, not the conditional mean, and realized-return noise dominates
  that residual. Coverage is marginal over the test path, not conditional on every state.
  The factor-projected set covers only five systematic directions; full-space coverage
  under the factor radius is reported and not claimed. The learned radius is constant at
  initialization, so the adaptive method is not actually tested.
- **Boundary labels and embargo.** The last training label (Jan-2016 return) is realized at
  the first calibration decision date, and the last calibration label (Jan-2019 return) at
  the first test decision date. Each is known at that decision date, so this is not
  look-ahead into the test return window, but there is no embargo between split boundary
  labels and the next split's features.
- **Partial ambiguity / DRO collapse.** Full-dimensional conformal robust MVO did not
  collapse to 1/N in this sample (effective N 14.4, Sharpe 0.671, below 1/N); it is
  conservative relative to plug-in but not the pathological equal-weight collapse.
- **Proxy for true μ.** Conformal residuals and optimism gaps use realized next-month
  demeaned returns as a noisy proxy for the conditional mean. Oracle-μ regret uses
  look-ahead returns and is an optimistic bound on ex-ante regret. The synthetic curse
  diagnostic uses an assumed forecast dispersion (0.2× return), not the fitted one.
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
and the three pre-registration amendments documented above, including the A1 ridge
diagnostic that inspected test R² before the early-stopping amendment. The static reviewer
caught the layer risk/ambiguity bug before test inspection; the independent red-team review
downgraded the “adaptive” and deterministic-DFL claims. Full record:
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
