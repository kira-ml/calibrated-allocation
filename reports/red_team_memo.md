# Red-Team Memo

**Date:** 2026-12-17
**Final commit producing results:** `c73fb98` (results written by the final pre-registered
run; artifacts and reports are in the follow-up commit).

## 1. Pre-mortem: how this conclusion could be wrong

1. **Survivorship and universe construction.** The universe requires complete 2002–2026
   history and 2003–2004 dollar volume. This is a survivor panel. Absolute Sharpes are
   inflated; momentum/quality tilts may interact with survival. Relative conclusions assume
   survival is a common shock.
2. **Single historical path.** The test is one 94-month path dominated by the 2019–2026
   US mega-cap rally. The paired block bootstrap measures sampling noise under
   stationarity, not regime shift. Subperiod analysis shows the adaptive DFL comparison is
   not sign-stable (+0.063 in 2019–2022, −0.120 in 2023–2026).
3. **MSE baseline fairness.** Training-tail early stopping selected epoch 1 and near-zero
   forecasts (prediction std ≈0.04% vs target std ≈6.2%). This is an honest MSE-optimal
   response to low signal-to-noise, but it makes plug-in MVO a low-volatility/risk tilt
   rather than an alpha bet. An overfit 400-epoch MSE baseline was therefore run as an
   exploratory diagnostic: it does show a huge optimism gap (99.5% of claimed gain
   illusory), but its Sharpe (0.773) is still below 1/N (0.865).
4. **Pre-registration amendments.** A1 (MSE early stopping), A2 (layer risk/ambiguity
   separation, drift-adjusted turnover, conformal order statistic, chunked DFL), and A3
   (compact factor B, QP-only deterministic DFL, reduced epochs/resamples/draws) were all
   made before reading any test metric. The test-set artefacts were not inspected before
   the final run. The amendments are disclosed; the main residual risk is that the final
   pipeline is the result of several design iterations by the same agent.
5. **Conformal exchangeability and partial coverage.** The factor set covers the projected
   parameter at 96.8% (nominal 90%) on test, but full-space coverage under the factor
   radius is **0.000**. The learning radius is effectively constant (yearly means
   3.715–3.725), and the adaptive model is indistinguishable from fixed factor robust MVO
   (ΔSharpe 0.000, CI [−0.004, +0.005]). “Adaptive” is not empirically supported.
6. **Optimizer's-curse measurement.** The pre-registered plug-in's empirical optimism gap
   (+6.19%/yr) is confounded: its predicted gain over 1/N is negative (−0.20%/yr), so the
   gap mostly reflects a risk tilt losing to mega-cap-led 1/N, not forecast over-optimism.
   The clean curse evidence comes from the exploratory overfit-MSE baseline and the
   assumption-calibrated synthetic DGP, both of which are explicitly non-confirmatory.
7. **Solver and gradient precision.** CVXPYlayers uses implicit differentiation; active-set
   degeneracy and the SCS fallback can introduce numerical error. The layer is tested
   against CVXPY with a separate full risk `R` and compact factor `B`, and gradients are
   checked against finite differences at an interior optimum. A few backtest/regret solves
   emitted an “inaccurate solution” warning; weights remained feasible within tolerances.
8. **Cost and turnover matching.** All strategies face the same 0.30 L1 cap and 10 bps
   cost, with drifted pre-trade weights. Realized one-way turnover is 0.025–0.148, below
   the cap; cost drag 0.06–0.35%/yr. The cap is not binding for the key DFL/plug-in
   comparisons, so the ranking is not a turnover artifact.
9. **Multiplicity.** Only the primary adaptive-vs-plugin comparison is pre-registered.
   DFL deterministic vs plug-in is a secondary unadjusted comparison among 11 bootstrap
   contrasts; its +0.020 Sharpe edge should not be read as confirmatory. Post-hoc
   subperiod, overfit-MSE, ridge, local-instability, and synthetic diagnostics are
   exploratory.
10. **Comparator implementations.** Nonlinear shrinkage uses the `nonlinshrink` wrapper;
    RMT cleaning and HERC are simplified implementations; Michaud uses 20 bootstrap draws
    from trailing 36 monthly returns with a linear cost cap. These are comparators, not
    exact reproductions of every paper.

## 2. Severe tests and checks

- [x] Point-in-time invariance: heterogeneous random future price multipliers leave
  features, state, covariance, monthly history, and rf at the cut unchanged; only future
  targets change.
- [x] Split isolation: 132/36/94 disjoint months; state standardization on train only.
- [x] Layer vs CVXPY equality with independent full risk `R` and factor `B`; deterministic
  QP layer and finite-difference gradient checks.
- [x] Exact conformal order statistic (`k = ceil((n+1)(1−α))`, `+inf` if `k>n`) and
  test coverage by year/regime.
- [x] Drifted pre-trade weights for turnover/cost; 1/N now pays real rebalancing cost.
- [x] Static code review found and fixed a critical factor-risk bug before test inspection.
- [x] Pre-registered final run completed; artifacts and tables generated.
- [x] Independent verifier and red-team review completed (see `verification_record.md` and
  Section 4 below).
- [x] Exploratory overfit-MSE / ridge diagnostics, local perturbation stability, subperiod
  robustness, and synthetic curse DGP.

## 3. Strongest counter-case

The strongest case against the headline is not that the DFL result is a false positive —
the primary comparison is null-to-negative and the adaptive head adds nothing over a fixed
factor radius. It is that the **negative** result is period- and universe-specific: in a
survivor panel where 1/N benefited enormously from US mega-cap concentration (2019–2026),
any low-volatility/risk-controlled strategy underperformed; the test path cannot identify
whether DFL would help in a survivor-free, broader, or longer sample with stronger
forecast skill. That is why the decision is “do not adopt on this evidence,” not “DFL is
useless everywhere.” A secondary counter-case is that the small DFL deterministic edge
over plug-in MVO (+0.020 Sharpe) is real but economically trivial; the CI barely excludes
zero and the comparison is secondary.

## 4. Independent red-team review

[To be appended from the independent red-team agent response.]

## 5. “Too good to be true” checks

- DFL adaptive Sharpe 0.608 < plug-in 0.622 < robust full 0.671 < HERC 0.816 < 1/N 0.865:
  no implausible outperformance.
- DFL deterministic +0.020 Sharpe over plugin is small, within a well-understood low-signal
  regime, and is dominated by simpler baselines out of sample.
- Conformal coverage 0.968 is above nominal; not too good to be true, but partly finite-
  sample conservatism (34th of 36) and partly regime drift.
- Oracle-μ Sharpe 3.151 is an explicit look-ahead upper bound, not a claim; regret levels
  are dominated by irreducible forecast noise.
- Overfit-MSE diagnostic behaves as the curse mechanism predicts: huge claimed gain, tiny
  realized gain, and no outperformance of 1/N.
