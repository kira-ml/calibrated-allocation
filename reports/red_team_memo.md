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
3. **MSE baseline fairness.** Training-tail early stopping selected epoch 1, and refit
   applied one AdamW step from random initialization (`mse_first == mse_final = 47.32`).
   The 0.04% prediction dispersion is initialization scale, not learned shrinkage; the
   pre-registered plug-in is effectively an untrained network, not a competent trained
   comparator. An overfit 400-epoch MSE baseline and a ridge baseline were run as
   exploratory diagnostics: they beat the untrained plug-in pointwise (Sharpe 0.773 and
   0.661) but both still trail 1/N (0.865). The REJECT is for the pre-registered adaptive
   architecture, not a claim that DFL loses to every competent plug-in.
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
   illustrative synthetic DGP, both of which are explicitly non-confirmatory.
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

**Independent verdict: PASS — the REJECT verdict survives; mislabels and the untrained
comparator do not overturn it.** The independent reviewer confirmed headline numbers match
artifacts (0.865/0.861/0.816/0.763/0.622/0.642/0.608; ΔSharpe −0.014 [−0.221, 0.167];
+0.020 [0.005, 0.037]; coverage 0.968; optimism −0.20/−6.39/+6.19), verified `||B w||₂ ≡
||L'w||₂` and projected Mahalanobis ≡ pseudoinverse norm, full-risk `R` consistency in
training/inference, point-in-time features, drift-adjusted cost, exact conformal order
statistic, and found no metric gaming or test-set tuning.

**Findings and required edits, all addressed in the brief/matrix:**

1. **“Adaptive” radius is constant at initialization (high).** `ScaleNet` initializes at
   `sqrt(5)*1.5 = 3.354` with zero final-layer weight; raw calibration radius 3.355; final
   yearly means 3.715–3.725; adaptive ≡ fixed factor robust (ΔSharpe 0.000). H3’s own
   disconfirmer is met. **Edit applied:** C4 now says coverage of realized-return residual
   is supported but adaptation is rejected; headline renamed fixed factor-projected
   conformal.
2. **DFL-deterministic edge is exploratory and multiplicity-fragile (high).** The nominal
   CI excludes zero (two-sided p ≈0.012), but it is 1 of 11 unadjusted contrasts
   (Bonferroni threshold 0.0045), DFL had 3 AdamW steps against an effectively untrained
   comparator, and no seed variance is measured. **Edit applied:** “statistically
   detectable” removed; C2 downgraded to nominal/exploratory; the literal ADOPT clause and
   the reason for overriding it are stated.
3. **Conformal coverage target is realized-return residual, not conditional mean
   (medium).** Score uses `y − μ̂` with return covariance; return noise (~6.2%) dominates
   forecast scale (~0.04%), so μ* coverage is not tested. **Edit applied:** all coverage
   descriptions now say realized-return residual; derived guarantee is limited to that
   residual under exchangeability.
4. **Boundary label overlap / A1 ridge provenance (medium).** The last train target
   (Jan-2016 return) and last calibration target (Jan-2019 return) are realized at the
   next split’s first decision date; they are known at that date, so no post-decision
   information enters, though there is no embargo. The A1 ridge check inspected test R²
   ≈0.04% (not 0.4%) and was a disclosed test-set peek. **Edit applied:** boundary timing
   and A1 peek disclosed in brief/contract; 0.4% corrected to 0.04%.
5. **MSE baseline is effectively untrained (medium).** Early stopping selected epoch 1;
   `mse_first == mse_final`; the 0.04% dispersion is initialization scale, not learned
   shrinkage. **Edit applied:** brief now calls the comparator weak/effectively untrained;
   stronger exploratory plug-ins (ridge 0.661, overfit MSE 0.773) beat it pointwise but
   still trail 1/N (0.865). The claim is narrowed to the pre-registered adaptive
   architecture, not DFL versus any competent plug-in.
6. **Synthetic DGP is illustrative, not calibrated (medium).** Assumed forecast dispersion
   0.2× return is ~31× the fitted early-stopped scale, so 99.3% illusory is an artifact of
   the DGP. **Edit applied:** C10/brief relabeled illustrative; overfit-MSE diagnostic is
   the real-data illustration. Overfit “17.29%/yr” is gross `μ̂'(w−w_eq)`, not net of
   risk/cost; brief labels it predicted gross gain.

**Strongest residual objection.** “One positive secondary comparison comes from 3 gradient
steps of an untrained net; there is no unbiased trained plug-in comparator.” The REJECT
stands, but the work does not establish that DFL loses to a competent plug-in MVO; it
establishes that the adaptive conformal architecture fails, the radius is constant, and
even stronger exploratory plug-ins fail to beat 1/N. **Not verified:** seed-replication
variance, Holm-adjusted p-values across all contrasts (computed approximately), and a
survivor-free replication.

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

---

## v0.4 Independent Red-Team Audit (2026-12-18)

A second independent red-team audit targeted the v0.4 implementation overlay after the
first full run. The audit checked mathematical correctness, look-ahead, impact units,
statistical claims, provenance, tests, and report/README wording. It found no look-ahead
leak, no unit mismatch, and no constraint violation, but issued six findings and returned
**PASS WITH REQUIRED EDITS**. Edits applied before the final rerun:

1. **Combined-policy attribution (high).** The overlay QP mixes sector caps with
   cost/impact-aware damped tracking; 1/N and HERC change slightly despite no cap binding,
   and tracking weight 100 was raised from 10 after a single-seed smoke check. **Applied:**
   report/summary/README now call the overlay a new combined QP policy, disclose the
   smoke-stage tracking choice, note that 1/N/HERC changes are tracking/cost effects, state
   that attribution to sector caps alone is not identified, and register the absence of a
   pure-projection/cap-disabled decomposition as a limitation. No causal cap-only claim is
   made; release remains exploratory.
2. **Post-trade-only cap vs pre-trade drift (high).** Compliance was only measured on
   post-trade rebalance weights. **Applied:** pre-trade exposure (`prev @ G`) diagnostics
   were added to `v4.py`, `sector_exposure.csv`, results, and the report; current numbers
   are mean pre-trade breach frequency 0.548 and maximum pre-trade sector 0.308 (Michaud),
   with the 5.8 pp maximum excess below the 14 pp phase budget. Report/summary/README now
   describe a post-trade rebalance-date cap, not pathwise intra-month compliance, and note
   that larger breaches would phase over multiple rebalances.
3. **Uncalibrated eta / Almgren-Chriss wording (high).** `eta=0.10` is a free coefficient
   and the 0.5 factor is a modeling convention, not a calibrated execution estimate.
   **Applied:** removed the Almgren-Chriss equivalence wording; document eta as an
   uncalibrated quadratic temporary-impact proxy; added `eta` sensitivity grid
   `{0.1,0.5,1.0,2.5}` at $1bn and $10bn (`impact_sensitivity*.csv`, report table). At
   eta=1.0 maximum drag is ~1.28%/yr at $1bn and ~12.76%/yr at $10bn (base), with
   ridge-factor base Sharpe -0.166 at $10bn; capacity conclusions are now explicitly
   parameter-dependent and fixed-policy.
4. **Dirty provenance and decorative sector CSV (medium).** The first run was on a dirty
   tree, and `sector_map.csv` was hashed but unread. **Applied:** `v4.py` now loads
   `data/sector_map.csv` via `load_sector_map` and asserts equality with
   `config.SECTOR_BY_TICKER` for the universe; manifest inputs include it; results meta
   records git state; final artifacts were regenerated off-tree on committed source
   `f67a509` with `git.dirty=false`, 15 outputs and 7 input hashes, then copied into
   `artifacts/v4/`.
5. **Bootstrap p-values, deterministic cost contrast, and table caption (medium).**
   **Applied:** report caption now distinguishes the Sharpe of the seed-averaged monthly
   return series from the standard deviation of per-seed Sharpes; report bootstrap table
   shows only overlay-vs-base-impact with explicit percentile-tail/not-null-centred and
   correlated-strategy caveats; the deterministic base-impact-vs-linear contrast is noted
   as accounting and excluded from the inferential table (kept in CSV). No formal p-value
   claim is made.
6. **Test/validator gaps (medium).** **Applied:** added a real 9-sector >14 pp breach test,
   expanded artifact test to recompute overlay/base-linear returns and Sharpes from saved
   weights and panel and verify drift identity, added pre-trade summary assertions, updated
   `validate_result_artifacts` for v4 and called it from CLI validate, fixed the synthetic
   sector-capacity comment, and changed turnover violation reporting to a count; 45 tests
   pass.

**Post-edit follow-up:** a follow-up audit found a latent missing `from pathlib import Path`
import in `load_sector_map` (default calls worked because `Path` was not evaluated for
`path=None`, but explicit path arguments would raise `NameError`) and minor wording issues.
The import was fixed in `f67a509` with an explicit-path regression assertion, the "28% of
the 0.30 cap" wording was corrected to "0.28 inside the 0.30 cap", the unused `subprocess`
import was removed, and artifacts were regenerated off-tree on clean `f67a509`.

**Residual limitations after edits:** no pure-projection or cap-disabled decomposition was
run, so the sector-cap vs damped-tracking attribution remains unidentified; eta and ADV are
proxies, sector labels are static, capacity curves re-price fixed weights, and all results
remain exploratory on the same survivorship-biased 2019-2026 path. These are disclosed in
the report, summary, README, protocol addendum, and limitations. Release is justified as an
exploratory implementation/engineering layer only; the v1 **REJECT** adoption decision is
unchanged.

