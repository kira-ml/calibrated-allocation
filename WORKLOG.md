# Worklog

## 2026-12-18 — Session 5: v0.4 financial-implementation overlay

**Goal:** advance the platform beyond v0.3 with the missing financial-implementation layer
(hard sector-concentration caps, liquidity/ADV capacity curves, convex temporary impact,
constraint-aware overlay of verified v3 policies) while preserving v1/v2/v3 evidence and
keeping all new work explicitly exploratory on the same 2019–2026 path.

**Design fixed before the full run (`reports/v4_development_protocol.md`):**
- Saved v3 manifest verified before loading `results.json`/`weights.npz`; test grid matched
  to frozen split (2 warm-up months + 94 test months).
- Static coarse GICS-like sector map (`data/sector_map.csv`); 25% core sector cap with
  14 pp/month aggregate over-cap reduction so minimum compliance turnover ≤0.28 < 0.30 L1
  turnover cap; infeasible cap/budget designs rejected up front.
- ADV stored separately in `data/processed/adv_usd.npz` (trailing 63-day median
  adjusted-close × reported-volume proxy; `panel.npz` stays byte-identical).
- Quadratic temporary impact `0.5*eta*sigma_i*(AUM/ADV_i)*dw_i^2`, `eta=0.10`, reference
  `$1bn`, AUM grid `$0.1–10bn`; overlay QP tracking weight 100 (raised from 10 after
  single-seed smoke showed weak fidelity; disclosed in protocol), 10 bps cost, box,
  0.30 L1 turnover, phase-in sector bounds; solver hierarchy + post-solve feasibility.
- 20 strategies × 3 seeds, paired moving-block bootstrap (2000 resamples, block 6),
  Holm within each 20-strategy contrast family; 44 tests; CI quick v3/v4 smoke.

**Full 3-seed v4 run (exit 0, 242.7 s, 94 test months, 5,760 overlay solves):**
- Manifest 13/13 outputs verified; overlay turnover violations 0 (max L1 0.300000001);
  test-month sector breach frequency 0; phase/cap bound binds in 82.3% of test
  strategy-months (95–100% for concentrated policies).
- Base v3 policies breach 25% in mean 83.3% of test months; lower-bound compliance L1
  >0.30 in 10–56% of months for concentrated strategies → motivates phase-in.
- Overlay vs impact-priced base ΔSharpe +0.007 to +0.100 (median +0.086); all 20 positive
  pointwise but zero Holm-significant (raw p<0.05 only HRP 0.013 / BL 0.047 / plug-in
  0.049; Holm 0.260–0.893). 1/N remains top overlay Sharpe 0.874, just above Michaud 0.872;
  DFL adaptive ~0.693. v1 REJECT stays controlling; sector-cap gain is path-specific.
- Impact at $1bn small (max drag 0.13%/yr base, 0.10% overlay); at $10bn up to 1.28%/yr;
  ridge-factor base Sharpe 0.627→0.555 from $1bn→$10bn (overlay 0.681→0.624); 1/N 0.865→0.865.
- Docs/artifacts: `artifacts/v4/` (report, results, 13-output manifest, tables, overlay
  weights), `reports/v4_development_protocol.md`, `reports/v4_development_summary.md`,
  README/CHANGELOG/CITATION/pyproject v0.4.0; panel.npz unchanged.
- Tests: 44 passed; CLI validate passed for v4; final quick v4 smoke passed.

**Next:** incorporate independent verifier/red-team findings, update verification/red-team
records and WORKLOG, commit/push/tag/release v0.4.0. No fresh confirmatory claim; next
confirmatory step requires a fresh universe/holdout with point-in-time GICS/tape data and
constrained retraining.

## 2026-12-18 — Session 4: Research-grade v0.3 upgrade

**Goal:** deepen mathematical/statistical rigor and quant-finance reliability beyond v0.2
without overwriting v1 confirmatory or v2 development artifacts.

**Implemented:**
- Statistical factor covariance (PCA top-k + diagonal residual), effective-rank diagnostics,
  factor-risk strategies `minvar_factor`, `mvo_ridge_factor`.
- Shift-aware conformal: exponentially weighted CQR (`dfl_adaptive_weighted`) and causal
  online ACI (`dfl_adaptive_aci`).
- Probabilistic Sharpe Ratio and Deflated Sharpe Ratio (Bailey–López de Prado) for 20
  v3 strategies.
- Solver hardening: OSQP-first QP, Clarabel/SCS hierarchy, feasibility validation with
  final fallback.
- `v3.py` 20-strategy, 3-seed development profile, automatic report/manifest; CLI default
  now v3; `run_all.py` default v3; CI Ubuntu/Windows smoke now v3.
- 36 tests (4 new v3 quant tests); version 0.3.0; CHANGELOG/README/CITATION updates.

**Full 3-seed v3 run (exit 0, 2250 s):** seed-averaged Sharpe: 1/N 0.865, Michaud 0.861,
HERC 0.816, HRP 0.763, robust full 0.670, ridge+factor 0.635, ridge 0.631, minvar+factor
0.620, DFL deterministic 0.620, DFL adaptive+ACI 0.611, DFL adaptive pooled 0.609, plug-in
0.607. Online ACI improved factor coverage mean 0.830→0.911 (seeds 0.702/0.904/0.883 pooled
vs 0.798/0.968/0.968 ACI) causally; weighted CQR equaled pooled; Mondrian mean 0.848. No
Holm-significant DFL contrast; PSR/DSR top for Michaud/1/N. Full report:
`artifacts/v3/report.md`; summary: `reports/v3_development_summary.md`.

**Notes:** solver hierarchy reordered to Clarabel primary with OSQP QP fallback for speed;
v3 manifest 13 outputs verified; full run provenance dirty on a619a81 (recorded in manifest).
**Next:** final tests/CLI/validate, commit/push/tag/release v0.3.0. v3 exploratory only.

## 2026-12-17 — Session 3: Flagship v0.2 upgrade

**Goal:** elevate the initial research prototype to a modular, production-grade flagship
while preserving v1 confirmatory artifacts and purpose.

**Weaknesses assessed:** monolithic v1 runner; no CLI/orchestrator; weak early-stopped MSE
comparator; constant radius head; realized-return residual coverage not conditional-mean;
single seed; no multiplicity adjustment or cost sensitivity; no manifest/hash provenance;
manual reports; no CI.

**Implemented:**
- Validation, provenance, diagnostics, auto-reporting, CLI, `scripts/run_all.py`.
- v2 development profile in `v2.py`: Ridge comparator, quantile-pretrained state-dependent
  radius, Mondrian regime conformal multipliers, multi-seed, cost/subperiod sensitivity,
  Holm-adjusted bootstrap, auto report, SHA-256 manifest/environment, 16 strategies.
- `artifacts/v2/` output isolated from frozen v1 `artifacts/`.
- 32 tests; CI workflow Ubuntu/Windows; CHANGELOG; README v0.2 sections.

**Full 3-seed v2 run (exit 0, 1332 s):** seed-averaged Sharpe: 1/N 0.865, Michaud 0.861,
HERC 0.816, HRP 0.763, robust full 0.670, ridge plug-in 0.631, DFL det 0.620, DFL adaptive
0.609, Mondrian 0.608, plug-in 0.607. All v2 contrasts non-significant after Holm (adaptive
vs plugin +0.002, p_Holm 1.0; det vs plugin +0.013, p_Holm 0.872). State-dependent radius
now varies (raw CV 0.24–0.40) but factor coverage fell to 0.702/0.904/0.883 across seeds
(Mondrian 0.745/0.883/0.915), an important conformal-shift failure. Full report:
`artifacts/v2/report.md`; summary: `reports/v2_development_summary.md`.

**Checks:** 32 tests pass; `scripts/run_all.py --quick` exit 0 (validate → v2 quick →
manifest verify → pytest); v2 manifest 12 outputs verified; README links valid.

**Next action:** inspect/final commit and push to public repo; no new confirmatory claim.

## 2026-12-17 — Session 2: README + reproducibility hardening

**Goal:** make the project accessible, visually clear, and runnable by external
researchers from a clean environment.

**Changes:**
- Rewrote `README.md` around the research question, value, architecture, headline results,
  method, reproducibility, artifacts, limitations, verification, and citation.
- Added `assets/architecture.svg` (end-to-end diagram), `assets/headline_results.png`
  (four-panel results summary generated from committed artifacts), and
  `scripts/make_readme_assets.py`.
- Added `LICENSE` (MIT) and `CITATION.cff`.
- Added `threadpoolctl` pin to `requirements.txt`/`pyproject.toml`; completed project
  dependencies (`yfinance`, dev pytest extra).
- Verified clean virtual-environment install from documented commands: 25 tests pass,
  imports work, `make_tables.py`, `make_readme_assets.py`, and `robustness.py` exit 0.
- Removed local run logs with machine-specific paths from tracked artifacts.
- Clean-copy end-to-end experiment in the fresh venv: exit 0; all 15 strategy Sharpes,
  conformal coverage values, and every numeric array in `weights.npz` matched the committed
  artifacts with **0.0 maximum difference** (deterministic report:
  `reports/reproducibility_check.md`).

**Next action:** commit, push, and make the GitHub repository publicly accessible.

## 2026-12-17 — Session 1 (final)

**Goal:** Build and evaluate Project 1: decision-focused learning through a differentiable
convex optimization layer with adaptive conformal ambiguity sets.

**Mode:** Build + empirical research. Done test: pre-registered run completed; tests and
artifact consistency verified; independent red-team review recorded; brief and claim matrix
written; final commit pushed.

**Pre-registered design (frozen in `reports/research_contract.md`):**
- 50 liquid US large caps, Yahoo Finance adjusted prices 2002-01 to 2026-11; fixed
  survivor universe selected by 2003–2004 dollar volume.
- Train 2005–2015 (132 months), calibration 2016–2018 (36), test 2019-01 to 2026-10 (94),
  two warm-up months.
- Full-risk cost-aware SOCP layer (`gamma=0.05` percent units, 10 bps, 10% cap, 0.30 L1
  turnover cap), factor-projected conformal ambiguity (k=5), DFL deterministic and DFL
  adaptive, plus 1/N, MinVar LW linear/nonlinear/RMT, HRP, HERC, Black–Litterman, Michaud,
  plug-in MVO, fixed robust full/factor.

**Pre-test amendments (all before any test metric was read):**
- A1: MSE training-tail early stopping (last 24 months of train) after in-sample overfit.
- A2: Static review found layer used factor ambiguity shape as risk; separated full risk
  `R` and compact factor `B`; conformal exact order statistic; drifted pre-trade turnover;
  BL perturbation fix; chunked DFL with training-tail early stopping.
- A3: compute-budget reparameterization and caps: max 15 DFL epochs/patience 4, 20
  Michaud resamples, 5 perturbation draws (scale 0.2×RMSE).

**Final run:** commit `c73fb98` (core code), completed 2026-12-17 20:52. Artifacts written
by that run; final report/artifact commit follows.

**Key results (observed, 94 test months, net):**
- Primary DFL adaptive vs plug-in: ΔSharpe −0.014, 95% CI [−0.221,+0.167], P(>0)=0.453;
  Δann excess +0.09%, CI [−2.37,+2.66].
- DFL deterministic vs plug-in: ΔSharpe +0.020, CI [+0.005,+0.037], P=0.994; small,
  secondary, but both below 1/N.
- Sharpe: 1/N 0.865, Michaud 0.861, HERC 0.816, HRP 0.763, robust full 0.671, DFL-det
  0.642, plug-in 0.622, DFL-adaptive 0.608, MinVar LW 0.555.
- Conformal factor coverage 96.8% (above nominal); full-space coverage under factor radius
  0%; radius nearly constant; adaptive ≡ fixed factor robust (ΔSharpe 0.000).
- Overfit-400 MSE bonus diagnostic: predicted gain 17.29%/yr vs realized 0.09%/yr (99.5%
  illusory); Sharpe 0.773 < 1/N. Synthetic ρ=0.005: 99.3% of claimed gain illusory.
- Verdict: REJECT adoption of adaptive conformal DFL; inferential primary result
  inconclusive (CI spans zero, point negative). Prefer 1/N/Michaud/HERC in this universe.

**GitHub:** https://github.com/kira-ml/calibrated-allocation (private), branch `main`.

**Independent verification and red-team:** verifier PASS (25 tests, strict JSON, artifact
consistency, weights constraints, Sharpe recomputation). Independent red-team verdict PASS
for REJECT but required downgrades: adaptive radius constant at initialization; DFL-det
edge exploratory/multiplicity-fragile and against an effectively untrained plug-in;
conformal coverage is for realized-return residual, not conditional mean; A1 included a
disclosed test-set ridge R² peek (0.04%, not 0.4%); synthetic DGP illustrative, not
calibrated. All edits applied in the final report commit. Confidence lowered to
low-to-moderate.

**Next action:** none for this run. Extension requires a competent trained plug-in,
training-seed replication, and survivor-free point-in-time data (CRSP/WRDS); do not tune
further on this test set.
