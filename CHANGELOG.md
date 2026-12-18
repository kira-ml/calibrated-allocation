# Changelog

## 0.4.0 — Financial-implementation development release

### Added

- **Sector-concentration layer:** static GICS-like sector map read from
  `data/sector_map.csv` (checked against `config.SECTOR_BY_TICKER`), one-hot exposure
  matrix, and a 25% cap enforced post-trade at each rebalance with a 14 percentage-point/
  month aggregate over-cap phase-in (`implementation.py`). Minimum compliance turnover
  (2 x reduction <= 0.28) stays inside the existing 0.30 L1 turnover cap; infeasible
  cap/budget designs fail early. Pre-trade drift exposure is reported separately because
  the cap is not pathwise intra-month.
- **Feasibility diagnostic:** lower-bound minimum L1 turnover to satisfy a 25% sector cap
  for every saved v3 strategy (`min_sector_compliance_turnover`), documenting why a hard
  cap is incompatible with the 0.30 turnover cap in 8.5-56% of months for concentrated
  policies.
- **Liquidity and market-impact proxy:** separate point-in-time trailing 63-trading-day
  median-dollar-volume table (`data/processed/adv_usd.npz`, leaving `panel.npz`
  byte-identical) with alignment validation; convex quadratic temporary-impact proxy
  `0.5 * eta * sigma_i * (AUM/ADV_i) * dw_i^2` with uncalibrated `eta=0.10`, eta
  sensitivity grid `{0.1, 0.5, 1.0, 2.5}` (`impact_sensitivity*.csv`), and fixed-policy
  capacity curves across 0.1-10bn USD (`implementation.py`).
- **Constraint-aware overlay:** QP that tracks saved v3 targets (quadratic tracking weight
  100, raised from 10 after a disclosed single-seed smoke diagnostic) while pricing 10 bps
  linear cost and temporary impact under box, turnover, and phase-in sector constraints
  (`solve_constrained_overlay`), with post-solve feasibility validation via the solver
  hierarchy. It is a new combined policy, not pure projection; attribution is discussed
  in the report and summary.
- **v4 profile (`--profile v4`, default):** verifies the saved v3 manifest before use,
  runs 20 strategies x 3 seeds, writes `artifacts/v4/` with overlay weights, seed and
  seed-averaged performance, post/pre-trade sector exposure, capacity curves, impact
  sensitivity, paired moving-block bootstrap contrasts with descriptive Holm adjustment,
  automatic report, environment, and 15-output SHA-256 manifest. `reporting_v4.py`
  generates the report; CLI `validate` checks the ADV table, v4 schema, and accepts
  `overlay_weights.npz`.
- **Tests:** impact unit/formula checks, phase-in feasibility, real 9-sector >14 pp breach
  handling, overlay constraint checks, config infeasibility rejection, ADV alignment, v4
  artifact recomputation of returns/Sharpes/drift, schema, and updated CLI/version checks
  (45 tests).

### Changed

- Default CLI and `scripts/run_all.py` profile is `v4`; `scripts/run_all.py` supports
  per-profile default outputs and validates v4 artifacts.
- `data.py` builds/loads the separate ADV table; `build_dataset()` rebuilds both panel
  and ADV; `diagnostics.seed_summary` accepts grouping columns.
- Version `0.4.0`; CI runs Ubuntu/Windows tests plus quick v3 and v4 smoke runs.

### Preserved

- v1 confirmatory artifacts and the REJECT adoption verdict remain controlling. v2/v3
  development artifacts and `data/processed/panel.npz` are byte-identical/unmodified.
  v4 is exploratory on the same frozen 2019-2026 test path and is not fresh confirmation.

## 0.3.0 — Research-grade development release

### Added

- **Statistical factor risk model:** `covariance.factor_covariance` (top-k systematic PCA
  plus diagonal residual), `effective_rank`, and strategies `minvar_factor`,
  `mvo_ridge_factor`.
- **Shift-aware conformal inference:** time-decay weighted conformal CQR
  (`calibrate_weighted_adaptive_radius`) and causal online Adaptive Conformal Inference
  (`online_aci_radius`), with strategies `dfl_adaptive_weighted` and `dfl_adaptive_aci`.
- **Multiple-testing-aware Sharpe inference:** `probabilistic_sharpe_ratio` and
  `deflated_sharpe_ratio` (Bailey–López de Prado), reported for all v3 strategies.
- **Solver hardening:** Clarabel-primary conic/QP hierarchy, OSQP QP fallback, SCS final
  fallback, and primal feasibility validation (`_solve_and_get`).
- **v3 profile:** 20 strategies, 3 seeds, factor-risk diagnostics, weighted/Mondrian/ACI
  coverage comparison, PSR/DSR table, automatic report and manifest
  (`artifacts/v3/`).
- **Tests:** factor covariance, weighted conformal quantile, online ACI causality,
  PSR/DSR, and solver fallback (36 tests total).

### Changed

- Default CLI/orchestrator profile is `v3` (`--profile v1|v2|v3`).
- Version `0.3.0`; CI quick smoke runs v3 on Ubuntu.

### Preserved

- v1 confirmatory artifacts and v2 development artifacts remain untouched. v3 is
  exploratory on the same frozen 2019–2026 panel/path.

## 0.2.0 — Flagship development release

### Added

- **CLI and packaging:** `calibrated-allocation` console command (`info`, `validate`,
  `run --profile v1|v2`), `python -m calibrated_allocation`, and `scripts/run_all.py`
  one-command workflow with optional data refresh and test execution.
- **v2 development profile** (`--profile v2`, writes `artifacts/v2/` by default, keeping
  the v1 confirmatory artifacts untouched):
  - ridge plug-in comparator with training-tail alpha selection;
  - state-dependent scale-head pre-training by pinball regression;
  - Mondrian volatility-regime adaptive conformal multipliers;
  - multi-seed replication with mean/std/min/max aggregation;
  - proportional cost sensitivity (0/5/10/20/50 bps);
  - subperiod robustness and Holm-adjusted block-bootstrap contrasts;
  - automatic Markdown report, SHA-256 manifest, and environment capture.
- **Validation:** `validation.py` checks panel shapes, finiteness, date ordering,
  demeaned targets, covariance symmetry, and positive definiteness; CLI validates
  artifacts and strict JSON.
- **Diagnostics module:** bootstrap p-values, Holm adjustment, cost sensitivity,
  subperiod robustness, and seed summaries with unit tests.
- **Flagship tests:** new tests for validation, scale quantile pre-training, ridge
  baseline, Mondrian conformal calibration, diagnostics, manifest, and CLI.
- **CI:** GitHub Actions workflow running tests on Ubuntu and Windows, plus a quick v2
  smoke run on Ubuntu.
- **Provenance and docs:** `CHANGELOG.md`, manifest/environment artifacts, updated README
  with v0.2 workflow, commands, and development-profile results.

### Changed

- `pyproject.toml` version `0.2.0`; added console script entry point and dev extra.
- `models.train_dfl` accepts optional initial scale-head state; existing v1 calls remain
  backward-compatible.
- README version badge and test count updated; repository is public.

### Preserved

- All v1 pre-registered artifacts, reports, and decision remain intact and continue to be
  the confirmatory evidence. v2 runs are explicitly labeled exploratory/development until
  replicated on a fresh holdout or universe.

## 0.1.0 — Initial research release

- 50-stock US large-cap point-in-time panel, differentiable SOCP/QP portfolio layer,
  DFL deterministic and adaptive variants, conformal factor ambiguity, 14 strategies,
  pre-registered 94-month test, negative-result research brief, verifier and red-team
  records, and clean-environment reproducibility check.
