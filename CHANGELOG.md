# Changelog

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
