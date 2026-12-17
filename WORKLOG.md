# Worklog

## 2026-12-17 — Session 1

**Goal:** Build and evaluate Project 1: decision-focused learning through a differentiable
convex optimization layer with adaptive conformal ambiguity sets.

**Mode:** Build + empirical research. Standard-to-high stakes: test-set result is
pre-registered and irreversible for the headline claim.

**Done test:** Reproducible pipeline runs end-to-end; tests pass; conformal coverage, net
Sharpe at matched turnover, regret vs oracle-μ, weight instability, and optimizer's-curse
decomposition are reported with claim labels; independent verifier and red-team checks run.

**State:**
- Workspace was empty. Initialized repository and cached Yahoo Finance data (50 equities,
  2002-01 to 2026-11).
- Pre-registered splits: train 2005-2015, calibration 2016-2018, test 2019-2026.
- Installed CPU PyTorch 2.14.1, CVXPY 1.7.5, CVXPYlayers 0.1.9, nonlinshrink 0.7.
- Implemented data/feature/covariance panel, convex solvers, baselines, differentiable
  layer, DFL training, conformal calibration, and metrics.
- No test-set result inspected yet.

**Next action:** Finish experiment orchestration, run tests, execute pre-registered
experiment once, inspect results, write research brief, verify independently, push.
