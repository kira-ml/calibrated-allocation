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

**GitHub:** Private repository created and pushed at
https://github.com/kira-ml/calibrated-allocation (branch `main`). Commits so far:
- `d189629` Initial scaffold: data panel, convex portfolio layer, DFL training modules.
- `ea458fe` Add experiment orchestration, tests, and panel cache update (contains dry-run
  artifacts that are overwritten by the pre-registered run).

**Pre-registration:** Research contract and hypotheses frozen in
`reports/research_contract.md`; source provenance in `reports/source_log.md`; AI decision
record in `reports/ai_decision_record.md`; decisions in `DECISIONS.md`.

**Next action:** Complete single pre-registered run, inspect results, write research brief,
run controlled curse diagnostic, independent verification and red-team, push final commit.
