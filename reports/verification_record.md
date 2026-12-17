# Independent Verification Record

**Verifier:** independent verifier subagent (read/run-only; no source changes).
**Date:** 2026-12-17.
**Target commit:** `c73fb98c45edd7c44086dfbfe14e2efe71247445` (`meta.git_commit` matched
HEAD at verification time; artifacts written by the final run after that commit).

## Commands and results

| Check | Command | Exit | Result |
|---|---|---|---|
| Test suite | `pytest -q` / `python -m pytest -o addopts="" -q -p no:warnings` | 0 | **25 passed**; only `nonlinshrink` deprecation warning |
| Tables | `python scripts/make_tables.py` | 0 | PASS; wrote `reports/generated_tables.md`; hashes of `reports/*.md` unchanged |
| Git metadata | `git rev-parse HEAD`; `git status --short` | 0 | `meta.git_commit = c73fb98…` matches HEAD; commit 20:41:34, run 20:52:20 |
| Strict JSON | parse `artifacts/results.json` rejecting NaN/Infinity | 0 | PASS; no non-finite leaves |
| Splits | inspect `meta` | 0 | train 132 / calib 36 / test 94; 50 assets |
| Performance consistency | compare `performance.csv` to `results.json` | 0 | PASS; 15 strategies; max abs diff `3.55e-15` |
| Monthly returns | inspect `monthly_net_returns.csv` | 0 | PASS; 94 rows × 16 cols; dates 2019-01-31..2026-10-31; 0 non-finite |
| Weight constraints | inspect `weights.npz` | 0 | PASS within solver tolerance: max `|sum(w)-1| = 6.07e-13`; max weight `0.1000000070`; max L1 turnover `0.3000004941` vs cap 0.30; min weight `-4.19e-9` (solver noise) |
| Net return reconstruction | recompute from `weights.npz` + `panel.npz` | 0 | PASS; max abs diff `1.78e-15` |
| Config / no dry run | inspect `meta` and grep for dry-run/debug markers | 0 | PASS: `mse_epochs=400`, `dfl_epochs=15`, `dfl_patience=4`, `n_bootstrap=20`, `n_perturb=5`, `perturbation_scale=0.2`; no dry-run markers |

## Recomputed Sharpe ratios

| Strategy | Recomputed | CSV/JSON | Abs diff |
|---|---:|---:|---:|
| equal_weight | 0.8652078512 | 0.8652078512 | 0.00e+00 |
| mvo_plugin | 0.6219375911 | 0.6219375911 | 1.11e-16 |
| dfl_deterministic | 0.6416229807 | 0.6416229807 | 0.00e+00 |
| dfl_adaptive_calibrated | 0.6083250385 | 0.6083250385 | 0.00e+00 |

## Minor findings (non-blocking)

1. `oracle_mu` in `results.json` lacks five optional fields
   (`avg_turnover_l1`, `avg_cost_pct_month`, `ann_cost_drag_pct`, `avg_risk_penalty_pct`,
   `avg_effective_n`), so those cells are blank/NaN in `performance.csv`. This is by code
   design and affects only the labeled look-ahead oracle.
2. Solver tolerance allows tiny negative weights (`-4.19e-9`); all constraints hold within
   1e-4 and tests pass at 1e-6.
3. Uncommitted changes at verification time were artifacts, reports, and helper scripts;
   `src/calibrated_allocation/` was clean at HEAD.

## Not verified by the verifier

- Did not re-run `scripts/run_experiment.py` (expensive); it verified consistency against
  the saved panel and artifacts instead.
- Did not re-run `scripts/make_claim_matrix.py` (to avoid overwriting manual report edits).
- Did not independently audit data provenance beyond the repository tests.

**Overall: PASS** on all requested verification checks.
