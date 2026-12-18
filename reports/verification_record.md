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

---

## v0.4 Implementation Overlay Verification (2026-12-18)

**Verifier:** independent verifier subagent (read/run-only; no source changes), with a
second red-team audit and a final re-verification after fixes. **Final target:** artifacts
generated off-tree on clean source commit `f67a509f9a0ee2a6edb64587cfeb3f425a7447bb`
(`git.dirty=false`) and copied into `artifacts/v4/`; working tree docs were updated after
generation without changing artifact hashes.

| Check | Result |
|---|---|
| `python -m pytest -q` | PASS, **45 tests**; only `nonlinshrink` deprecation warning |
| `validate --artifacts artifacts/v4` and `artifacts/v3` | PASS for both; v4 schema helper runs; 15/15 final v4 outputs and 13/13 v3 outputs match independent SHA-256 recomputation; strict JSON (reject NaN/Infinity) passes for results/environment/manifest |
| v4 schema/meta | `profile=v4-implementation-overlay`, 3 seeds (`20261217-20261219`), 20 strategies, 94 test months, runtime 453.076 s, `v3_manifest_verified=true` (13 outputs), `meta.git.dirty=false`, `git_commit=f67a509...`; 6 `input_sha256` entries match; 7 manifest inputs match including `data/sector_map.csv` |
| Sector map / latent bug fix | v4 loads `data/sector_map.csv` via `load_sector_map` and asserts equality to `config.SECTOR_BY_TICKER` for the universe; explicit-path regression assertion passes after adding missing `from pathlib import Path` in commit `f67a509` |
| Overlay weights (60 arrays, 96x50) | zero constraint violations: max `abs(sum-1)=1.0e-11`; min weight `-1.79e-11`; max weight `0.1000000000136`; max L1 turnover `0.3000000010388` vs 0.30 cap (excess 1.04e-9); post-trade test sector max `0.2500000001204`; pre-trade drift mean breach frequency `0.547517730`, max sector `0.308238995` |
| Independent Sharpe/return recomputation | final artifacts: 1/N overlay `0.874374825`, Michaud `0.871560452`, plug-in MVO `0.691179089`, DFL adaptive `0.693098144`, DFL ACI `0.692926795`; all 60 strategy x variant rows match (Sharpe max abs diff 0; other metrics <=3.6e-15); monthly net/gross/turnover/impact identity max errors <=1.8e-15 |
| Overlay deltas / Holm | `overlay_vs_base_impact` Delta Sharpe +0.007080 to +0.100129; minimum Holm p=0.2600; zero Holm p<0.05. Deterministic `base_impact_vs_base_linear` rows retain mechanical p=0 in CSV and are labeled accounting, not inferential |
| Impact sensitivity | Independent recompute matches `impact_sensitivity.csv`: eta=1 base max drag 1.2756% at $1bn and 12.7563% at $10bn; overlay 1.0181% / 10.1805% |
| Panel / ADV / sector map | `panel.npz` byte-identical to HEAD blob; ADV 262x50 finite/positive and equals raw trailing 63-day median recomputation (max relative diff 0.0); sector map matches config for all 50 tickers |
| Report consistency | all 11 Markdown tables matched CSVs/JSON with 0 mismatches (feasibility, performance, detail, post-trade/pre-trade sector, bootstrap, impact grid, two ridge-factor sensitivity tables, two capacity tables); wording corrected to "0.28, inside the 0.30 cap" |
| Orchestrator/CI | `scripts/run_all.py` defaults v4 with per-profile outputs; CLI default v4; quick v4 smoke/validate passes and validates the 15-output manifest |

**Audit trail and residual caveats:** the first full run (242.7 s, 13 outputs) was audited
and superseded after the independent red-team required claim downgrades and diagnostics
(pre-trade drift, eta sensitivity, attribution/tracking disclosure, honest bootstrap
captions, sector CSV loading, validator/tests). A follow-up audit caught a latent missing
`Path` import for explicit sector-map paths (default calls were unaffected); fixed in
`f67a509` with a regression test and final clean rerun at 453.1 s. Residual limitations are
disclosed in the report/summary/protocol addendum: no pure-projection/cap-disabled
decomposition, post-trade rebalance-only cap, uncalibrated eta/ADV proxies, static sector
labels, fixed-policy capacity curves, same survivorship-biased 2019-2026 path, no external
replication of v4, and v1 **REJECT** remains controlling.

**Overall: PASS** on all final v0.4 verification checks.

