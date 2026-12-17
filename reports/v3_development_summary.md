# v0.3 Development Summary (Exploratory)

**Status:** exploratory/development suite on the same frozen 50-stock panel and 2019–2026
test path used by v1/v2. Not a fresh confirmatory holdout. **Artifacts:** `artifacts/v3/`
(`report.md`, `results.json`, `manifest.json`, CSV tables, `weights.npz`). **Seeds:**
20261217, 20261218, 20261219. **Runtime:** 2250.3 s.
**Run provenance:** generated from the v0.3 working tree on top of `a619a81`;
`manifest.json` records the dirty working-tree paths. The committed v0.3 code reproduces
the workflow.

## What v0.3 adds

- **Statistical factor covariance:** top-5 PCA systematic component plus diagonal residual;
  mean effective rank falls from 7.27 to 6.85 while preserving trace and PSD.
- **Factor-risk strategies:** `minvar_factor`, `mvo_ridge_factor`.
- **Shift-aware conformal calibration:** time-decay weighted CQR
  (`dfl_adaptive_weighted`) and causal online Adaptive Conformal Inference
  (`dfl_adaptive_aci`).
- **Probabilistic and Deflated Sharpe Ratios** (PSR, DSR) over the 20-strategy v3 family.
- **Solver hardening:** Clarabel-primary hierarchy with OSQP QP fallback and SCS
  feasibility fallback; post-solve primal feasibility validation.
- 20 strategies, 3 seeds, Holm-adjusted bootstrap contrasts, cost/subperiod sensitivity,
  manifest, automatic report.

## Headline v3 development results (3 seeds, 94 test months, 10 bps)

| Strategy | Sharpe | Ann. geo % | Max DD % | 1-way TO |
|---|---:|---:|---:|---:|
| 1/N | **0.865** | 17.42 | −22.45 | 0.028 |
| Michaud | 0.861 | 18.63 | −29.65 | 0.148 |
| HERC | 0.816 | 15.07 | −19.56 | 0.135 |
| HRP | 0.763 | 13.40 | −18.65 | 0.126 |
| Robust MVO, full | 0.670 | 11.50 | −17.94 | 0.095 |
| Ridge + factor covariance | 0.635 | 12.20 | −19.51 | 0.147 |
| Ridge + full covariance | 0.631 | 12.24 | −19.22 | 0.147 |
| MinVar + factor covariance | 0.620 | 10.64 | −17.60 | 0.028 |
| DFL deterministic | 0.620 | 10.74 | −17.66 | 0.032 |
| **DFL adaptive + online ACI** | **0.611** | 10.87 | −21.19 | 0.107 |
| DFL adaptive + weighted CQR | 0.609 | 10.84 | −21.03 | 0.104 |
| DFL adaptive (pooled CQR) | 0.609 | 10.84 | −21.03 | 0.104 |
| Plug-in MVO (MSE) | 0.607 | 10.56 | −17.80 | 0.032 |

## What worked and what did not

### 1. Online ACI repaired coverage materially — without look-ahead

| Seed | Pooled CQR | Mondrian | Weighted CQR | **Online ACI** | ACI q init→final |
|---|---:|---:|---:|---:|---|
| 20261217 | 0.702 | 0.745 | 0.702 | **0.798** | 1.28→1.72 |
| 20261218 | 0.904 | 0.883 | 0.904 | **0.968** | 1.51→1.20 |
| 20261219 | 0.883 | 0.915 | 0.883 | **0.968** | 1.47→1.16 |
| _Mean_ | _0.830_ | _0.848_ | _0.830_ | **_0.911_** | |

Online ACI moved mean factor coverage from **0.830 to 0.911**, close to the 0.90 nominal
target, by updating the multiplier only after each realized residual. Weighted CQR did not
change the selected multiplier in this sample (identical coverage/performance to pooled);
Mondrian helped only modestly and inconsistently. Full-space coverage under the factor
radius remained ~1.1% for every variant; this is still residual coverage, not conditional-
mean or full-parameter coverage.

### 2. Factor covariance modestly helped risk-model strategies, not enough to beat 1/N

- Ridge + factor covariance 0.635 vs Ridge + full 0.631: ΔSharpe +0.004 (CI [−0.061, +0.082],
  Holm p=1.0).
- MinVar + factor 0.620 vs MinVar LW 0.555: ΔSharpe +0.065 (CI [−0.021, +0.132], raw p=0.114,
  Holm p=1.0). Economically meaningful point estimate but not statistically decisive.
- DFL adaptive + ACI 0.611 vs pooled adaptive 0.609: ΔSharpe +0.002 (CI [−0.011, +0.013],
  raw p=0.777). Coverage improvement came without a material performance cost, but still
  far below 1/N (0.865) and ridge-factor (0.635).

### 3. No Holm-significant DFL advantage

All 10 declared bootstrap contrasts have Holm p > 0.05:
DFL adaptive vs plug-in +0.002 (95% CI [−0.165, +0.153], Holm p=1.0);
DFL deterministic vs plug-in +0.013 (CI [−0.003, +0.028], Holm p=1.0);
DFL ACI vs adaptive +0.002 (CI [−0.011, +0.013], Holm p=1.0); DFL adaptive vs ridge-factor
−0.026 (CI [−0.287, +0.220]). 1/N remains the top point estimate.

### 4. PSR/DSR do not rescue the DFL claim

Over the declared 20-strategy family, the top PSR/DSR belong to Michaud (0.991 / 0.968) and
1/N (0.990 / 0.967). DFL adaptive variants have PSR ≈ 0.958 and DSR ≈ 0.887. PSR/DSR are
computed from seed-averaged returns and are descriptive; they confirm that the high nominal
Sharpes are not solely a multiple-testing artifact, but DFL still sits below simpler
portfolio construction.

### 5. Costs and subperiods

At 50 bps, Sharpe falls to 0.539 for DFL adaptive/ACI, 0.544–0.546 for ridge variants, 0.585
for plug-in, and 0.850 for 1/N. DFL performance remains subperiod-fragile; 1/N leads in every
window. No capacity or market-impact model is included.

## Decision and limits

- **v1 confirmatory verdict remains REJECT for adoption.** v3 likewise does not support
  adopting the DFL layer over 1/N or simple ridge/factor baselines.
- v3 is a successful research-grade engineering upgrade and a refined methodological result:
  **online ACI with causal residual feedback materially restores marginal coverage under
  shift (0.83 → 0.91 mean), while factor covariance modestly improves risk-model strategies.**
- Still exploratory: same test path, survivorship-biased panel, residual-only coverage,
  statistical (not fundamental) factor model, linear costs, no market impact/capacity, and
  no independent external replication of v0.3.
- **Next confirmatory step:** pre-register a fresh universe or post-2026 holdout with online
  ACI/blocked calibration and factor risk model; evaluate adoption only if it beats 1/N and
  ridge-factor with Holm-controlled evidence and nominal coverage.
