# v0.2 Development Summary (Exploratory)

**Status:** exploratory/development on the same frozen 50-stock panel and 2019–2026 test
path already used by v1. This does **not** replace the confirmatory v1 negative result.
**Artifacts:** `artifacts/v2/` (`report.md`, `results.json`, `manifest.json`, CSV tables,
`weights.npz`). **Seeds:** 20261217, 20261218, 20261219. **Runtime:** 1332.4 s.
**Run provenance:** executed from the v0.2 working tree on top of commit `bed7a60`;
`manifest.json` records `git.dirty=true` and the modified/added paths. The committed v0.2
code reproduces the same workflow.

## What was upgraded

- Ridge plug-in comparator with alpha selected on a 24-month training tail.
- State-conditioned scale-head pre-training by pinball regression on training residuals.
- Mondrian ex-ante volatility-regime conformal multipliers.
- Three-seed replication with mean/std/min/max tables.
- Cost sensitivity at 0/5/10/20/50 bps from fixed weights.
- Subperiod/exclusion-window robustness.
- Holm-adjusted block-bootstrap contrasts over the declared v2 contrast family.
- Panel/artifact validation, SHA-256 manifest, environment capture, automatic report, CLI,
  orchestrator, and CI.

## Seed-averaged performance (94 test months, 10 bps, common 0.30 L1 cap)

| Strategy | Sharpe | Ann. geo % | Vol % | Max DD % | 1-way TO |
|---|---:|---:|---:|---:|---:|
| 1/N | 0.865 | 17.42 | 17.24 | −22.45 | 0.028 |
| Michaud | 0.861 | 18.63 | 18.87 | −29.65 | 0.148 |
| HERC | 0.816 | 15.07 | 15.40 | −19.56 | 0.135 |
| HRP | 0.763 | 13.40 | 14.33 | −18.65 | 0.126 |
| Robust MVO, full | 0.670 | 11.50 | 13.63 | −17.94 | 0.095 |
| Ridge plug-in MVO | 0.631 | 12.24 | 16.14 | −19.22 | 0.147 |
| DFL deterministic | 0.620 | 10.74 | 13.65 | −17.66 | 0.032 |
| DFL adaptive (CQR) | 0.609 | 10.84 | 14.12 | −21.03 | 0.104 |
| DFL adaptive (Mondrian) | 0.608 | 10.82 | 14.12 | −21.04 | 0.104 |
| Plug-in MVO (MSE) | 0.607 | 10.56 | 13.65 | −17.80 | 0.032 |

## Seed variability (Sharpe)

| Strategy | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Plug-in MVO (MSE) | 0.604 | 0.018 | 0.587 | 0.622 |
| DFL deterministic | 0.616 | 0.023 | 0.598 | 0.642 |
| DFL adaptive (CQR) | 0.609 | 0.003 | 0.607 | 0.613 |
| Ridge plug-in | 0.631 | 0.000 | 0.631 | 0.631 |
| 1/N | 0.865 | 0.000 | 0.865 | 0.865 |

## Bootstrap + Holm (seed-averaged returns)

| Contrast | ΔSharpe | 95% CI | p raw | p Holm |
|---|---:|---|---:|---:|
| DFL adaptive vs plug-in | +0.002 | [−0.165, +0.153] | 0.972 | 1.000 |
| DFL deterministic vs plug-in | +0.013 | [−0.003, +0.028] | 0.109 | 0.872 |
| Ridge plug-in vs plug-in | +0.024 | [−0.193, +0.230] | 0.817 | 1.000 |
| DFL adaptive vs ridge plug-in | −0.022 | [−0.290, +0.233] | 0.871 | 1.000 |
| DFL adaptive vs 1/N | −0.256 | [−0.684, +0.110] | 0.181 | 1.000 |
| DFL Mondrian vs adaptive | −0.001 | [−0.006, +0.003] | 0.644 | 1.000 |

No declared v2 contrast survives Holm at 5%; the narrow DFL deterministic-vs-plugin edge is
not statistically distinguishable from zero after adjustment and remains far below 1/N.

## Conformal radius diagnostics

| Seed | Factor coverage | Mondrian coverage | Full-score coverage under factor radius | Raw radius CV | Final radius CV |
|---|---:|---:|---:|---:|---:|
| 20261217 | 0.702 | 0.745 | 0.011 | 0.399 | 0.399 |
| 20261218 | 0.904 | 0.883 | 0.011 | 0.291 | 0.291 |
| 20261219 | 0.883 | 0.915 | 0.011 | 0.243 | 0.243 |

**What worked:** the quantile pre-training fixed the v1 degeneracy — radius state variation
rose from effectively zero to 24–40% CV, and Mondrian multipliers can be estimated by
regime. **What did not:** marginal test coverage fell to 0.70–0.90 across seeds (Mondrian
0.75–0.92), because calibration on 2016–2018 does not ensure coverage under the 2019–2026
regime shift. Full-space coverage under the factor radius remains ~1.1%. State-dependent
adaptivity without distribution-shift protection is not reliable uncertainty quantification.

## Decision

- **v1 confirmatory verdict remains REJECT for adoption.**
- The v2 development suite likewise finds no Holm-significant, economically meaningful DFL
  advantage over a ridge plug-in or 1/N; the stronger ridge comparator (0.631) and 1/N
  (0.865) dominate point estimates.
- v2 is a successful **engineering/reproducibility upgrade** and a useful **negative
  methodological finding**: state-conditioned radius pre-training can create state variation
  while making out-of-sample conformal coverage worse under shift.
- **Next confirmatory step:** pre-register a new independent universe or fresh post-2026
  holdout, add blocked/online or weighted conformal calibration for shift, and replicate
  before making any new claim.
