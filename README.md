# Calibrated Allocation

### Decision-Focused Learning with Differentiable Optimization for Portfolio Construction

[![CI](https://github.com/kira-ml/calibrated-allocation/actions/workflows/ci.yml/badge.svg)](https://github.com/kira-ml/calibrated-allocation/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.4.0-0f2a43)](CHANGELOG.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-45%20passing-1b9e77)](#tests-and-verification)
[![CPU-only](https://img.shields.io/badge/compute-CPU--only-1f78b4)](#reproducibility)
[![License: MIT](https://img.shields.io/badge/license-MIT-d95f02)](LICENSE)
[![Reproducible research](https://img.shields.io/badge/research-reproducible-e7298a)](reports/research_brief.md)

**Calibrated Allocation v0.4** is an open, CPU-reproducible quantitative research platform
for a practical question in quantitative investing: *does training a return forecaster
through a differentiable, cost-aware portfolio layer actually improve out-of-sample
portfolios — or is the optimizer's curse better treated with simpler shrinkage and risk
controls?*

The repository contains the complete pipeline — point-in-time data engineering, covariance
estimation, neural forecasting, a differentiable convex optimization layer, conformal
ambiguity calibration, 14+ allocation strategies, backtesting, statistical inference,
multi-seed replication, cost sensitivity, provenance manifests, and research-integrity
artifacts — together with a **pre-registered 94-month out-of-sample test**, a preserved
**negative-result-first** confirmatory report, and a **v0.4 financial-implementation
development profile** that adds a post-trade 25% sector cap with phase-in, a separate liquidity/ADV
proxy, uncalibrated temporary market-impact pricing with sensitivity, and a
constrained overlay on verified v3 policies,
complementing the earlier v0.2/v0.3 factor-risk and conformal-development profiles.

> ### Headline result
> On 94 test months (2019-01 to 2026-10) in a 50-stock US large-cap universe, the adaptive
> conformal decision-focused layer **did not beat** plug-in MVO: net Sharpe **0.608 vs
> 0.622**, ΔSharpe **−0.014** (95% paired block-bootstrap CI **[−0.221, +0.167]**). The
> deterministic DFL variant had a small nominal edge over the plug-in (0.642, ΔSharpe
> +0.020, CI [+0.005, +0.037]), but it was one of 11 unadjusted exploratory contrasts and
> both trailed **1/N (0.865)**, Michaud (0.861), HERC (0.816), and HRP (0.763).
>
> **Decision: do not adopt the adaptive decision-focused layer on this evidence.** The
> project's value is the reusable testbed and the diagnostic evidence: the learned
> "adaptive" radius stayed at its initialization, factor coverage was high but did not
> cover the conditional mean or full 50-d parameter, and the optimizer's curse appeared
> clearly only for unshrunk forecasts.

**Read next:** [Research brief](reports/research_brief.md) ·
[Claim–evidence matrix](reports/claim_evidence_matrix.md) ·
[Verification record](reports/verification_record.md) ·
[Reproducibility check](reports/reproducibility_check.md) ·
[Red-team memo](reports/red_team_memo.md) ·
[Research contract](reports/research_contract.md) ·
[Changelog](CHANGELOG.md) ·
[v4 development report](artifacts/v4/report.md) ·
[v4 protocol](reports/v4_development_protocol.md) ·
[v4 summary](reports/v4_development_summary.md) ·
[v3 development report](artifacts/v3/report.md) ·
[v2 development report](artifacts/v2/report.md)

---

## What's new in v0.4 (financial-implementation development release)

v0.1 remains the confirmatory study and its negative verdict is unchanged. v0.4 adds the
implementation layer that earlier versions deliberately omitted:

| Upgrade | Mathematical / financial purpose | Where |
|---|---|---|
| **Sector-concentration cap** | 25% cap enforced post-trade at each rebalance from a static coarse GICS-like map (pre-trade drift can exceed it); 14 pp/month aggregate over-cap phase-in keeps minimum compliance turnover (2×reduction = 28%) inside the 0.30 L1 turnover cap | `implementation.py`, `data/sector_map.csv`, `config.SECTOR_BY_TICKER` |
| **Feasibility diagnostic** | Lower-bound L1 turnover needed to comply with the cap; documents that a hard cap under the 0.30 turnover cap is infeasible in 8.5–56% of test months for concentrated v3 strategies (lower bound ignoring box limits) | `implementation.min_sector_compliance_turnover`, `v4.py` |
| **Liquidity/impact proxy** | Separate point-in-time ADV table (trailing 63-day median dollar volume; `panel.npz` byte-identical) and convex quadratic temporary-impact proxy `0.5·η·σ_i·(AUM/ADV_i)·dw_i²` in monthly percent; `η=0.10` is **uncalibrated**, with an η sensitivity grid `{0.1,0.5,1.0,2.5}` | `data.load_adv_usd`, `implementation.impact_coefficients`, `impact_sensitivity.csv` |
| **Constraint-aware overlay** | QP tracking each saved v3 target (tracking weight 100, raised from 10 after a disclosed single-seed smoke diagnostic), 10 bps linear cost, temporary impact, box, turnover, and phase-in sector constraints, validated post-solve; a new combined policy, not pure projection | `implementation.solve_constrained_overlay`, `v4.py` |
| **Capacity curves & drift diagnostics** | Fixed-policy Sharpe/return/drawdown/impact-drag curves across $0.1–10bn AUM for base and overlay; pre-trade drift sector exposure and tracking diagnostics | `capacity_curves.csv`, `sector_exposure.csv` |
| **v4 profile** | Verifies saved v3 manifest, 20 strategies × 3 seeds, paired moving-block bootstrap with descriptive Holm adjustment, sector/pretrade diagnostics, auto-report and 15-output SHA-256 manifest | `v4.py`, `reporting_v4.py`, `artifacts/v4/` |
| **Tests & CI** | 45 tests including sector CSV/matrix, phase-in feasibility with real 9-sector >14 pp breach, impact units, overlay constraints, ADV alignment, artifact recomputation of returns/Sharpes/drift, CLI; Ubuntu/Windows CI plus quick v3/v4 smoke runs | `tests/test_v4_implementation.py`, `.github/workflows/ci.yml` |

> **Label:** v4, like v2 and v3, is **exploratory/development on the same frozen 2019–2026
> test path** already used by v1. It does not create a fresh confirmatory claim. v1
> artifacts remain frozen; v4 outputs live in `artifacts/v4/`, and `panel.npz` is unchanged
> (ADV lives in `data/processed/adv_usd.npz`).

---

## What's new in v0.3 (research-grade development release)

v0.1 remains the confirmatory study and its negative verdict is unchanged. v0.3 adds a
research-grade **development profile** focused on mathematical and statistical reliability:

| Upgrade | Mathematical / financial purpose | Where |
|---|---|---|
| **Statistical factor covariance** | Top-k PCA systematic risk plus diagonal residual; PSD, trace-preserving, reduces effective rank without discarding idiosyncratic variance | `covariance.factor_covariance`, `effective_rank` |
| **Factor-risk strategies** | `minvar_factor` and `mvo_ridge_factor` compare a structured risk model against full covariance estimators | `v3.py` |
| **Weighted conformal CQR** | Exponentially age-weighted calibration scores for recent-regime emphasis | `conformal.calibrate_weighted_adaptive_radius` |
| **Online causal ACI** | Adaptive Conformal Inference updates the multiplier only after each realized residual; no look-ahead | `conformal.online_aci_radius` |
| **Probabilistic & Deflated Sharpe** | Higher-moment PSR and trial-count DSR quantify Sharpe uncertainty and multiple-testing selection | `metrics.probabilistic_sharpe_ratio`, `deflated_sharpe_ratio` |
| **Solver hardening** | Clarabel-primary hierarchy, OSQP QP fallback, SCS final fallback, post-solve primal feasibility validation | `portfolio._solve`, `_solve_and_get` |
| **20-strategy v3 suite** | Adds factor-risk and shift-aware conformal strategies to the v2 suite; 3 seeds, Holm, costs, subperiods, PSR/DSR, manifest, auto-report | `v3.py`, `artifacts/v3/` |
| **Tests** | 36 tests at v0.3 (45 after v0.4) including factor covariance, weighted/online conformal causality, PSR/DSR, and solver validation | `tests/test_v3_quant.py`, `tests/test_v4_implementation.py` |

> **Label:** v3, like v2, is **exploratory/development on the same 2019–2026 frozen test
> path** already used by v1. It does not create a new confirmatory claim. v1 artifacts stay
> frozen; v2, v3, and v4 outputs live in `artifacts/v2/`, `artifacts/v3/`, and `artifacts/v4/`.

---

## What's new in v0.2 (previous development release)

v0.1 remains the **confirmatory** pre-registered study and its negative verdict is
unchanged. v0.2 is a major engineering and methodological upgrade that preserves v1
artifacts while adding a complete development profile:

| Upgrade | What it does | Where |
|---|---|---|
| **Production CLI** | `calibrated-allocation info`, `validate`, and `run --profile v1|v2`; `python -m calibrated_allocation` entry point | `cli.py`, `__main__.py` |
| **One-command orchestrator** | Optional Yahoo refresh → panel validation → v1/v2 run → artifact validation → tests | `scripts/run_all.py` |
| **Stronger baseline** | Ridge plug-in MVO with alpha selected only on a training tail; separate from the weak early-stopped MSE net | `models.fit_ridge_forecaster` |
| **State-dependent radius pre-training** | Pinball regression pre-trains the radius head on training residuals before DFL fine-tuning; fixes the v1 constant-initialization degeneracy | `models.train_scale_quantile` |
| **Mondrian regime calibration** | Volatility-regime-conditional conformal multipliers in addition to pooled CQR | `conformal.calibrate_mondrian_adaptive_radius` |
| **Multi-seed replication** | 3 seeds for forecast/DFL models with mean/std/min/max seed tables | `v2.py`, `diagnostics.seed_summary` |
| **Cost and horizon sensitivity** | Sharpe at 0/5/10/20/50 bps from fixed weights; subperiod exclusion windows | `diagnostics.cost_sensitivity`, `subperiod_table` |
| **Multiplicity control** | Holm step-down adjustment over the declared v2 bootstrap contrast family | `diagnostics.holm_adjust` |
| **Data + artifact validation** | Shape/finiteness/date/demeaning/covariance-PSD panel checks; strict JSON and artifact checks | `validation.py`, `cli validate` |
| **Provenance** | SHA-256 manifest over every output, input hashes, environment, git state, config hash | `provenance.py`, `artifacts/v2/manifest.json` |
| **Automatic report** | `artifacts/v2/report.md` regenerated with tables and caveats | `reporting.write_v2_report` |
| **CI** | Ubuntu + Windows test matrix and quick v2 smoke run | `.github/workflows/ci.yml` |

> **Important label:** v2 runs on the same frozen 2019–2026 test path already used by v1
> and are **explicitly exploratory/development**, not fresh confirmation. They show whether
> the upgraded machinery behaves as intended; they do not reverse or replace the v1
> confirmatory decision.

---

## Contents

- [What's new in v0.4 (financial-implementation development release)](#whats-new-in-v04-financial-implementation-development-release)
- [What's new in v0.3 (research-grade development release)](#whats-new-in-v03-research-grade-development-release)
- [What's new in v0.2 (flagship development release)](#whats-new-in-v02-flagship-development-release)
- [Why this project exists](#why-this-project-exists)
- [What you can do with it](#what-you-can-do-with-it)
- [Architecture](#architecture)
- [Headline results](#headline-results)
- [v0.2 development results (exploratory, same test path)](#v02-development-results-exploratory-same-test-path)
- [v0.3 research-grade development results (exploratory, same test path)](#v03-research-grade-development-results-exploratory-same-test-path)
- [v0.4 financial-implementation results (exploratory, same test path)](#v04-financial-implementation-results-exploratory-same-test-path)
- [Method and experimental protocol](#method-and-experimental-protocol)
- [Reproducibility](#reproducibility)
- [Results and artifacts](#results-and-artifacts)
- [Project structure](#project-structure)
- [Research integrity and limitations](#research-integrity-and-limitations)
- [Tests and verification](#tests-and-verification)
- [Citation and references](#citation-and-references)

---

## Why this project exists

Mean–variance optimization is often called an **error maximizer**. It systematically
overweights assets whose expected returns are overestimated and whose risk is
underestimated. Errors in expected returns are amplified along small-eigenvalue directions
of the covariance matrix, so the loss that matters is not isotropic forecast MSE — it is a
covariance-weighted, decision-level loss.

Most production pipelines still separate the steps:

```text
train forecaster on MSE / rank-IC  ──►  plug forecast into optimizer  ──►  portfolio
```

Decision-focused learning (DFL) closes the loop:

```text
forecaster  ──►  differentiable convex portfolio layer  ──►  realized utility  ──►  gradient
```

This repository is a controlled, reproducible testbed for that idea. It asks whether
end-to-end learning through a constrained, cost-aware optimizer helps **out of sample**,
and it deliberately reports the conditions under which it does not. The result is useful
to researchers and practitioners either way: it provides a reusable differentiable
allocation stack and a concrete example of how to test — and report — an appealing
forecasting idea without leaking the test set.

> **Research use only.** The universe is survivorship-biased and absolute performance is
> not investable. See [Research integrity and limitations](#research-integrity-and-limitations).

---

## What you can do with it

| Capability | What is included |
|---|---|
| **Point-in-time data engineering** | 50-stock US large-cap panel, 11 cross-sectional asset features, 7 market-state features, next-month targets, risk-free rate alignment, and a leakage test that perturbs future prices. |
| **Covariance estimation** | Ledoit–Wolf linear shrinkage, Ledoit–Wolf analytical nonlinear shrinkage, and Marchenko–Pastur/RMT eigenvalue cleaning. |
| **Differentiable optimization** | CVXPYlayers with implicit KKT differentiation for a long-only, cost-aware, turnover-capped mean–variance SOCP. Separate full risk factor `R` and compact factor ambiguity shape `B`. |
| **Adaptive robustness** | State-dependent radius head, pinball training, split conformal calibration with the exact finite-sample order statistic, and factor-projected ellipsoids. |
| **Decision-focused training** | Chronological chunked BPTT, detached `w_prev`, training-tail early stopping, realized net-utility loss, and optional pinball calibration loss. |
| **Comparators** | 1/N, minimum variance (linear, nonlinear, RMT), HRP, HERC, Black–Litterman, Michaud resampling, plug-in MVO, fixed robust MVO, and DFL variants — 14 strategies plus a look-ahead oracle. |
| **Evaluation and diagnostics** | Net Sharpe, drawdown, CVaR, turnover, cost drag, effective N, paired block bootstrap, oracle-μ regret, forecast-realized optimism gap, weight-instability perturbations, subperiod robustness, and conformal coverage. |
| **Research integrity** | Pre-registration contract with disclosed amendments, source log, AI-assisted decision record, independent verifier record, red-team memo, and claim–evidence matrix. |
| **Reproducible artifacts** | Cached raw and processed data, pinned dependencies, deterministic seeds, `results.json`, `performance.csv`, weights, monthly returns, model checkpoints, and publication-ready figures. |
| **Implementation layer (v0.4)** | Hard phased sector caps, ADV liquid proxy, convex temporary market impact, constraint-aware overlay of saved v3 targets, fixed-policy AUM capacity curves, and feasibility diagnostics on one frozen test path. |

---

## Architecture

![End-to-end architecture](assets/architecture.svg)

The pipeline is implemented in four layers:

1. **Point-in-time panel** (`src/calibrated_allocation/data.py`) — builds cross-sectionally
   rank-normalized features, market-state features, next-month demeaned returns, and
   trailing covariance estimates. Every feature at date `t` uses observations dated `≤ t`.
2. **Forecast and uncertainty heads** (`models.py`) — a shared MLP emits `μ̂_t`; a small
   state-dependent softplus head emits `r_raw(z_t)`. Both are calibrated and evaluated on
   strictly chronological splits.
3. **Differentiable portfolio layer** (`portfolio.py`) — CVXPYlayers solves

   ```text
   max_w   μ̂_t′w − (γ/2) w′Σ_t w − κ‖w − w_pre‖₁ − r_t ‖B w‖₂
   s.t.    1′w = 1,   0 ≤ w_i ≤ 0.10,   ‖w − w_pre‖₁ ≤ 0.30
   ```

   with full risk `R = Σ_t^{1/2}`, compact factor `B` (top-5 factor of `Σ_t^{1/2}`),
   auxiliary buy/sell variables for the nonsmooth L1 cost, and implicit differentiation of
   the KKT system. Deterministic DFL uses a QP-only layer; robust DFL uses the compact
   factor SOC.
4. **Training and evaluation** (`experiment.py` for v1; `v2.py` for the v0.2 development
   profile; `v3.py` for factor-risk and conformal upgrades) — MSE plug-in pre-training,
   DFL fine-tuning, conformal calibration on 2016–2018, 94-month backtest, bootstrap
   inference, and artifact generation.
5. **Financial implementation** (`implementation.py`, `v4.py`) — applies a hard,
   phase-in sector cap, a separately cached point-in-time ADV table, quadratic temporary
   impact, and fixed-policy capacity curves to the verified saved v3 policies without
   retraining; produces `artifacts/v4/`.

**v0.2 workflow and engineering layers:**

```mermaid
flowchart LR
    A["scripts/run_all.py or CLI"] --> B{"--refresh-data?"}
    B -->|yes| C["download_data: Yahoo to panel"]
    B -->|no| D["cached panel.npz"]
    C --> D
    D --> E["validate_panel"]
    E --> F{"profile"}
    F -->|v1| G["run_experiment -> artifacts/ (confirmatory)"]
    F -->|v2| H["run_v2_experiment -> artifacts/v2/ (development)"]
    F -->|v3| H3["run_v3_experiment -> artifacts/v3/ (research-grade development)"]
    F -->|v4| H4["run_v4_experiment -> artifacts/v4/ (implementation overlay)"]
    H --> I["3 seeds + ridge + quantile radius + Mondrian + Holm + cost/subperiod"]
    H3 --> I3["20 strategies + factor risk + weighted/ACI conformal + PSR/DSR + solver validation"]
    H4 --> I4["verify v3 manifest + sector caps + ADV/impact + capacity curves + overlay QP"]
    I --> J["report.md + manifest.json + environment.json"]
    I3 --> J
    I4 --> J
    G --> K["validate artifacts + pytest"]
    J --> K
```

- `validation.py` — panel and artifact invariants before expensive work, plus strict JSON
  and manifest verification.
- `provenance.py` — SHA-256 output manifest, input hashes, git state, and environment capture.
- `diagnostics.py` — Holm correction, cost sensitivity, subperiod robustness, seed summaries.
- `reporting.py` — automatic Markdown report for v2/v3 artifacts; `reporting_v4.py` for the
  v0.4 implementation overlay.
- `implementation.py` — sector exposure matrix, phase-in cap, ADV/impact coefficients, and
  the constrained overlay QP; `v4.py` orchestrates the v0.4 profile.

---

## Headline results

![Headline results](assets/headline_results.png)

Selected net metrics over 94 test months, after 10 bps costs and under a common 0.30 L1
turnover cap (full table in [`reports/generated_tables.md`](reports/generated_tables.md)):

| Strategy | Net Sharpe | Ann. geo net % | Ann. vol % | Max DD % | CVaR 5% | Average 1-way turnover |
|---|---:|---:|---:|---:|---:|---:|
| **1/N** | **0.865** | 17.42 | 17.24 | −22.45 | −9.73 | 0.028 |
| Michaud resampling | 0.861 | 18.63 | 18.87 | −29.65 | −9.64 | 0.148 |
| HERC | 0.816 | 15.07 | 15.40 | −19.56 | −8.21 | 0.135 |
| HRP | 0.763 | 13.40 | 14.33 | −18.65 | −7.21 | 0.126 |
| Robust MVO, full conformal | 0.671 | 11.51 | 13.63 | −17.93 | −6.05 | 0.095 |
| DFL deterministic | 0.642 | 11.12 | 13.74 | −17.34 | −6.41 | 0.028 |
| Plug-in MVO (MSE) | 0.622 | 10.82 | 13.74 | −17.79 | −6.49 | 0.028 |
| DFL adaptive (conformal) | 0.608 | 10.86 | 14.19 | −21.55 | −6.53 | 0.107 |
| Robust MVO, factor conformal | 0.608 | 10.86 | 14.20 | −21.64 | −6.50 | 0.107 |
| Minimum variance, LW linear | 0.555 | 9.72 | 13.52 | −18.45 | −6.63 | 0.025 |
| Oracle-μ (look-ahead) | 3.151 | 88.35 | 20.37 | −8.32 | −5.37 | 0.150 |

### What the evidence says

- **Primary comparison is null-to-negative.** `dfl_adaptive_calibrated` vs `mvo_plugin`:
  ΔSharpe **−0.014**, 95% CI [−0.221, +0.167], P(Δ > 0) = 0.453; Δ annualized excess return
  +0.09%, CI [−2.37, +2.66].
- **The "adaptive" radius did not adapt.** `ScaleNet` stayed at its initialization
  (raw radius 3.355; calibrated 3.718; yearly means 3.715–3.725). DFL adaptive is
  behaviorally identical to fixed factor robust MVO (ΔSharpe 0.000, CI [−0.004, +0.005]).
- **Coverage needs careful interpretation.** Factor-projected coverage of the
  **realized-return residual** is 96.8% (nominal 90%), but coverage of the full 50-d
  parameter under that radius is 0%, and realized-return noise dominates the residual; the
  test is not conditional-mean coverage.
- **Optimizer's curse needs unshrunk forecasts.** The pre-registered plug-in is effectively
  an initialization-scale network after early stopping selected epoch 1, so it is a weak
  comparator. An exploratory 400-epoch MSE plug-in claims 17.29%/yr predicted gain over 1/N
  but realizes 0.09%/yr (99.5% illusory), yet its Sharpe (0.773) still trails 1/N. A ridge
  plug-in reaches 0.661. Stronger plug-ins beat the untrained one pointwise but do not beat
  1/N.
- **No full-dimensional DRO collapse.** Full conformal robust MVO stayed diversified
  (effective N 14.4, Sharpe 0.671), slightly above plug-in but still below 1/N.
- **Stability is not selective.** DFL adaptive cuts absolute weight sensitivity to forecast
  noise (one-way change 0.117 vs 0.165 at 0.2×RMSE), but also cuts sensitivity to signal;
  its noise-to-signal ratio is worse (23.5 vs 7.8). See
  [`artifacts/weight_sensitivity.png`](artifacts/weight_sensitivity.png).

> **Verifier and red-team outcome.** The independent verifier passed all 25 v1 tests and
> artifact-consistency checks (the suite had 36 tests at v0.3 and 45 after v0.4). The
> independent red-team confirmed the **REJECT** verdict while requiring the
> adaptive-radius, coverage-target, weak-comparator, and test-peek caveats to be made
> explicit. See [`reports/verification_record.md`](reports/verification_record.md) and
> [`reports/red_team_memo.md`](reports/red_team_memo.md).

### v0.2 development results (exploratory, same test path)

Full auto-generated report: [`artifacts/v2/report.md`](artifacts/v2/report.md);
condensed summary: [`reports/v2_development_summary.md`](reports/v2_development_summary.md).
**These are development results, not a new holdout confirmation.** The run was executed
from the v0.2 working tree on top of `bed7a60`; `manifest.json` records the dirty state and
changed paths.

| Seed-averaged strategy (3 seeds) | Sharpe | Ann. geo % | Max DD % | 1-way TO |
|---|---:|---:|---:|---:|
| 1/N | **0.865** | 17.42 | −22.45 | 0.028 |
| Michaud | 0.861 | 18.63 | −29.65 | 0.148 |
| HERC | 0.816 | 15.07 | −19.56 | 0.135 |
| HRP | 0.763 | 13.40 | −18.65 | 0.126 |
| Robust MVO, full | 0.670 | 11.50 | −17.94 | 0.095 |
| **Ridge plug-in MVO** | **0.631** | 12.24 | −19.22 | 0.147 |
| DFL deterministic | 0.620 | 10.74 | −17.66 | 0.032 |
| DFL adaptive (CQR) | 0.609 | 10.84 | −21.03 | 0.104 |
| DFL adaptive (Mondrian) | 0.608 | 10.82 | −21.04 | 0.104 |
| Plug-in MVO (MSE) | 0.607 | 10.56 | −17.80 | 0.032 |

**What v0.2 establishes:**

- **The state-dependent radius is no longer constant.** Quantile pre-training lifted raw
  radius CV from effectively zero in v1 to **0.24–0.40** across seeds.
- **But adaptive coverage is fragile under regime shift.** Marginal factor coverage across
  seeds was **0.702 / 0.904 / 0.883** (Mondrian **0.745 / 0.883 / 0.915**), not reliably
  90%; full-space coverage under the factor radius stayed ~1.1%. State variation alone does
  not solve conformal exchangeability.
- **No Holm-significant DFL advantage.** DFL adaptive vs plug-in: ΔSharpe **+0.002**
  (CI [−0.165, +0.153], raw p=0.97, Holm p=1.0). DFL deterministic vs plug-in: **+0.013**
  (CI [−0.003, +0.028], raw p=0.11, Holm p=0.87). DFL adaptive vs ridge plug-in: **−0.022**
  (CI [−0.290, +0.233]). The stronger ridge comparator (0.631) beats DFL adaptive on the
  point estimate, and 1/N (0.865) still dominates.
- **Seed variance is now measured:** MSE plug-in Sharpe mean 0.604 (std 0.018), DFL
  deterministic 0.616 (0.023), DFL adaptive 0.609 (0.003); 1/N and ridge are deterministic
  across seeds.
- **Cost sensitivity and Holm are explicit:** at 50 bps, Sharpe falls to 0.539 for DFL
  adaptive, 0.598 for DFL deterministic, 0.585 for plug-in MSE, 0.544 for ridge, and 0.850
  for 1/N; no declared v2 contrast survives Holm at 5%.

**Reading:** v0.2 is a successful engineering/reproducibility and diagnostic upgrade, and
an honest negative methodological finding: making the radius state-dependent can create
state variation while making out-of-sample coverage worse under shift. The next
confirmatory step is a pre-registered fresh universe or post-2026 holdout with blocked,
online/weighted conformal calibration.

### v0.3 research-grade development results (exploratory, same test path)

Full report: [`artifacts/v3/report.md`](artifacts/v3/report.md);
condensed summary: [`reports/v3_development_summary.md`](reports/v3_development_summary.md).
**Exploratory development evidence on the v1 test path; v1 REJECT remains the confirmatory verdict.**

| Seed-averaged strategy (3 seeds) | Sharpe | Ann. geo % | Max DD % | 1-way TO |
|---|---:|---:|---:|---:|
| 1/N | **0.865** | 17.42 | −22.45 | 0.028 |
| Michaud | 0.861 | 18.63 | −29.65 | 0.148 |
| HERC | 0.816 | 15.07 | −19.56 | 0.135 |
| HRP | 0.763 | 13.40 | −18.65 | 0.126 |
| Robust MVO, full | 0.670 | 11.50 | −17.94 | 0.095 |
| **Ridge + factor covariance** | **0.635** | 12.20 | −19.51 | 0.147 |
| Ridge + full covariance | 0.631 | 12.24 | −19.22 | 0.147 |
| MinVar + factor covariance | 0.620 | 10.64 | −17.60 | 0.028 |
| DFL deterministic | 0.620 | 10.74 | −17.66 | 0.032 |
| **DFL adaptive + online ACI** | **0.611** | 10.87 | −21.19 | 0.107 |
| DFL adaptive + weighted CQR | 0.609 | 10.84 | −21.03 | 0.104 |
| DFL adaptive (pooled CQR) | 0.609 | 10.84 | −21.03 | 0.104 |
| Plug-in MVO (MSE) | 0.607 | 10.56 | −17.80 | 0.032 |

**Key v0.3 findings:**

- **Online causal ACI materially repaired coverage.** Factor coverage across seeds was
  pooled CQR **0.702 / 0.904 / 0.883** (mean 0.830) vs **online ACI 0.798 / 0.968 / 0.968**
  (mean **0.911**, near 0.90 nominal). ACI updates only after each realized residual (no
  look-ahead). Weighted CQR selected the same multiplier as pooled in this sample (mean
  0.830); Mondrian mean was 0.848. Full-space coverage under the factor radius stayed ~1.1%.
- **Factor covariance helped risk models modestly.** Mean effective rank fell 7.27 → 6.85;
  ridge+factor Sharpe 0.635 vs ridge+full 0.631 (Δ +0.004, CI [−0.061, +0.082]); minvar+
  factor 0.620 vs minvar LW 0.555 (Δ +0.065, CI [−0.021, +0.132]) — neither Holm-significant.
- **No Holm-significant DFL advantage:** DFL adaptive vs plug-in +0.002 (CI [−0.165, +0.153],
  Holm p=1.0); DFL deterministic vs plug-in +0.013 (CI [−0.003, +0.028], Holm p=1.0); DFL
  ACI vs pooled adaptive +0.002 (CI [−0.011, +0.013], Holm p=1.0); DFL adaptive vs
  ridge-factor −0.026 (CI [−0.287, +0.220]). 1/N remains top.
- **PSR/DSR across the 20-strategy family:** top Michaud PSR/DSR 0.991/0.968, 1/N 0.990/0.967;
  DFL adaptive variants ≈0.958/0.887. DSR does not overturn the ranking.
- **Costs:** at 50 bps, Sharpe = 0.850 (1/N), 0.598 (DFL deterministic), 0.585 (plug-in),
  0.546 (ridge-factor), 0.544 (ridge), 0.539 (DFL adaptive/ACI).

### v0.4 financial-implementation results (exploratory, same test path)

Full report: [`artifacts/v4/report.md`](artifacts/v4/report.md); protocol:
[`reports/v4_development_protocol.md`](reports/v4_development_protocol.md); condensed
summary: [`reports/v4_development_summary.md`](reports/v4_development_summary.md).
**Exploratory implementation evidence on the saved v3 policies and v1 path; the v1 REJECT
verdict remains controlling.** 20 strategies × 3 seeds, 94 test months, 5,760 overlay QPs.

| Strategy | Base linear Sharpe | Base + impact @ $1bn | Combined sector/impact overlay @ $1bn |
|---|---:|---:|---:|
| 1/N | 0.865 | 0.865 | **0.874** |
| Michaud | 0.861 | 0.859 | 0.872 |
| HERC | 0.816 | 0.815 | 0.822 |
| HRP | 0.763 | 0.762 | 0.779 |
| Robust MVO, full | 0.670 | 0.669 | 0.756 |
| DFL deterministic | 0.620 | 0.619 | 0.698 |
| DFL adaptive + ACI | 0.611 | 0.607 | 0.693 |
| DFL adaptive (pooled CQR) | 0.609 | 0.605 | 0.693 |
| Plug-in MVO (MSE) | 0.607 | 0.606 | 0.691 |
| Ridge + factor covariance | 0.635 | 0.627 | 0.681 |
| MinVar + factor covariance | 0.620 | 0.620 | 0.689 |

**Key v0.4 findings:**

- **Hard cap vs turnover is a real feasibility conflict.** Saved v3 strategies breach 25%
  in 83.3% of test months on average; the lower-bound L1 turnover to comply (ignoring box
  limits) exceeds 0.30 in 8.5–56% of months for concentrated strategies. The overlay uses
  a 14 pp/month aggregate over-cap phase-in (minimum L1 ≤ 0.28) and enforces the cap
  **post-trade at each rebalance**. All 5,760 solves satisfy box/turnover constraints (max
  L1 = 0.300000001, zero violations); post-trade test sector breach frequency is 0; the
  phase/cap bound binds in 82.3% of test strategy-months, with mean L1 tracking deviation
  0.04–0.34. **But the cap is not pathwise intra-month:** pre-trade drift exceeds 25% in a
  mean 54.8% of test strategy-months, with maximum pre-trade sector exposure 30.8%
  (Michaud); the largest excess (5.8 pp) stayed below the 14 pp phase budget here.
- **Overlay point estimates rise for all 20 strategies but none survives multiplicity, and
  attribution is not identified.** ΔSharpe vs capacity-priced base is +0.007 to +0.100
  (median +0.086); raw p<0.05 only for HRP (0.013), Black–Litterman (0.047), plug-in MVO
  (0.049), with Holm p 0.260–0.893; **zero** Holm-significant contrasts. These are
  descriptive percentile-tail summaries from one path and 3 seeds, not formal tests. The
  overlay is a new combined QP policy: 1/N and HERC have no cap breach or binding cap yet
  still gain +0.009/+0.007 as cost-aware damped tracking roughly halves 1/N turnover
  (0.028 → 0.015), and tracking weight 100 was raised from 10 after a disclosed single-seed
  smoke check. Overlay volatility often rises slightly while returns rise more. The
  contrast mixes sector-cap reallocation, damped rebalancing/cost savings, and impact
  savings; **no pure-projection or cap-disabled decomposition was run**. 1/N remains the
  top overlay point estimate (0.874), just above Michaud (0.872); the DFL ranking is
  unchanged and v1 REJECT stands.
- **Impact is small only at the uncalibrated eta=0.10.** Maximum annualized impact drag
  across strategies is 0.13% / 0.10% at $1bn (base / overlay), reaching 1.28% / 1.02% at
  $10bn; ridge + factor covariance Sharpe falls 0.627 → 0.555 for base weights between
  $1bn and $10bn (overlay 0.681 → 0.624). Because cost is linear in eta, at eta=1.0 drag
  would be 1.28% / 1.02% at $1bn and 12.76% / 10.18% at $10bn (ridge-factor base Sharpe
  −0.166 at $10bn). Capacity conclusions are therefore parameter-dependent; deterministic
  impact-cost bootstrap p=0 is mechanical. Curves re-price fixed reference-AUM weights.
- **Limits:** same survivorship-biased panel/test path; static coarse sector map (not
  point-in-time GICS); post-trade rebalance cap with pre-trade drift; adjusted-close ×
  reported-volume ADV proxy; uncalibrated convex quadratic temporary-impact proxy (not
  full Almgren–Chriss); no retraining under constraints; no independent external
  replication of v4.

---

## Method and experimental protocol

| Component | Design |
|---|---|
| **Universe** | 50 liquid US large caps with complete Yahoo Finance adjusted-price history 2002-01 to 2026-11, selected by 2003–2004 median dollar volume. Fixed survivor panel; disclosed. |
| **Target** | Next-month cross-sectionally demeaned total return in percent. Risk-free rate is the 13-week T-bill yield observed at the rebalance date. |
| **Splits** | Train 2005-01 to 2015-12 (132 months) · calibration 2016-01 to 2018-12 (36 months) · test 2019-01 to 2026-10 (94 months) · two pre-test warm-up months. |
| **Features** | 11 asset features: 1m reversal, 3m/6m/12–1 momentum, 12m volatility, 6m downside volatility, 12m beta, 6m market correlation, 1m max return, 6m skew, log 3m dollar volume. 7 state features: market 1m/12m return, 21d volatility, 21d dispersion, 63d average correlation, effective breadth, average 12m volatility. |
| **Forecast model** | Shared MLP 11→64→32→1, GELU, dropout 0.10; output cross-sectionally demeaned. |
| **Portfolio constraints** | Long-only, fully invested, 10% position cap, 0.30 L1 turnover cap (≤15% one-way), 10 bps per unit traded, risk aversion γ=5 in decimal units (0.05 in percent units). |
| **Training** | MSE: max 400 epochs with 24-month training-tail early stopping (patience 60). DFL: max 15 epochs, patience 4, lr 5e-4, 24-month chunked BPTT, `w_prev` detached, refit on all training months for the selected epoch. |
| **Adaptive ambiguity** | 5-factor projected ellipsoid; radius head conditioned on state and forecast dispersion; pinball loss at τ=0.90 (weight 0.05); split conformal calibration with `k = ceil((n+1)(1−α))`, α=0.10. |
| **Evaluation** | Net returns after cost; Sharpe, geometric return, volatility, max drawdown, CVaR 5%, turnover, cost drag, effective N; paired moving-block bootstrap (block 6, 2000 resamples). |
| **Diagnostics** | Oracle-μ regret (look-ahead, labeled), forecast-realized optimism gap, weight instability under noise/signal perturbations, subperiod robustness, conformal coverage by year/regime, overfit-MSE/ridge and synthetic-DGP diagnostics. |

**Pre-registration and amendments.** The hypotheses, splits, conformal protocol, constraints,
and decision rule are in [`reports/research_contract.md`](reports/research_contract.md).
Three pre-test amendments were required during implementation and are disclosed in full:
**A1** (MSE early stopping; includes a disclosed test-set ridge diagnostic peek), **A2**
(layer risk/ambiguity separation, drifted turnover/cost, conformal order statistic, chunked
DFL), and **A3** (equivalent compact factor parameterization and a bounded compute budget).
No pre-registered strategy test metrics from terminated runs were used to tune the final
models.

---

## Reproducibility

### Requirements

- **Python 3.10+** (tested on Python 3.10.0)
- **CPU only** — no GPU is required; install the CPU PyTorch wheel.
- ~4 GB RAM recommended; full experiment typically 5–15 minutes on a modern CPU
  (allow up to 30 minutes on slower hardware).
- Network access is **not required** for the pre-registered run: raw and processed data are
  committed. Network access is needed only to refresh data from Yahoo Finance.

### Quick start

```bash
git clone https://github.com/kira-ml/calibrated-allocation.git
cd calibrated-allocation

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# CPU-only PyTorch first (small download, matches pinned requirements):
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
# macOS users: python -m pip install torch==2.14.1
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

pytest -q
```

> The repository is public. If you are reading a fork, substitute its URL in the clone
> command; no other changes are required.

### Run the pipelines

**One-command flagship workflow (v4 implementation profile + validation + tests):**

```bash
python scripts/run_all.py                    # default v4: overlay saved v3 policies, writes artifacts/v4/
python scripts/run_all.py --quick            # fast smoke (~25 s for v4), not for claims
python scripts/run_all.py --refresh-data     # optional: re-download Yahoo data, rebuild panel + ADV
python scripts/run_all.py --profile v3       # rebuild artifacts/v3/ (20 strategies, 3 seeds)
python scripts/run_all.py --profile v1       # reproduces confirmatory artifacts/
```

> v4 is a post-processing overlay on verified `artifacts/v3` policies; run `v3` first if
> those artifacts are absent. `--refresh-data` requires network access and can change raw
> Yahoo data, so it is not required for the committed research run.

**Or use the installed CLI directly:**

```bash
calibrated-allocation info                   # version, git state, environment, config hash
calibrated-allocation validate               # panel + ADV invariants
calibrated-allocation validate --artifacts artifacts/v4
calibrated-allocation run --profile v3 --output artifacts/v3 --seeds 3
calibrated-allocation run --profile v4 --output artifacts/v4 --seeds 3
calibrated-allocation run --profile v1       # writes the pre-registered artifacts/
```

**What v4 runs (default):** verifies the saved v3 manifest, loads the frozen panel and
`adv_usd.npz`, and solves a sequential QP overlay for all 20 saved v3 strategies × 3 seeds
under a 25% phase-in sector cap, 0.30 L1 turnover cap, 0–10% position box, 10 bps cost,
and quadratic temporary impact at $1bn reference AUM. It writes `artifacts/v4/report.md`,
overlay/performance/sector/capacity/impact-sensitivity tables, `overlay_weights.npz`, a
15-output SHA-256 manifest, and strict `results.json` with bootstrap/Holm contrasts
(~4-8 min on CPU; 445.7 s in the release run).
v1/confirmatory, v2, and v3 artifacts are never overwritten.

**What v3 runs:** everything in v2 plus statistical factor covariance and factor-risk
strategies (`minvar_factor`, `mvo_ridge_factor`), weighted conformal CQR and causal online
ACI (`dfl_adaptive_weighted`, `dfl_adaptive_aci`), probabilistic and deflated Sharpe
ratios, and Clarabel-primary / OSQP / SCS solver hardening with primal feasibility
validation. It backtests 20 strategies over 94 test months for 3 seeds into `artifacts/v3/`.

**What v2 runs:** the earlier 16-strategy development suite (ridge plug-in, quantile radius,
Mondrian, 3 seeds, Holm, cost/subperiod sensitivity) into `artifacts/v2/`.

**Fast audit without retraining:**

```bash
pytest -q                              # 45 tests: leakage, layer, conformal, v2/v3/v4, CLI, schema
python scripts/make_tables.py          # rebuild reports/generated_tables.md from v1 results.json
python scripts/robustness.py           # post-hoc subperiod Sharpe table from saved returns
python scripts/make_readme_assets.py   # rebuild assets/headline_results.png from saved artifacts
python -m calibrated_allocation validate --artifacts artifacts/v4
```

**Exploratory post-hoc diagnostics** (not part of the confirmatory test; each uses saved
data/models and writes its own JSON):

```bash
python scripts/overfit_diagnostic.py   # 400-epoch MSE + ridge plug-in optimism gap
python scripts/curse_synthetic.py      # illustrative signal-plus-noise optimizer's-curse DGP
python scripts/instability_local.py    # local 0.1xRMSE noise sensitivity
```

**Refresh data from source** (optional; Yahoo Finance can revise adjusted prices):

```bash
python scripts/download_data.py        # rebuilds data/raw/*, panel.npz, and adv_usd.npz
```

### What "reproducible" means here

- **Cached inputs:** `data/raw/` (prices, volume, risk-free yield) and
  `data/processed/panel.npz` are committed, so the pre-registered result does not depend
  on live vendor availability.
- **Pinned environment:** versions are fixed in `requirements.txt` and `pyproject.toml`.
  A fresh virtual environment installed from the instructions above passed all 25 v1
  tests (Windows, Python 3.10; pip resolved `diffcp 1.1.8` with NumPy 1.26.4); the v0.2
  suite adds 7 tests for validation, diagnostics, quantile pre-training, ridge, Mondrian
  calibration, manifest, and CLI; v0.3 adds factor covariance, weighted/online ACI, PSR/DSR, and solver validation; v0.4 adds sector/phase-in/impact/overlay, ADV, artifact,
  and CLI checks (45 tests total).
- **Deterministic seeds:** global seed `20261217`; v2 seeds are `20261217–20261219`;
  model seeds, Michaud resimulation keys, and bootstrap seeds are fixed in code.
- **Recorded provenance:** v1 `artifacts/results.json` records git commit, run date, Python
  and PyTorch versions, split sizes, and configuration. v2 adds `manifest.json` with SHA-256
  hashes of every output and input, `environment.json`, config hash, git state, and runtime;
  v3/v4 follow the same pattern, and v4 additionally verifies the saved v3 manifest before
  loading targets.
- **Independent checks:** `pytest` plus a separate verifier record that recomputes Sharpes,
  checks weight constraints, and validates strict JSON. See
  [`reports/verification_record.md`](reports/verification_record.md).
- **Clean-copy end-to-end check:** a fresh virtual environment and a clean copy of the
  repository regenerated all 15 strategy Sharpes, all conformal coverage values, and every
  array in `weights.npz` with **0.0** maximum difference. See
  [`reports/reproducibility_check.md`](reports/reproducibility_check.md).
- **Known non-determinism:** solver tolerances (Clarabel with SCS fallback) and CPU BLAS
  order can change the last few digits of weights; a rerun should match headline metrics to
  rounding tolerance, not bit-for-bit.

---

## Results and artifacts

| Path | Contents |
|---|---|
| [`reports/research_brief.md`](reports/research_brief.md) | Calibrated answer, method, evidence, alternatives, limitations, reversal, next action |
| [`reports/claim_evidence_matrix.md`](reports/claim_evidence_matrix.md) | Each material claim mapped to artifact, label, status, size/uncertainty, and limitation |
| [`reports/research_contract.md`](reports/research_contract.md) | Pre-registered decision, hypotheses, design, decision rule, amendments A1–A3 |
| [`reports/source_log.md`](reports/source_log.md) | Method citations and claim-level verification status |
| [`reports/ai_decision_record.md`](reports/ai_decision_record.md) | AI-assisted design choices, discarded options, and amendments |
| [`reports/verification_record.md`](reports/verification_record.md) | Independent verifier evidence and PASS/notes |
| [`reports/reproducibility_check.md`](reports/reproducibility_check.md) | Fresh-venv install and clean-copy end-to-end rerun with exact-match comparison |
| [`reports/v2_development_summary.md`](reports/v2_development_summary.md) | Condensed exploratory v0.2 results, seed variance, calibration finding, limits |
| [`reports/v3_development_summary.md`](reports/v3_development_summary.md) | Condensed exploratory v0.3 results: factor risk, ACI/weighted coverage, PSR/DSR, costs, limits |
| [`reports/v4_development_protocol.md`](reports/v4_development_protocol.md) | v0.4 exploratory six-line contract: sector cap, phase-in feasibility, ADV/impact design, hypotheses, limits |
| [`reports/v4_development_summary.md`](reports/v4_development_summary.md) | Condensed exploratory v0.4 results: feasibility, overlay/sector diagnostics, capacity curves, limits |
| [`reports/red_team_memo.md`](reports/red_team_memo.md) | Pre-mortem, static review findings, independent red-team review, residual objections |
| [`reports/generated_tables.md`](reports/generated_tables.md) | Full performance, bootstrap, forecast-quality, coverage, regret, and instability tables |
| [`artifacts/results.json`](artifacts/results.json) | Machine-readable results, config, conformal details, training history, diagnostics |
| [`artifacts/performance.csv`](artifacts/performance.csv) | One row per strategy with all performance and risk metrics |
| [`artifacts/monthly_net_returns.csv`](artifacts/monthly_net_returns.csv) | 94 monthly net returns for every strategy and oracle |
| [`artifacts/weights.npz`](artifacts/weights.npz) | Target and pre-trade weights for every backtest month |
| [`artifacts/monthly_diagnostics.csv`](artifacts/monthly_diagnostics.csv) | Monthly returns, turnover, and risk penalties |
| [`artifacts/overfit_diagnostic.json`](artifacts/overfit_diagnostic.json) | Exploratory 400-epoch MSE and ridge diagnostics |
| [`artifacts/curse_synthetic.json`](artifacts/curse_synthetic.json) | Illustrative synthetic optimizer's-curse DGP |
| [`artifacts/robustness.json`](artifacts/robustness.json) | Post-hoc subperiod and exclusion-window Sharpes |
| [`artifacts/instability_local.json`](artifacts/instability_local.json) | Post-hoc local noise-sensitivity diagnostic |
| `artifacts/*.png` | Cumulative returns, drawdowns, weight sensitivity, conformal coverage |
| [`artifacts/v2/report.md`](artifacts/v2/report.md) | Auto-generated v0.2 development report (exploratory label, seed/sensitivity/calibration tables) |
| [`artifacts/v2/results.json`](artifacts/v2/results.json) | v2 metadata, config, ridge selection, seed records, calibration diagnostics, Holm-adjusted contrasts |
| [`artifacts/v2/manifest.json`](artifacts/v2/manifest.json) | SHA-256 manifest of outputs/inputs, environment, git state, config hash, runtime |
| `artifacts/v2/performance_*.csv` | Per-seed, seed-averaged, and summary performance tables for 16 strategies |
| `artifacts/v2/bootstrap_holm.csv` | Paired block-bootstrap contrasts with raw and Holm p-values |
| `artifacts/v2/cost_sensitivity.csv` | Sharpe/return/drawdown at 0/5/10/20/50 bps |
| `artifacts/v2/subperiod_robustness.csv` | Subperiod/exclusion-window Sharpe and drawdowns |
| `artifacts/v2/monthly_returns_*.csv`, `weights.npz` | Monthly per-seed/seed-averaged returns and saved weights |
| [`artifacts/v3/report.md`](artifacts/v3/report.md) | Auto-generated v0.3 research-grade development report (20 strategies, 3 seeds, PSR/DSR, conformal variants) |
| [`artifacts/v3/results.json`](artifacts/v3/results.json) | v3 metadata, factor-risk summary, seed records, calibration variants, PSR/DSR, Holm contrasts |
| [`artifacts/v3/manifest.json`](artifacts/v3/manifest.json) | SHA-256 manifest over 13 v3 outputs, input hashes, environment, git state, runtime |
| `artifacts/v3/performance_*.csv`, `multiple_testing.csv` | Per-seed/seed-averaged performance, summary stats, and PSR/DSR inference |
| `artifacts/v3/bootstrap_holm.csv`, `cost_sensitivity.csv`, `subperiod_robustness.csv` | Multiplicity-adjusted and robustness tables |
| `artifacts/v3/monthly_returns_*.csv`, `weights.npz` | v3 monthly returns and saved weights for all 20 strategies x 3 seeds |
| [`artifacts/v4/report.md`](artifacts/v4/report.md) | Auto-generated v0.4 implementation report (feasibility, performance, sector, bootstrap, capacity tables) |
| [`artifacts/v4/results.json`](artifacts/v4/results.json) | v4 metadata, v3 input hashes, config, sector/delta summaries, strict JSON |
| [`artifacts/v4/manifest.json`](artifacts/v4/manifest.json) | SHA-256 manifest over 15 v4 outputs, inputs (panel/ADV/v3/sector map), environment, git state |
| [`artifacts/v4/performance_*.csv`, `overlay_delta.csv`](artifacts/v4/overlay_delta.csv) | Per-seed/seed-averaged/summary performance for base/impact/overlay; paired bootstrap and Holm contrasts |
| `artifacts/v4/sector_exposure*.csv`, `capacity_curves.csv`, `capacity_summary.csv` | Post-trade/pre-trade sector concentration, feasibility diagnostics, and fixed-policy AUM capacity curves |
| `artifacts/v4/impact_sensitivity*.csv` | Impact-parameter (eta) sensitivity of drag and Sharpe at reference/max AUM |
| `artifacts/v4/overlay_weights.npz`, `monthly_returns_overlay.csv` | Overlay base/prev weights (3 seeds x 20 strategies x 96 months) and monthly net returns |
| [`data/processed/adv_usd.npz`](data/processed/adv_usd.npz), [`data/sector_map.csv`](data/sector_map.csv) | Separately stored trailing-63-day median dollar volume (262 x 50) and static sector labels |
| `assets/architecture.svg`, `assets/headline_results.png` | README diagrams generated from the implementation and committed artifacts |

**Expected checks for an independent rerun:** `artifacts/performance.csv` should contain
1/N Sharpe ≈ 0.865, Michaud ≈ 0.861, DFL deterministic ≈ 0.642, plug-in MVO ≈ 0.622, and
DFL adaptive ≈ 0.608; the primary bootstrap comparison should have ΔSharpe ≈ −0.014 with a
CI spanning zero; factor conformal coverage should be near 0.97 with full-space coverage
under the factor radius at 0. Small differences at solver tolerance are expected. The v2
development output is checked via `artifacts/v2/report.md` and `manifest.json`.
For v4, `artifacts/v4/manifest.json` should verify, overlay turnover violations should be
zero, test sector breach frequency should be zero, 1/N overlay Sharpe should be ≈ 0.874,
and no overlay-vs-base contrast should have Holm p < 0.05.

---

## Project structure

```text
calibrated-allocation/
├── README.md                       # overview, v0.4 upgrades, architecture, results, reproducibility
├── CHANGELOG.md                    # v0.1.0 → v0.4.0 changes
├── LICENSE                         # MIT
├── CITATION.cff                    # machine-readable citation metadata
├── pyproject.toml, requirements.txt # v0.4 console script, pinned dependencies
├── .github/workflows/ci.yml        # Ubuntu + Windows tests; quick v3/v4 smoke runs
├── assets/
│   ├── architecture.svg            # end-to-end pipeline diagram
│   └── headline_results.png        # four-panel results summary from artifacts
├── data/
│   ├── raw/                        # cached Yahoo Finance prices, volume, risk-free yield
│   ├── sector_map.csv              # static coarse GICS-like sector labels for the universe
│   └── processed/                  # panel.npz (unchanged), universe metadata, adv_usd.npz
├── src/calibrated_allocation/
│   ├── config.py                   # splits, portfolio constraints, sector map, model config
│   ├── data.py                     # download, universe selection, point-in-time panel + ADV
│   ├── covariance.py               # LW linear/nonlinear, RMT cleaning, factor geometry
│   ├── portfolio.py                # CVXPY solvers, CVXPYlayers QP/SOCP, drift weights
│   ├── models.py                   # ForecastNet, ScaleNet, quantile pre-training, ridge, DFL
│   ├── conformal.py                # projected scores, pooled CQR, Mondrian regime calibration
│   ├── baselines.py                # HRP, HERC, Black–Litterman, Michaud
│   ├── metrics.py                  # performance, drawdown, bootstrap inference
│   ├── experiment.py               # v1 orchestration, backtest, diagnostics, plots
│   ├── v2.py                       # v0.2 development suite: seeds, ridge, Mondrian, sensitivity
│   ├── v3.py                       # v0.3 development suite: factor risk, weighted/ACI conformal, PSR/DSR
│   ├── implementation.py           # sector matrix, phase-in bounds, ADV-impact, overlay QP
│   ├── v4.py                       # v0.4 implementation overlay profile on verified v3 policies
│   ├── diagnostics.py              # Holm, cost sensitivity, subperiods, seed summaries
│   ├── validation.py               # panel/artifact invariants, strict JSON, manifest verification
│   ├── provenance.py               # SHA-256 manifest, environment, git capture
│   ├── reporting.py                # automatic v2/v3 Markdown reports
│   ├── reporting_v4.py             # automatic v0.4 implementation overlay report
│   ├── cli.py, __main__.py         # calibrated-allocation CLI entry point
├── scripts/
│   ├── run_all.py                  # one-command optional refresh + run + validate + tests
│   ├── run_experiment.py           # v1 confirmatory run
│   ├── download_data.py            # refresh raw data and rebuild panel + ADV
│   ├── make_tables.py              # regenerate full v1 markdown tables
│   ├── robustness.py               # post-hoc subperiod robustness
│   ├── overfit_diagnostic.py       # exploratory overfit-MSE and ridge diagnostics
│   ├── curse_synthetic.py          # illustrative synthetic curse DGP
│   ├── instability_local.py        # post-hoc local perturbation diagnostic
│   └── make_readme_assets.py       # rebuild README results figure
├── artifacts/                      # v1 confirmatory outputs: results.json, CSV/NPZ/PT, figures
│   ├── v2/                         # v0.2 development outputs: report.md, manifest.json, tables
│   ├── v3/                         # v0.3 factor/conformal development outputs
│   └── v4/                         # v0.4 implementation overlay outputs: report, tables, weights
├── reports/                        # brief, contract, claim matrix, verifier, red-team, v4 protocol/summary
├── tests/                          # 45 pytest tests (leakage, layer, conformal, v2/v3/v4, CLI, schema)
├── WORKLOG.md, DECISIONS.md        # running state and material decisions
```

---

## Research integrity and limitations

This is a research prototype and a negative-result report, not an investment product.

1. **Survivorship and universe look-ahead.** The universe requires complete 2002–2026
   history and uses 2003–2004 dollar volume. Absolute Sharpes are upward-biased; the
   relative comparison assumes survival is a common shock. No CRSP/WRDS or point-in-time
   index membership was available.
2. **One path, 94 months.** The test period is dominated by US mega-cap concentration and
   includes COVID, the 2022 drawdown, and the 2023–2025 rally. Bootstrap intervals assume
   approximate stationarity. v1 did not measure training-seed variance; v0.2 adds it in an
   **exploratory development profile on the same test path**, which does not create a new
   holdout.
3. **Weak plug-in comparator.** Training-tail early stopping selected epoch 1, so the
   pre-registered MSE plug-in is effectively at initialization. Exploratory ridge (Sharpe
   0.661) and 400-epoch MSE (0.773) plug-ins beat it pointwise but still trail 1/N (0.865).
   The experiment does not establish that DFL loses to a *well-trained* plug-in.
4. **Disclosed test-set peek in A1.** A ridge feature-alignment diagnostic inspected test R²
   ≈0.04% before the early-stopping amendment. It was not a strategy metric and did not
   select the final model, but it is a test-set peek and lowers confidence.
5. **Conformal coverage is residual coverage.** The factor set covers the projected
   realized-return residual, not the conditional mean. Realized-return noise (~6.2%)
   dominates the forecast scale (~0.04%); full-space coverage under the factor radius is 0%.
   The learned radius is constant at initialization, so the "adaptive" method is not
   actually tested.
6. **Common cap, not exact turnover matching.** All strategies share a 0.30 L1 turnover cap
   and 10 bps cost; realized one-way turnover still ranges 0.025–0.148.
7. **Synthetic diagnostic is illustrative.** The synthetic DGP uses an assumed forecast
   dispersion (0.2× return), not the fitted forecast scale; its percentages describe that
   assumed world, not real markets.
8. **Implementation approximations.** Nonlinear shrinkage uses the `nonlinshrink` wrapper;
   RMT cleaning and HERC are simplified comparators; CVXPYlayers uses SCS fallback in the
   installed wheel. v0.4 adds a **proxy** implementation layer (static sector map,
   adjusted-close × volume ADV proxy, quadratic temporary impact on fixed-policy capacity
   curves); it still excludes live trading, taxes, borrow/short, permanent/nonlinear
   impact, intraday execution, and point-in-time GICS/consolidated tape data.
9. **v2/v3 are exploratory.** The v0.2/v0.3 profiles reuse the 2019–2026 test path to
   evaluate methodological upgrades (ridge, quantile radius, Mondrian, seeds, costs, Holm,
   factor risk, weighted/ACI conformal, PSR/DSR). Those results are development evidence
   only; a fresh universe/holdout is required for a new confirmatory claim.
10. **v4 is exploratory, attribution is unidentified, and impact is parameter-dependent.**
    The overlay is a combined QP policy: sector caps force material deviations from
    concentrated v3 targets, while cost/impact-aware damped tracking also changes
    non-breaching strategies (1/N and HERC gain slightly despite no cap binding). The
    overlay improves point estimates for all 20 strategies here but none survives Holm
    adjustment; 1/N remains top. The 25% cap is enforced post-trade at rebalances, not
    pathwise intra-month (pre-trade drift exceeds it in ~55% of strategy-months), sector
    labels are static, impact uses an uncalibrated quadratic temporary proxy (eta=0.10;
    at eta=1.0 drag is ~10x and capacity curves look materially worse), and the ADV proxy
    is adjusted-close times reported volume. Capacity curves re-price fixed weights and
    are not adaptive re-optimizations at each AUM.

Full audit trail: [research brief](reports/research_brief.md),
[red-team memo](reports/red_team_memo.md), [verification record](reports/verification_record.md),
[claim–evidence matrix](reports/claim_evidence_matrix.md).

---

## Tests and verification

```bash
pytest -q
```

The **45 tests** cover:

- portfolio constraints, turnover cap, drift-adjusted weights, and invalid-argument checks;
- differentiable layer forward equality with CVXPY using **separate** full risk `R` and
  compact factor `B`, deterministic QP equality, and finite-difference gradient checks;
- point-in-time invariance to heterogeneous future price shocks, split disjointness, target
  demeaning, and projected Mahalanobis ↔ pseudoinverse consistency;
- covariance PSD and orientation, HRP/HERC simplex, Black–Litterman fixed point, Michaud
  simplex;
- finite-sample conformal order statistic, `+inf` edge case, synthetic coverage, and
  factor-vs-full coverage separation;
- **v0.2:** panel/artifact validation and tamper detection, scale-head pinball pre-training
  state sensitivity, ridge alpha selection/demeaning, Mondrian regime conformal calibration,
  Holm adjustment, cost sensitivity, subperiod robustness, seed summaries, deterministic
  SHA-256 manifests, CLI `info`/`validate`, and strict result schemas;
- **v0.3:** factor covariance PSD/trace/effective rank, weighted conformal quantile,
  causal online ACI, PSR/DSR, solver validation;
- **v0.4:** sector CSV/map completeness, impact unit/formula identities, phase-in turnover
  feasibility, real 9-sector >14 pp breach handling, minimum compliance-turnover lower
  bound, constrained-overlay feasibility, config infeasibility rejection, ADV
  alignment/positivity, v4 artifact/manifest/weight/schema checks, recomputation of
  overlay and base-linear returns/Sharpes and drift identity from saved weights, and CLI
  version/validation;
- performance/drawdown/bootstrap identities and strict `results.json` schema.

Independent verification: see [`reports/verification_record.md`](reports/verification_record.md).
The verifier recomputed all headline Sharpes from `weights.npz` and `panel.npz`, confirmed
weights/constraints and strict JSON, and reported **PASS**. The verifier did not re-run the
full training script; it verified consistency against the committed panel and artifacts.
A separate v0.4 verification and red-team check is recorded in
[`reports/verification_record.md`](reports/verification_record.md) and
[`reports/red_team_memo.md`](reports/red_team_memo.md).

End-to-end reproducibility check: see
[`reports/reproducibility_check.md`](reports/reproducibility_check.md). A fresh virtual
environment passed the v1 test suite, and a clean copy of the repository reran the full v1
experiment with exit 0 and regenerated all Sharpe ratios, coverage values, and weights with
zero difference from the committed artifacts. This was a same-machine reproducibility
check, not an independent external replication; no fresh Yahoo Finance download was
performed. v2 verification is supported by the automatic SHA-256 manifest, environment
capture, strict validation, and the CI quick-smoke job; v3 and v4 are additionally checked
by manifests that verify saved outputs (v4 also verifies the v3 manifest and input hashes),
strict JSON validation, 45 passing tests, and CI quick v3/v4 smoke runs. No independent
external replication of v3 or v4 has been performed.

---

## Citation and references

If you use this code or its results, please cite the repository using
[`CITATION.cff`](CITATION.cff):

```bibtex
@software{calibrated_allocation_2026,
  title  = {Calibrated Allocation: Decision-Focused Learning with Differentiable Optimization},
  author = {{Calibrated Allocation contributors}},
  year   = {2026},
  url    = {https://github.com/kira-ml/calibrated-allocation},
  note   = {Pre-registered out-of-sample study with negative-result report}
}
```

Key methodological references (full verification table in
[`reports/source_log.md`](reports/source_log.md)):

- **Michaud (1989)**, *The Markowitz Optimization Enigma*, *Financial Analysts Journal*
  45(1), 31–42 — error maximization and optimizer's curse.
- **Donti, Amos & Kolter (2017)**, task-based end-to-end learning; **Amos & Kolter (2017)**,
  OptNet; **Agrawal et al. (2019)**, differentiable convex optimization layers.
- **Ledoit & Wolf (2004, 2020)**, linear and analytical nonlinear covariance shrinkage.
- **López de Prado (2016)**, HRP; **Raffinot (2018)**, HERC; **Black & Litterman (1992)**,
  global portfolio optimization.
- **Romano, Patterson & Candès (2019)**, conformalized quantile regression.
- **Mohajerin Esfahani & Kuhn (2018)**, data-driven distributionally robust optimization.
- **Almgren & Chriss (2000)**, *Optimal Execution of Portfolio Transactions*, Journal of
  Risk 3(2) — temporary/permanent market-impact cost; v0.4 uses the convex temporary-impact
  special case, not the full optimal-execution trajectory.

## License

MIT — see [`LICENSE`](LICENSE). Research use only; not investment advice.
