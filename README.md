# Calibrated Allocation

### Decision-Focused Learning with Differentiable Optimization for Portfolio Construction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-25%20passing-1b9e77)](#tests-and-verification)
[![CPU-only](https://img.shields.io/badge/compute-CPU--only-1f78b4)](#reproducibility)
[![License: MIT](https://img.shields.io/badge/license-MIT-d95f02)](LICENSE)
[![Reproducible research](https://img.shields.io/badge/research-reproducible-e7298a)](reports/research_brief.md)

**Calibrated Allocation** is an open, CPU-reproducible research testbed for a practical
question in quantitative investing: *does training a return forecaster through a
differentiable, cost-aware portfolio layer actually improve out-of-sample portfolios — or
is the optimizer's curse better treated with simpler shrinkage and risk controls?*

The repository contains the complete pipeline — point-in-time data engineering, covariance
estimation, neural forecasting, a differentiable convex optimization layer, conformal
ambiguity calibration, 14 allocation strategies, backtesting, statistical inference, and
research-integrity artifacts — together with a **pre-registered 94-month out-of-sample test**
and a transparent **negative-result-first** report.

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
[Research contract](reports/research_contract.md)

---

## Contents

- [Why this project exists](#why-this-project-exists)
- [What you can do with it](#what-you-can-do-with-it)
- [Architecture](#architecture)
- [Headline results](#headline-results)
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
4. **Training and evaluation** (`experiment.py`) — MSE plug-in pre-training, DFL
   fine-tuning, conformal calibration on 2016–2018, 94-month backtest, bootstrap inference,
   and artifact generation.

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

> **Verifier and red-team outcome.** The independent verifier passed all 25 tests and
> artifact-consistency checks. The independent red-team confirmed the **REJECT** verdict
> while requiring the adaptive-radius, coverage-target, weak-comparator, and test-peek
> caveats to be made explicit. See [`reports/verification_record.md`](reports/verification_record.md)
> and [`reports/red_team_memo.md`](reports/red_team_memo.md).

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

### Run the pre-registered experiment

```bash
python scripts/run_experiment.py
```

This trains the MSE and DFL models, calibrates the conformal radius, runs all 14 strategies
plus the oracle over the 94 test months, computes bootstrap and diagnostic statistics, and
writes the outputs listed in [Results and artifacts](#results-and-artifacts). It overwrites
existing artifacts; commit or copy them first if you want to compare runs.

**Fast audit without retraining:**

```bash
pytest -q                              # 25 tests: leakage, layer, conformal, metrics, schema
python scripts/make_tables.py          # rebuild reports/generated_tables.md from results.json
python scripts/robustness.py           # post-hoc subperiod Sharpe table from saved returns
python scripts/make_readme_assets.py   # rebuild assets/headline_results.png from saved artifacts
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
python scripts/download_data.py        # rebuilds data/raw/* and data/processed/panel.npz
```

### What "reproducible" means here

- **Cached inputs:** `data/raw/` (prices, volume, risk-free yield) and
  `data/processed/panel.npz` are committed, so the pre-registered result does not depend
  on live vendor availability.
- **Pinned environment:** versions are fixed in `requirements.txt` and `pyproject.toml`.
  A fresh virtual environment installed from the instructions above passed all 25 tests
  (Windows, Python 3.10; pip resolved `diffcp 1.1.8` with NumPy 1.26.4).
- **Deterministic seeds:** global seed `20261217`; model seeds, Michaud resimulation keys,
  and bootstrap seeds are fixed in code.
- **Recorded provenance:** `artifacts/results.json` records git commit, run date, Python
  and PyTorch versions, split sizes, model configuration, and experiment configuration.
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
| `assets/architecture.svg`, `assets/headline_results.png` | README diagrams generated from the implementation and committed artifacts |

**Expected checks for an independent rerun:** `artifacts/performance.csv` should contain
1/N Sharpe ≈ 0.865, Michaud ≈ 0.861, DFL deterministic ≈ 0.642, plug-in MVO ≈ 0.622, and
DFL adaptive ≈ 0.608; the primary bootstrap comparison should have ΔSharpe ≈ −0.014 with a
CI spanning zero; factor conformal coverage should be near 0.97 with full-space coverage
under the factor radius at 0. Small differences at solver tolerance are expected.

---

## Project structure

```text
calibrated-allocation/
├── README.md                       # project overview, architecture, results, reproducibility
├── LICENSE                         # MIT
├── CITATION.cff                    # machine-readable citation metadata
├── pyproject.toml, requirements.txt
├── assets/
│   ├── architecture.svg            # end-to-end pipeline diagram
│   └── headline_results.png        # four-panel results summary from artifacts
├── data/
│   ├── raw/                        # cached Yahoo Finance prices, volume, risk-free yield
│   └── processed/                  # point-in-time panel.npz and universe metadata
├── src/calibrated_allocation/
│   ├── config.py                   # splits, portfolio constraints, model/experiment config
│   ├── data.py                     # download, universe selection, point-in-time features
│   ├── covariance.py               # LW linear/nonlinear, RMT cleaning, factor geometry
│   ├── portfolio.py                # CVXPY solvers, CVXPYlayers QP/SOCP, drift weights
│   ├── models.py                   # ForecastNet, ScaleNet, MSE and DFL training
│   ├── conformal.py                # projected scores, finite-sample conformal calibration
│   ├── baselines.py                # HRP, HERC, Black–Litterman, Michaud
│   ├── metrics.py                  # performance, drawdown, bootstrap inference
│   └── experiment.py               # orchestration, backtest, diagnostics, plots
├── scripts/
│   ├── run_experiment.py           # pre-registered end-to-end run
│   ├── download_data.py            # refresh raw data and rebuild panel
│   ├── make_tables.py              # regenerate full markdown tables
│   ├── robustness.py               # post-hoc subperiod robustness
│   ├── overfit_diagnostic.py       # exploratory overfit-MSE and ridge diagnostics
│   ├── curse_synthetic.py          # illustrative synthetic curse DGP
│   ├── instability_local.py        # post-hoc local perturbation diagnostic
│   └── make_readme_assets.py       # rebuild README results figure
├── artifacts/                      # results.json, CSV/NPZ/PT outputs, logs, figures
├── reports/                        # brief, contract, claim matrix, verifier, red-team, sources
├── tests/                          # 25 pytest tests (leakage, layer, conformal, metrics, schema)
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
   approximate stationarity; no training-seed variance was measured.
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
   installed wheel. No live-trading, capacity, tax, or market-impact model is included.

Full audit trail: [research brief](reports/research_brief.md),
[red-team memo](reports/red_team_memo.md), [verification record](reports/verification_record.md),
[claim–evidence matrix](reports/claim_evidence_matrix.md).

---

## Tests and verification

```bash
pytest -q
```

The 25 tests cover:

- portfolio constraints, turnover cap, drift-adjusted weights, and invalid-argument checks;
- differentiable layer forward equality with CVXPY using **separate** full risk `R` and
  compact factor `B`, deterministic QP equality, and finite-difference gradient checks;
- point-in-time invariance to heterogeneous future price shocks, split disjointness, target
  demeaning, and projected Mahalanobis ↔ pseudoinverse consistency;
- covariance PSD and orientation, HRP/HERC simplex, Black–Litterman fixed point, Michaud
  simplex;
- finite-sample conformal order statistic, `+inf` edge case, synthetic coverage, and
  factor-vs-full coverage separation;
- performance/drawdown/bootstrap identities and strict `results.json` schema.

Independent verification: see [`reports/verification_record.md`](reports/verification_record.md).
The verifier recomputed all headline Sharpes from `weights.npz` and `panel.npz`, confirmed
weights/constraints and strict JSON, and reported **PASS**. The verifier did not re-run the
full training script; it verified consistency against the committed panel and artifacts.

End-to-end reproducibility check: see
[`reports/reproducibility_check.md`](reports/reproducibility_check.md). A fresh virtual
environment passed all 25 tests, and a clean copy of the repository reran the full
experiment with exit 0 and regenerated all Sharpe ratios, coverage values, and weights with
zero difference from the committed artifacts. This was a same-machine reproducibility
check, not an independent external replication; no fresh Yahoo Finance download was
performed.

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

## License

MIT — see [`LICENSE`](LICENSE). Research use only; not investment advice.
