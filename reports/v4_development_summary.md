# v0.4 Development Summary (Exploratory)

**Status:** exploratory/development financial-implementation overlay on the verified saved
v3 policies and the same frozen 50-stock panel and 2019–2026 test path used by v1–v3. It
is **not** a fresh confirmatory holdout; the v1 confirmatory verdict (**REJECT adoption of
adaptive conformal DFL**) remains controlling. **Seeds:** 20261217, 20261218, 20261219.
**Test months:** 94 (2019-01 to 2026-10). **Runtime:** 445.7 s on CPU.
**Artifacts:** `artifacts/v4/` (`report.md`, `results.json`, `manifest.json`, 15 hashed
outputs). **Protocol:** `reports/v4_development_protocol.md`.
**Run provenance:** generated off-tree from source commit `34b2b70` on a clean working tree
(v4 manifest records `git.dirty=false`, 15 outputs and 7 input hashes); the artifacts were
then copied into `artifacts/v4/`.

## What v0.4 adds

- **25% sector-concentration cap enforced post-trade at each rebalance** via a static,
  coarse GICS-like sector map read from `data/sector_map.csv` (checked against
  `config.SECTOR_BY_TICKER`), with a phase-in that reduces aggregate over-cap sector
  exposure by at most 14 percentage points per month. Because minimum L1 turnover to reduce
  aggregate sector excess `d` is `2d`, compliance uses at most 0.28, inside the 0.30
  L1 turnover cap. The cap is **not** a pathwise intra-month constraint: drift can push pre-trade
  exposure above 25% and it is corrected at the next rebalance; if a pre-trade breach
  exceeds 14 pp in aggregate, the phase-in can leave post-trade exposure above 25% for
  multiple rebalances by design.
- **Feasibility diagnostic:** lower-bound minimum L1 turnover needed to reach a 25% cap
  from each saved v3 strategy's test-month weights.
- **Liquidity/market-impact proxy:** separately cached trailing 63-trading-day median
  dollar-volume table (`data/processed/adv_usd.npz`, leaving `panel.npz` byte-identical);
  convex quadratic temporary-impact cost
  `cost_i = 0.5 * eta * sigma_i * (AUM / ADV_i) * dw_i^2` in monthly percent, with
  `eta = 0.10` (**uncalibrated modeling coefficient**), reference AUM `$1bn`, and an
  `eta` sensitivity grid `{0.1, 0.5, 1.0, 2.5}`. This is a proxy, not the full
  Almgren–Chriss optimal-execution model.
- **Overlay QP (a new combined policy, not pure projection):** tracks each saved v3 target
  with quadratic tracking weight 100, prices 10 bps linear trading cost plus temporary
  impact, and enforces full investment, 0–10% weights, the 0.30 L1 turnover cap, and
  phase-in sector bounds. Tracking weight 100 was raised from 10 after a single-seed smoke
  diagnostic found weak target tracking; this development-stage design choice is
  disclosed. The overlay starts from the same equal-weight warm-up convention as v3 and is
  constrained from the first warm-up rebalance.
- **Additional diagnostics/engineering:** pre-trade drift exposure and drift-identity
  checks, fixed-policy capacity curves across `$0.1–10bn`, impact-parameter sensitivity,
  45 passing tests (including real 9-sector >14 pp breach and artifact re-computation of
  returns/Sharpes/drift), strict JSON, and 15-output manifest. `calibrated-allocation
  validate` checks the ADV table, v4 schema, and accepts `overlay_weights.npz`.

## Headline v0.4 results (exploratory, 3 seeds, 94 test months)

Seed-averaged annualized net Sharpe (central value is the Sharpe of the seed-averaged
monthly net return series; `Base impact` re-prices impact at $1bn on fixed v3 weights;
`Overlay` is the combined sector/cost/impact-aware QP policy at eta=0.10).

| Strategy | Base linear | Base + impact | Overlay | Overlay geo % | Overlay max DD % | Overlay 1-way TO |
|---|---:|---:|---:|---:|---:|---:|
| 1/N | 0.865 | 0.865 | **0.874** | 17.56 | −22.20 | 0.015 |
| Michaud | 0.861 | 0.859 | 0.872 | 17.94 | −25.05 | 0.121 |
| HERC | 0.816 | 0.815 | 0.822 | 15.17 | −19.69 | 0.108 |
| HRP | 0.763 | 0.762 | 0.779 | 13.73 | −18.95 | 0.097 |
| Robust MVO, full | 0.670 | 0.669 | 0.756 | 12.95 | −19.16 | 0.087 |
| DFL deterministic | 0.620 | 0.619 | 0.698 | 12.16 | −18.68 | 0.036 |
| DFL adaptive + ACI | 0.611 | 0.607 | 0.693 | 12.29 | −21.77 | 0.108 |
| DFL adaptive (pooled CQR) | 0.609 | 0.605 | 0.693 | 12.28 | −21.66 | 0.105 |
| Plug-in MVO (MSE) | 0.607 | 0.606 | 0.691 | 12.04 | −18.68 | 0.036 |
| Ridge + factor covariance | 0.635 | 0.627 | 0.681 | 13.12 | −20.66 | 0.145 |
| MinVar + factor covariance | 0.620 | 0.620 | 0.689 | 11.95 | −19.27 | 0.032 |

**Key findings:**

1. **A raw hard 25% sector cap is infeasible under the v3 0.30 L1 turnover cap for
   concentrated targets.** The saved v3 strategies breach 25% in a mean 83.3% of test
   months (up to 100%); the lower-bound L1 turnover needed to comply (ignoring box limits,
   so a lower bound) exceeds 0.30 in 8.5–56% of months across strategies (e.g. DFL adaptive
   variants 50–56%, MinVar LW linear 39%, MinVar factor 43%, Michaud 36%). This is why v0.4
   uses a bounded phase-in and why the overlay is a sector-constrained policy.
2. **The overlay satisfies post-trade constraints, but pre-trade drift exceeds the cap.**
   Across 5,760 solves, maximum L1 turnover is 0.300000001 (excess 1e-9, zero violations),
   and post-trade test-month sector exposures are all at or below 25% (breach frequency 0;
   phase/cap bound binds in 82.3% of test strategy-months, 95–100% for concentrated
   policies). However, the 25% cap is enforced at rebalance after trading, not intra-month:
   pre-trade drift breaches 25% in a mean **54.8%** of test strategy-months, with a maximum
   pre-trade sector exposure of **30.8%** (Michaud). The largest pre-trade excess (5.8 pp)
   was below the 14 pp monthly phase-in budget, so in this run bounds equaled 25% and
   post-trade compliance held; larger breaches would phase over multiple rebalances.
3. **Overlay point estimates are higher for all 20 strategies, but the contrast is a new
   combined policy and none survives Holm.** ΔSharpe over the capacity-priced base ranges
   +0.007 (HERC) to +0.100 (MinVar LW nonlinear), median +0.086. Only HRP (raw p=0.013,
   Holm p=0.260), Black–Litterman (raw p=0.047, Holm p=0.893), and plug-in MVO (raw
   p=0.049, Holm p=0.893) have raw p<0.05; **zero** Holm-adjusted p<0.05. Crucially, the
   overlay QP also changes trading through cost/impact-aware damped tracking: 1/N and HERC
   have **no** sector-cap breach or binding cap, yet ΔSharpe is +0.009 and +0.007 and 1/N
   one-way turnover roughly halves (0.028 → 0.015), while concentrated strategies must
   deviate from base targets to meet the 25% cap (mean L1 tracking 0.04–0.34). Overlay
   volatility often rises slightly (e.g., DFL adaptive calibrated 14.12% → 14.35%) while
   returns rise more. The contrast therefore mixes sector-cap reallocation, damped
   rebalancing/cost savings, and impact savings; **attribution to the sector cap alone is
   not identified**, and no pure-projection or cap-disabled decomposition was run. 1/N
   remains the top overlay point estimate (0.874), just above Michaud (0.872); no DFL
   variant overturns the 1/N or simple-baseline ranking, and the v1 REJECT verdict stands.
4. **Impact is small only at the chosen eta=0.10 and grows strongly with AUM and eta.**
   At eta=0.10, maximum annualized impact drag across strategies is 0.128% (base) / 0.102%
   (overlay) at $1bn, rising to 1.276% / 1.018% at $10bn. Because cost is exactly linear in
   eta, at eta=1.0 drag would be 1.276% / 1.018% at $1bn and 12.76% / 10.18% at $10bn;
   ridge + factor covariance base Sharpe would fall 0.627 → 0.555 at $1bn and to −0.166 at
   $10bn (overlay weights 0.681 → 0.624 → 0.056). Eta is uncalibrated, so capacity
   conclusions are parameter-dependent; deterministic impact-cost bootstrap p=0 is
   mechanical, not sampling evidence.
5. **Inference and provenance.** Bootstrap p-values are descriptive percentile-tail
   summaries from paired moving-block resampling (block 6, 2000 draws), not null-centred
   formal tests; Holm adjustment over the 20 correlated strategies is descriptive. The
   report caption distinguishes Sharpe of the seed-averaged return series from the std of
   per-seed Sharpes. The saved v3 manifest is verified before loading; `panel.npz` remains
   byte-identical; ADV and sector map are separately hashed inputs; 15 v4 outputs are
   hashed; strict JSON and 45 tests pass.

## Decision and limits

- **Decision:** ship v0.4 as an exploratory implementation layer and engineering upgrade.
  Do **not** change the v1 REJECT adoption decision or characterize overlay Sharpe gains
  as confirmatory alpha or as a pure sector-cap effect.
- **Limits:** same survivorship-biased Yahoo panel and 2019–2026 path; static coarse
  sector labels (not point-in-time GICS); post-trade rebalance-only cap with pre-trade
  drift breaches; adjusted-close times reported-volume ADV proxy (not consolidated tape);
  uncalibrated eta with a convex quadratic temporary-impact proxy (no permanent/nonlinear
  impact, intraday execution, taxes, borrow/short); fixed-policy capacity curves;
  94 months and 3 seeds; no retraining under constraints; no independent external
  replication of v4.
- **Reversal/next confirmatory step:** fresh point-in-time universe or post-2026 holdout
  with point-in-time sector classifications, consolidated tape liquidity, calibrated
  nonlinear/permanent impact and multi-day execution, a pre-specified decomposition of
  constraint vs cost/damped-tracking effects, and retraining under constraints; adopt only
  if a pre-registered constrained policy beats 1/N and simple baselines with controlled
  multiplicity and stable capacity. Until then prefer 1/N / simple diversified baselines
  in this universe.
