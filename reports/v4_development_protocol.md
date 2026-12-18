# v0.4 Development Protocol: Sector Constraints and Liquidity/Capacity Overlay

**Status:** exploratory/development protocol fixed before the full 3-seed v0.4 run
(2026-12-18). It is **not** a fresh pre-registered confirmatory test: it uses the same
frozen 2019-2026 panel and test path as v1-v3, and v1 remains the controlling
confirmatory verdict (**REJECT adoption of adaptive conformal DFL**).

## Six-line contract

- **Decision.** Choose whether v0.4 ships a reproducible financial-implementation layer
  (hard sector-concentration limits, liquidity/market-impact capacity analysis, and a
  constrained overlay of saved v3 policies) as a development profile, without changing
  the v1 adoption verdict.
- **Question.** What do a 25% sector cap, the existing 0.30 L1 turnover cap, 10 bps
  linear cost, and quadratic temporary market impact at a reference AUM do to the saved
  v3 target policies; is a hard sector cap feasible under the turnover cap; and how do
  fixed-policy capacity curves degrade with AUM?
- **Mode.** Engineering verification plus exploratory empirical development on an
  already-used test path.
- **Stakes.** False positive: presenting a sector-cap-induced performance change or a
  coarse capacity curve as confirmatory alpha or as a fresh out-of-sample result. False
  negative: omitting realistic implementation constraints from the research platform.
- **Scope.** 50-stock frozen universe, 94 test months (2019-01 to 2026-10), 3 saved v3
  seeds (`20261217`, `20261218`, `20261219`), and the declared 20-strategy v3 family.
  No model retraining; targets are the saved v3 weights, after verifying the v3 output
  manifest.
- **Stop rule.** Run the overlay once with the fixed configuration below; stop when
  overlay feasibility, capacity curves, paired moving-block bootstrap intervals, Holm
  adjustment within each contrast family, and the artifact manifest are computed. No
  test-set tuning; report regardless of direction.

## Design frozen before the full run

1. **Saved v3 inputs.** `artifacts/v3` output manifest must verify before loading
   `results.json` and `weights.npz`. The overlay reconstructs the 96-month backtest grid
   (two warm-up months plus 94 test months) and asserts that `test_positions` equals the
   frozen test split.
2. **Sector map.** Static GICS-like sector labels for the 50-stock universe, stored in
   `data/sector_map.csv` and `config.SECTOR_BY_TICKER`. Coarse fixed classification, not
   point-in-time GICS history.
3. **Liquidity table.** `data/processed/adv_usd.npz` stores trailing 63-trading-day
   median dollar volume ending at the last trading day on or before each rebalance date.
   Dollar volume is adjusted close times reported volume from the frozen Yahoo panel
   (liquidity proxy, not consolidated tape). The table is validated for date/universe
   alignment, shape, finiteness, and positivity; it is stored separately so
   `data/processed/panel.npz` and all prior manifests remain byte-identical.
4. **Sector compliance.** Hard 25% cap per sector. If the pre-trade portfolio breaches a
   sector cap, aggregate over-cap exposure is reduced by at most 14 percentage points per
   month, allocated proportionally to each breaching sector's excess. Because the
   minimum L1 turnover needed to reduce aggregate sector excess by `d` is `2d`, the
   design satisfies `2 * 0.14 = 0.28`, inside the 0.30 L1 turnover cap. Bounds are time-varying and
   always at least the 25% cap; a sector cap whose sector budgets cannot sum to one is
   rejected before running.
5. **Overlay QP.** At each rebalance, choose weights `w` to minimize
   `0.5 * 100 * ||w - target||^2 + 0.10 * ||w - w_prev||_1 + sum_i c_i (w_i - w_prev_i)^2`
   in monthly percent units, subject to `sum(w)=1`, `0 <= w_i <= 0.10`, L1 turnover
   `<= 0.30`, and `G'w <= sector_bounds`. The target is the saved v3 post-trade weight
   vector. Temporary impact coefficients are
   `c_i = 0.5 * eta * sigma_i * (AUM / ADV_i)` with `eta=0.10`, `sigma_i` the
   Ledoit-Wolf monthly volatility in percent, and `AUM=$1bn` at the reference point.
   Impact cost for trade `dw_i` is `c_i * dw_i^2`; the 0.5 is the standard integrated
   linear temporary-impact convention. Solver hierarchy is the existing deterministic
   Clarabel -> OSQP (QP) -> SCS path with full constraint/feasibility validation.
   **Disclosure:** a single-seed smoke run showed that tracking weight 10 allowed large
   deviations even for non-binding equal-weight targets; tracking weight was raised to
   100 before the full run to keep the overlay faithful to the base target. This is a
   development-stage design choice informed by smoke diagnostics, not a pre-registered
   confirmatory design; v4 is exploratory either way.
6. **Warm-up and initialization.** As in v3, all strategies start from equal weights at
   the first warm-up rebalance (2018-11). The overlay enforces sector and turnover
   constraints from that first warm-up rebalance, so sector compliance is maintained by
   induction. Warm-up returns/costs are excluded from test-period metrics, matching
   v1-v3. v3 strategies themselves accumulate sector concentration during warm-up and
   the test period.
7. **Capacity curves.** For each seed/strategy and each path (`base` saved v3 weights,
   `overlay` weights), re-price quadratic impact on the same monthly trades at
   AUM grid `{0.1, 0.5, 1.0, 2.5, 5.0, 10.0}` billion USD, holding weights fixed at the
   reference-AUM policy. Net return = gross return - 10 bps x L1 turnover - impact;
   report annualized Sharpe, geometric return, max drawdown, one-way turnover, and
   annualized impact drag. Only the reference-AUM overlay is optimized with impact; this
   is a fixed-policy capacity curve, not adaptive re-optimization at each AUM.
8. **Inference.** Per strategy, paired moving-block bootstrap (block 6 months, 2000
   resamples, RNG seed 20261218) on seed-averaged monthly net returns for (a) overlay
   minus base priced with impact at the reference AUM, and (b) base with impact minus
   base linear cost. Report raw two-sided bootstrap p-values and Holm-adjusted p-values
   within each 20-strategy contrast family. Intervals are descriptive over one path and
   three model seeds; no confirmatory decision is attached.

## Exploratory hypotheses and readouts

| ID | Hypothesis | Readout | Disconfirmer |
|---|---|---|---|
| H4.1 | A hard 25% sector cap with the 0.30 L1 turnover cap is infeasible from saved v3 weights for concentrated strategies in a material fraction of months. | Base breach frequency and lower-bound `min L1 comply > 0.30` frequency by strategy. | Most strategies have zero/near-zero breach or compliance needs <=0.30. |
| H4.2 | The phase-in overlay satisfies the 25% sector cap and 0.30 turnover cap throughout the test window for every seed/strategy. | Max test sector exposure, max L1 turnover, cap violations, tracking L1 vs base target. | Any constraint violation beyond tolerance or unresolved cap breach in test months. |
| H4.3 | Temporary impact at $1bn is small relative to 10 bps linear costs for liquid large caps, and capacity curves degrade monotonically with AUM. | Impact drag and Sharpe curves across AUM grid for base and overlay. | Large $1bn impact drag or non-degradation at higher AUM. |
| H4.4 | The sector/capacity overlay changes net Sharpe for concentrated strategies; direction is not pre-signed and is not an alpha claim. | Seed-averaged Sharpe table, bootstrap Delta Sharpe intervals and Holm p-values, tracking deviation. | No material difference, or differences explained by weak target tracking rather than constraints. |

## Known limitations registered up front

- Same frozen survivorship-biased universe and 2019-2026 test path as v1-v3; not fresh
  out-of-sample evidence and cannot reverse v1's REJECT verdict.
- Static sector labels approximate but do not reproduce point-in-time GICS history.
- ADV is an adjusted-price times reported-volume proxy from Yahoo, not point-in-time
  consolidated dollar volume; capacity estimates are approximate.
- Quadratic temporary impact is convex and tractable but omits permanent impact,
  nonlinear square-root impact, intraday execution, taxes, borrow/short constraints,
  and multi-day liquidation.
- Capacity curves re-price fixed weights; only one overlay is optimized under impact.
- 94 test months, 3 model seeds, one historical path; bootstrap intervals conditional
  and descriptive; 20-strategy family multiplicity handled only by declared Holm
  summaries.
- No retraining under sector/capacity constraints; this is an implementation layer on
  saved v3 policies, not a claim that constrained retraining would perform similarly.

## Post-run addendum (2026-12-18, exploratory)

After the first full 3-seed run and an independent red-team audit, wording was narrowed and
diagnostics were added before regenerating the v4 artifacts. No hypothesis, model target,
optimizer coefficient, or numerical result was changed:

1. The 25% cap is a **post-trade rebalance-date constraint**, not pathwise intra-month
   compliance. Pre-trade drift exposure (`prev @ G`) is now reported; drift can exceed 25%
   before it is corrected at the next rebalance.
2. `eta=0.10` is an uncalibrated quadratic temporary-impact proxy, not the full
   Almgren-Chriss optimal-execution convention. An impact sensitivity grid
   `{0.1, 0.5, 1.0, 2.5}` at reference and maximum AUM was added (`impact_sensitivity*.csv`).
3. Tracking weight 100 (raised from 10 after a single-seed smoke diagnostic) is disclosed
   in the report/summary/README. The overlay is a new combined QP policy combining sector
   caps with cost/impact-aware damped tracking; 1/N and HERC change slightly despite no
   binding cap, so attribution to the sector cap alone is not identified (no pure-projection
   or cap-disabled decomposition was run).
4. Bootstrap p-values are descriptive percentile-tail summaries, not null-centred formal
   tests; the deterministic base-impact-vs-base-linear accounting contrast is not treated
   as inferential; the report caption distinguishes Sharpe of the seed-averaged return
   series from the standard deviation of per-seed Sharpes.
5. The regenerated artifacts include `impact_sensitivity.csv` and
   `impact_sensitivity_by_seed.csv` (15 outputs total) plus pre-trade sector diagnostics.
