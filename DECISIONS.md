# Decisions

## D0 — Preserve v1 confirmatory artifacts; isolate v2 as exploratory (2026-12-17)

**Decision:** keep v1 `artifacts/` and reports unchanged; write v0.2 development-profile
outputs to `artifacts/v2/` and label them exploratory because they reuse the same
2019–2026 test path.

**Alternatives:** overwrite v1 artifacts with v2; or immediately treat v2 as
confirmatory.

**Consequence:** no new confirmatory claim; v2 is a methodological/engineering upgrade.
A fresh universe or holdout is required to confirm the v2 improvements.

**Reversal:** pre-register a new universe/protocol, run v2 once, and evaluate with the same
decision discipline.

## D1 — Fixed-universe Yahoo Finance panel (2026-12-17)

**Decision:** Use 50 liquid US large caps with complete Yahoo Finance history from 2002
through November 2026, selected by 2003–2004 median dollar volume.

**Alternatives:** CRSP/WRDS (no access); point-in-time S&P membership (no access); ETF
universe (cleaner survival but weaker equity cross-section signal).

**Consequence:** Survivorship bias inflates all strategies' absolute performance and may
interact with momentum/quality signals. Relative comparisons remain informative under the
assumption that survival bias is a common shock. Do not present absolute Sharpe as
investable.

**Reversal:** Re-run with CRSP/WRDS point-in-time constituents; if the DFL-vs-plug-in
difference changes sign or significance, the result is not robust.

## D2 — Fixed chronological splits and no test-set tuning (2026-12-17)

**Decision:** Train 2005–2015, conformal calibration 2016–2018, test 2019–2026.

**Alternatives:** Walk-forward annual refits; rolling training windows; using calibration
for hyperparameter selection.

**Consequence:** Calibration is exchangeable only if the 2016–2018 and 2019–2026 regimes are
not too different. Hyperparameters are untuned on test, so DFL may be under- or
over-trained. This is conservative for validity.

## D3 — Common turnover cap and cost model (2026-12-17)

**Decision:** Give every strategy the same 0.30 L1 turnover cap (15% one-way monthly) and
charge 10 bps per unit traded. MVO-type strategies also include the cost in their objective;
tracking baselines are constrained by the cap.

**Alternatives:** Natural turnover with no cap; matching average turnover ex post by
calibrating separate penalties; higher-frequency rebalancing.

**Consequence:** Turnover is matched by construction when the cap binds, so net comparison
is not a turnover artifact. The cap is tight relative to unconstrained MVO and may truncate
signal; sensitivity to the cap is a limitation.

## D4 — Partial (factor-projected) conformal ambiguity headline (2026-12-17)

**Decision:** Headline adaptive robust model uses a top-5 factor-projected ellipsoid; the
full 50-dimensional conformal ellipsoid is a fixed robust baseline and diagnostic.

**Consequence:** Coverage is claimed only for the projected parameter. Full-space coverage
under the factor radius is reported and is not claimed. This is a deliberate response to
the known full-dimensional DRO collapse toward 1/N.

**Reversal:** If the factor projection discards the economically dominant error directions,
full robust MVO with a better-designed tractable set (e.g., separable factor + idio budget)
may be preferable.
## D5 ? v0.2 development profile contents (2026-12-17)

**Decision:** add Ridge comparator, quantile-pretrained radius head, Mondrian calibration,
three seeds, cost/subperiod sensitivity, Holm adjustment, validation, manifest, CLI, CI, and
auto-report as a separate `v2` profile.

**Alternatives:** leave the prototype unchanged; rewrite from scratch; silently overwrite v1.

**Consequence:** stronger engineering and diagnostics, but added complexity and more
comparisons. Holm adjusts only the declared v2 contrast family; all v2 results remain
exploratory until replicated.

## D6 ? Radius pre-training and calibration semantics (2026-12-17)

**Decision:** pre-train ScaleNet with pinball regression on training residuals, then apply
pooled CQR and Mondrian regime calibration on 2016?2018. Coverage is reported for the
projected realized-return residual, not the conditional mean.

**Alternatives:** keep constant-initialized radius (v1); claim conditional-mean coverage.

**Consequence:** in the full 3-seed v2 run the raw radius varies with state (CV 0.24–0.40 vs
near zero in v1), but test factor coverage fell to 0.702/0.904/0.883 across seeds (Mondrian
0.745/0.883/0.915). State dependence is not validated as a conditional-mean or robust
out-of-sample uncertainty set; shift-aware/blocked/online conformal calibration is required
next. Do not overstate adaptivity.
## D7 ? v0.3 research-grade development profile (2026-12-18)

**Decision:** add statistical factor covariance, factor-risk strategies, weighted and
online-ACI conformal variants, PSR/DSR inference, and solver hardening as a separate v3
profile on the same frozen panel/test path. Preserve v1 confirmatory and v2 artifacts.

**Alternatives:** claim v3 upgrades as confirmatory; or leave v2 as the endpoint.

**Consequence:** v3 is explicitly exploratory. Factor covariance is a spectral statistical
model (not a fundamental risk model); weighted/ACI are shift diagnostics, not finite-sample
guarantees; PSR/DSR use the declared 20-strategy trial family. A fresh universe or post-2026
holdout remains required for new confirmatory claims.

**Reversal:** pre-register fresh holdout with blocked/online conformal calibration and
replicate before changing the v1 REJECT adoption decision.

## D8 - v0.4 financial-implementation overlay (2026-12-18)

**Decision:** add hard 25% sector-concentration caps (with a 14 percentage-point/month aggregate over-cap reduction phase-in that preserves the 30% L1 turnover cap), a separately stored trailing-ADV liquidity table, quadratic temporary market-impact pricing, fixed-policy capacity curves, and a tracking overlay of verified v3 policies as an exploratory v0.4 development profile. Preserve v1 confirmatory and v2/v3 development artifacts.

**Alternatives:** document capacity qualitatively without code; force a hard sector cap inside the existing 0.30 turnover cap (infeasible in a material fraction of months for concentrated strategies); modify `panel.npz` to add ADV fields (rejected because it would change prior input hashes for no economic reason).

**Consequence:** `data/processed/panel.npz` remains byte-identical; ADV lives in `data/processed/adv_usd.npz`. Sector labels are static coarse approximations, ADV is an adjusted-close times reported-volume proxy, impact is an uncalibrated convex quadratic temporary proxy (eta=0.10 with a sensitivity grid), the sector cap is enforced post-trade at rebalances (pre-trade drift can exceed it), and capacity curves re-price fixed weights rather than re-optimizing at each AUM. The overlay is a new combined QP policy (sector constraints plus cost/impact-aware damped tracking); even non-breaching 1/N and HERC change slightly, so overlay Sharpe differences are not identified as a pure sector-cap effect. All v4 results are exploratory; the v1 REJECT adoption verdict remains controlling.

**Reversal:** a fresh point-in-time universe or post-2026 holdout with point-in-time sector classifications, consolidated tape liquidity, nonlinear/permanent impact and multi-day execution, and retraining under constraints would be required for a confirmatory implementation-capacity claim.
