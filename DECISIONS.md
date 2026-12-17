# Decisions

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
