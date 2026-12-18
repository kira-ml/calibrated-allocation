"""Auto-generated Markdown report for the v0.4 implementation overlay."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .reporting import _f, _md_table


def write_v4_report(
    output_dir: Path,
    results: dict,
    avg_perf: pd.DataFrame,
    perf_summary: pd.DataFrame,
    sec_summary: pd.DataFrame,
    delta_df: pd.DataFrame,
    cap_summary: pd.DataFrame,
    impact_summary: pd.DataFrame,
) -> Path:
    output_dir = Path(output_dir)
    cfg = results["config"]
    summary = results["summary"]
    meta = results["meta"]
    git = meta.get("git", {})
    lines: list[str] = []
    lines.append(
        "# Calibrated Allocation v4 - Sector & Capacity Implementation Report\n"
    )
    lines.append(
        "**Label:** exploratory implementation-overlay analysis on the verified saved v3 "
        "policies and the same frozen 2019-2026 test path. No model retraining; not a fresh "
        "confirmatory claim. The v1 confirmatory verdict remains REJECT for adoption.\n"
    )
    lines.append(
        f"- **Seeds:** {', '.join(str(s) for s in meta['seeds'])}\n"
        f"- **Strategies:** {len(meta.get('strategies', []))}\n"
        f"- **Test months:** {meta['n_test_months']} ({meta['test_start']} to {meta['test_end']})\n"
        f"- **Runtime:** {_f(results.get('runtime_seconds'), 1)} s\n"
        f"- **Source commit at run:** `{meta.get('git_commit', 'unknown')}` "
        f"(manifest dirty flag: {git.get('dirty', 'unknown')}; dirty paths are listed in manifest.json)\n"
        f"- **Generated:** {meta['run_date']}\n"
        f"- **Saved v3 manifest verified:** {meta.get('v3_manifest_verified')} "
        f"({meta.get('v3_manifest_outputs')} outputs hashed); sector map CSV read and checked "
        "against `config.SECTOR_BY_TICKER`\n"
    )

    lines.append("## Implementation model\n")
    lines.append(
        f"- **Sector cap:** {_f(100 * float(cfg['sector_cap']), 0)}% per static GICS-like "
        "sector, enforced **post-trade at each rebalance**, not pathwise intra-month. Between "
        "rebalances, drift can push pre-trade exposure over the cap and it is corrected at the "
        "next rebalance. If pre-trade aggregate over-cap exposure exceeds the phase-in budget, "
        "aggregate excess is reduced by at most "
        f"{_f(100 * float(cfg['sector_reduction_cap']), 0)} percentage points per month, "
        "proportionally across breaching sectors, so minimum L1 turnover for compliance is "
        f"2 x reduction <= {_f(2 * float(cfg['sector_reduction_cap']), 2)}, inside the 0.30 "
        "L1 turnover cap. When initial excess is at most the budget, bounds collapse to the "
        "25% cap.\n"
        "- **Reference AUM and impact:** "
        f"${_f(cfg['aum_ref_bn'], 1)}bn reference AUM; per-asset temporary-impact proxy in "
        "monthly percent `0.5 * eta * sigma_i * (AUM / ADV_i) * dw_i^2`, with "
        f"`eta={_f(cfg['eta'], 2)}` (an **uncalibrated** modeling coefficient), "
        "`sigma_i = sqrt(diag(Ledoit-Wolf cov))` in monthly percent, and ADV equal to the "
        "trailing 63-trading-day median adjusted-close-times-reported-volume dollar volume. "
        "This is a convex quadratic proxy, not the full Almgren-Chriss optimal-execution "
        "model; an eta sensitivity grid is reported below.\n"
        "- **Overlay QP:** tracks the saved v3 target with quadratic tracking weight "
        f"`{_f(cfg['tracking_scale'], 1)}` (chosen before the full run after a single-seed "
        "smoke diagnostic found weight 10 allowed weak tracking; disclosed development-stage "
        "choice), prices 10 bps linear trading cost and temporary impact, and enforces full "
        "investment, 0-10% position bounds, the 0.30 L1 turnover cap, and phase-in sector "
        "bounds. Costs/returns are monthly percent. The overlay is therefore a new combined "
        "constraint/cost-aware QP policy, not a pure projection of base targets.\n"
        f"- **Overlay solves:** {summary['n_overlay_solves']}; phase/cap bound binding on "
        f"{_f(100 * summary['overlay_phase_bound_binding_freq_test'], 1)}% of test "
        "strategy-months (94 months x strategies x seeds); maximum L1 turnover "
        f"{_f(summary['max_overlay_turnover_l1'], 4)} "
        f"(cap {_f(summary['overlay_turnover_cap'], 2)}); turnover-cap violations: "
        f"{summary['overlay_turnover_cap_violations']}. Post-trade test-sector breach "
        f"frequency: {_f(summary['mean_overlay_breach_freq'], 4)}. Pre-trade drift breach "
        f"frequency across strategies: {_f(summary['mean_overlay_pretrade_breach_freq'], 3)}; "
        f"largest pre-trade sector exposure observed: "
        f"{_f(summary['max_overlay_pretrade_sector'], 3)}.\n"
        "- **Sector labels:** static coarse GICS-like map loaded from `data/sector_map.csv`; "
        "not a point-in-time GICS history.\n"
    )

    lines.append("## Feasibility of a hard 25% cap under the v3 turnover cap\n")
    lines.append(
        "Base columns are computed on the saved v3 test-month weights before the overlay. "
        "`min L1 comply` is the lower bound `2 * sum_k max(0, sector_k - cap)` ignoring box "
        "limits (box constraints can only raise it); if it exceeds 0.30, no portfolio can "
        "satisfy the sector cap in that month without violating turnover. This motivates the "
        "phase-in design.\n"
    )
    feas = sec_summary.copy()
    feas = feas[
        [
            "strategy",
            "base_breach_freq",
            "base_avg_max_sector",
            "base_median_min_l1_comply",
            "base_max_min_l1_comply",
            "base_frac_min_l1_gt_turnover_cap",
        ]
    ].sort_values("base_frac_min_l1_gt_turnover_cap", ascending=False)
    for col in (
        "base_breach_freq",
        "base_avg_max_sector",
        "base_median_min_l1_comply",
        "base_max_min_l1_comply",
        "base_frac_min_l1_gt_turnover_cap",
    ):
        feas[col] = feas[col].map(lambda x: _f(x, 3))
    lines.append(
        _md_table(
            feas,
            [
                "strategy",
                "base_breach_freq",
                "base_avg_max_sector",
                "base_median_min_l1_comply",
                "base_max_min_l1_comply",
                "base_frac_min_l1_gt_turnover_cap",
            ],
            [
                "Strategy",
                "Base breach freq",
                "Base avg max sector",
                "Median min L1 comply",
                "Max min L1 comply",
                "Frac min L1 > 0.30",
            ],
        )
    )
    lines.append("")

    lines.append("## Performance (seed-averaged series)\n")
    sharpe = avg_perf.pivot_table(index="strategy", columns="variant", values="sharpe")
    std_map = perf_summary.pivot_table(
        index="strategy", columns="variant", values="sharpe_std"
    )
    order = sharpe.sort_values("overlay", ascending=False).index
    perf_table = pd.DataFrame({"strategy": order})
    for variant, label in (
        ("base_linear", "Base linear"),
        ("base_impact", "Base + impact"),
        ("overlay", "Overlay"),
    ):
        vals = []
        for s in order:
            m = sharpe.loc[s, variant]
            sd = std_map.loc[s, variant] if s in std_map.index else float("nan")
            vals.append(f"{_f(m, 3)} ({_f(sd, 3)})")
        perf_table[label] = vals
    lines.append(
        "**Central value** is the annualized net Sharpe of the **seed-averaged monthly net "
        "return series**; the parenthetical value is the standard deviation of **per-seed "
        "Sharpes** (these are related but not identical statistics; see "
        "`performance_seed_averaged.csv` vs `performance_summary.csv`). `Base + impact` "
        f"prices impact at ${_f(cfg['aum_ref_bn'], 1)}bn on fixed v3 weights; `Overlay` is "
        "the combined sector/cost/impact-aware QP policy at the same reference AUM.\n"
    )
    lines.append(
        _md_table(
            perf_table,
            ["strategy", "Base linear", "Base + impact", "Overlay"],
            ["Strategy", "Base linear", "Base + impact @ ref", "Overlay @ ref"],
        )
    )
    lines.append("")

    detail = (
        avg_perf[avg_perf["variant"] == "overlay"].set_index("strategy").reindex(order)
    )
    detail_table = pd.DataFrame(
        {
            "Strategy": order,
            "Sharpe": [_f(detail.loc[s, "sharpe"], 3) for s in order],
            "Geom ret %/yr": [
                _f(detail.loc[s, "ann_geometric_return_pct"], 2) for s in order
            ],
            "Vol %/yr": [_f(detail.loc[s, "ann_vol_pct"], 2) for s in order],
            "Max DD %": [_f(detail.loc[s, "max_drawdown_pct"], 2) for s in order],
            "One-way turnover": [
                _f(detail.loc[s, "avg_one_way_turnover"], 3) for s in order
            ],
            "Impact drag %/yr": [
                _f(detail.loc[s, "ann_impact_drag_pct"], 2) for s in order
            ],
        }
    )
    lines.append("### Overlay risk and cost detail\n")
    lines.append(
        _md_table(
            detail_table,
            [
                "Strategy",
                "Sharpe",
                "Geom ret %/yr",
                "Vol %/yr",
                "Max DD %",
                "One-way turnover",
                "Impact drag %/yr",
            ],
        )
    )
    lines.append("")

    lines.append("## Sector concentration and tracking\n")
    sec = sec_summary.copy()
    sec = sec[
        [
            "strategy",
            "base_avg_max_sector",
            "overlay_avg_max_sector",
            "base_breach_freq",
            "overlay_breach_freq",
            "overlay_bind_freq",
            "mean_tracking_l1",
        ]
    ].sort_values("base_breach_freq", ascending=False)
    for col in (
        "base_avg_max_sector",
        "overlay_avg_max_sector",
        "base_breach_freq",
        "overlay_breach_freq",
        "overlay_bind_freq",
        "mean_tracking_l1",
    ):
        sec[col] = sec[col].map(lambda x: _f(x, 3))
    lines.append(
        _md_table(
            sec,
            [
                "strategy",
                "base_avg_max_sector",
                "overlay_avg_max_sector",
                "base_breach_freq",
                "overlay_breach_freq",
                "overlay_bind_freq",
                "mean_tracking_l1",
            ],
            [
                "Strategy",
                "Base avg max sector",
                "Overlay post-trade avg max sector",
                "Base breach freq",
                "Overlay post-trade breach freq",
                "Phase/cap bound bind freq",
                "Mean L1 vs base target",
            ],
        )
    )
    lines.append("")
    pre = sec_summary.copy()[
        [
            "strategy",
            "overlay_pretrade_avg_max_sector",
            "overlay_pretrade_max_sector",
            "overlay_pretrade_breach_freq",
        ]
    ].sort_values("overlay_pretrade_breach_freq", ascending=False)
    for col in (
        "overlay_pretrade_avg_max_sector",
        "overlay_pretrade_max_sector",
        "overlay_pretrade_breach_freq",
    ):
        pre[col] = pre[col].map(lambda x: _f(x, 3))
    lines.append("### Pre-trade drift exposure before rebalancing\n")
    lines.append(
        "The 25% cap is enforced post-trade at each rebalance. Strong sector moves during the "
        "month can push pre-trade exposure above 25%; these are measured from saved `prev__` "
        "weights at rebalance dates.\n"
    )
    lines.append(
        _md_table(
            pre,
            [
                "strategy",
                "overlay_pretrade_avg_max_sector",
                "overlay_pretrade_max_sector",
                "overlay_pretrade_breach_freq",
            ],
            [
                "Strategy",
                "Pre-trade avg max sector",
                "Pre-trade max sector",
                "Pre-trade >25% freq",
            ],
        )
    )
    lines.append("")
    lines.append(
        f"Mean test-month post-trade breach frequency across strategies: "
        f"{_f(summary['mean_overlay_breach_freq'], 3)} (base "
        f"{_f(summary['mean_base_breach_freq'], 3)}). Mean pre-trade drift breach frequency: "
        f"{_f(summary['mean_overlay_pretrade_breach_freq'], 3)}; largest pre-trade sector "
        f"exposure {_f(summary['max_overlay_pretrade_sector'], 3)}. In this run the largest "
        "pre-trade excess was below the 14pp monthly phase-in budget, so bounds equaled the "
        "25% cap and post-trade compliance held; larger breaches would phase over multiple "
        "rebalances by design.\n"
    )

    lines.append(
        "## Paired moving-block bootstrap (overlay minus capacity-priced base)\n"
    )
    lines.append(
        "Seed-averaged monthly net return differences, moving-block bootstrap (block 6 "
        "months). The intervals are descriptive percentiles conditional on the 3 saved model "
        "seeds and one historical path; `p raw` is a two-sided percentile-tail summary, not a "
        "null-centred formal test, and `p Holm` adjusts within the 20-strategy contrast family "
        "(strategies are correlated, so this is conservative and descriptive).\n"
    )
    dshow = delta_df[delta_df["contrast"] == "overlay_vs_base_impact"].copy()
    rows = []
    for _, r in dshow.iterrows():
        rows.append(
            {
                "Strategy": r["strategy"],
                "Delta Sharpe": _f(r["delta_sharpe"], 3),
                "95% CI": f"[{_f(r['delta_sharpe_ci95'][0], 3)}, {_f(r['delta_sharpe_ci95'][1], 3)}]",
                "P(>0)": _f(r["delta_sharpe_prob_gt0"], 3),
                "p raw": _f(r["p_raw"], 4),
                "p Holm": _f(r["p_holm"], 4),
            }
        )
    lines.append(
        _md_table(
            pd.DataFrame(rows),
            ["Strategy", "Delta Sharpe", "95% CI", "P(>0)", "p raw", "p Holm"],
        )
    )
    lines.append("")
    lines.append(
        "The base-impact-versus-base-linear contrast is deterministic cost accounting on the "
        "same trades, so its bootstrap tail probability is mechanically near zero; those rows "
        "are kept in `overlay_delta.csv` for accounting but are not inferential p-values.\n"
    )

    lines.append("## Impact-parameter sensitivity and capacity curves\n")
    lines.append(
        "`eta=0.10` is an **uncalibrated** modeling assumption. Because the impact cost is "
        "exactly linear in `eta`, the grid below shows how the capacity reading depends on it; "
        "all rows re-price fixed weights and do not re-optimize the overlay.\n"
    )
    drag = impact_summary.pivot_table(
        index=["path", "aum_bn"],
        columns="eta",
        values="avg_impact_drag_pct_ann_mean",
        aggfunc="max",
    )
    drag = drag.reset_index()
    drag = drag.rename(
        columns={c: f"eta={float(c):g}" for c in drag.columns if isinstance(c, (int, float))}
    )
    drag["path"] = drag["path"].astype(str)
    drag["aum_bn"] = drag["aum_bn"].map(lambda x: f"${_f(x, 1)}bn")
    for col in drag.columns:
        if col not in ("path", "aum_bn"):
            drag[col] = drag[col].map(lambda x: _f(x, 2))
    drag = drag.rename(columns={"path": "Path", "aum_bn": "AUM"})
    drag.columns = [str(c) for c in drag.columns]
    lines.append("### Maximum annualized impact drag across strategies (% of NAV)\n")
    lines.append(_md_table(drag, list(drag.columns), list(drag.columns)))
    lines.append("")
    sens = impact_summary.copy()
    sens = sens[sens["strategy"] == "mvo_ridge_factor"]
    for path, title in (("base", "Base weights"), ("overlay", "Overlay weights")):
        sub = sens[sens["path"] == path]
        if len(sub):
            piv = sub.pivot_table(
                index="aum_bn", columns="eta", values="sharpe_mean"
            ).reset_index()
            piv = piv.rename(
                columns={c: f"eta={float(c):g}" for c in piv.columns if isinstance(c, (int, float))}
            )
            piv["aum_bn"] = piv["aum_bn"].map(lambda x: f"${_f(x, 1)}bn")
            for col in piv.columns:
                if col != "aum_bn":
                    piv[col] = piv[col].map(lambda x: _f(x, 3))
            piv = piv.rename(columns={"aum_bn": "AUM"})
            piv.columns = [str(c) for c in piv.columns]
            lines.append(
                f"### Most impact-sensitive strategy: ridge + factor covariance ({title}) Sharpe\n"
            )
            lines.append(_md_table(piv, list(piv.columns), list(piv.columns)))
            lines.append("")

    lines.append("### Fixed reference-eta capacity curves (mean Sharpe across seeds)\n")
    key_names = [
        "equal_weight",
        "michaud",
        "mvo_plugin",
        "mvo_ridge_factor",
        "dfl_adaptive_calibrated",
        "dfl_adaptive_aci",
    ]
    lines.append(
        "Only key strategies are shown; all 20 strategies and both paths are in "
        "`capacity_summary.csv`.\n"
    )
    cap = cap_summary[cap_summary["strategy"].isin(key_names)]
    for path in ("base", "overlay"):
        sub = cap[cap["path"] == path]
        if len(sub):
            piv = sub.pivot_table(
                index="strategy", columns="aum_bn", values="sharpe_mean"
            )
            piv = piv.reindex([s for s in key_names if s in piv.index])
            piv.columns = [f"${_f(c, 1)}bn" for c in piv.columns]
            piv = piv.reset_index().rename(columns={"strategy": "Strategy"})
            piv.columns = [str(c) for c in piv.columns]
            for col in piv.columns[1:]:
                piv[col] = piv[col].map(lambda x: _f(x, 3))
            if path == "base":
                lines.append("**Base v3 weights, impact re-priced**\n")
            else:
                lines.append(
                    "**Overlay weights optimized at reference AUM, impact re-priced**\n"
                )
            lines.append(_md_table(piv, list(piv.columns), list(piv.columns)))
            lines.append("")

    lines.append("## Interpretation and limits\n")
    lines.append(
        "- This is an implementation overlay on fixed v3 target policies under an exploratory "
        "analysis, not retrained DFL under constraints.\n"
        "- **Attribution is not identified.** The overlay QP is a new combined policy: sector "
        "bounds plus cost/impact-aware damped tracking. Even strategies whose sector cap never "
        "binds (1/N, HERC) change slightly because the cost-aware tracking term alters turnover; "
        "concentrated strategies also reallocate materially. The reported Sharpe differences "
        "therefore mix sector-cap reallocation, damped rebalancing/cost savings, and impact "
        "savings; they are not a pure sector-cap effect, and a pure-projection or cap-disabled "
        "decomposition was not run. Tracking weight 100 was raised from 10 after a single-seed "
        "smoke diagnostic of tracking error; that development-stage choice is disclosed.\n"
        "- **The 25% cap is a rebalance-date post-trade constraint, not pathwise intra-month "
        "compliance.** Drift between rebalances pushes pre-trade exposure above 25% in a "
        "substantial fraction of test months (see table). Larger breaches than the 14pp monthly "
        "phase-in budget would require multiple rebalances to reach compliance.\n"
        "- **Impact magnitude is assumption-dependent.** `eta=0.10` is uncalibrated; at `eta=1` "
        "the maximum $1bn drag is about 1.28%/yr and the $10bn drag is about 12.8%/yr on base "
        "weights, materially changing the capacity conclusion. The quadratic temporary-impact "
        "proxy omits permanent/nonlinear impact, intraday execution, taxes, borrow/short, and "
        "uses adjusted-close-times-volume ADV rather than consolidated tape. Capacity curves "
        "re-price fixed weights and are not adaptive re-optimizations at each AUM.\n"
        "- **Inference is descriptive.** Bootstrap intervals have 94 months, 3 model seeds, one "
        "survivorship-biased historical path, correlated strategies, and percentile-tail "
        "p-values that are not null-centred; Holm adjustments are descriptive. The v1 REJECT "
        "verdict remains controlling.\n"
    )
    lines.append(
        "## Files\n`results.json`, `environment.json`, `manifest.json`, `report.md`, "
        "`performance_by_seed.csv`, `performance_summary.csv`, `performance_seed_averaged.csv`, "
        "`overlay_delta.csv`, `sector_exposure.csv`, `sector_exposure_by_seed.csv`, "
        "`capacity_curves.csv`, `capacity_summary.csv`, `impact_sensitivity.csv`, "
        "`impact_sensitivity_by_seed.csv`, `monthly_returns_overlay.csv`, "
        "`overlay_weights.npz`.\n"
    )
    path = output_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
