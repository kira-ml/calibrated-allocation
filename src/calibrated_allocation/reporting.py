"""Automatic Markdown reporting for flagship v2 development artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _f(x, d: int = 3) -> str:
    if x is None:
        return "—"
    try:
        v = float(x)
        if not np.isfinite(v):
            return "—"
        return f"{v:.{d}f}"
    except Exception:  # noqa: BLE001
        return str(x)


def _md_table(
    df: pd.DataFrame, cols: list[str], headers: list[str] | None = None
) -> str:
    headers = headers or cols
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_v2_report(
    output_dir: Path,
    results: dict,
    perf_long: pd.DataFrame,
    perf_summary: pd.DataFrame,
    avg_perf: pd.DataFrame,
    boot: dict,
    cost_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    calib_records: list[dict],
) -> Path:
    output_dir = Path(output_dir)
    lines: list[str] = []
    lines.append("# Calibrated Allocation v2 — Development Profile Report\n")
    lines.append(
        "**Label:** exploratory/development suite on the same frozen 50-stock panel and "
        "2019–2026 test path previously used by the v1 confirmatory study. This report "
        "does **not** replace the pre-registered v1 negative result and is not a fresh "
        "out-of-sample confirmation.\n"
    )
    lines.append(
        f"- **Seeds:** {', '.join(str(s) for s in results['meta']['seeds'])}\n"
        f"- **Test months:** {results['meta']['n_test_months']}\n"
        f"- **Runtime:** {_f(results.get('runtime_seconds'), 1)} s\n"
        f"- **Git commit at run:** `{results['meta']['git_commit']}`\n"
        f"- **Generated:** {results['meta']['run_date']}\n"
    )

    lines.append("## What v2 adds\n")
    lines.append(
        "- Ridge plug-in comparator with alpha selected on a training tail only.\n"
        "- State-conditioned scale-head pre-training by pinball regression on training residuals.\n"
        "- Mondrian (ex-ante volatility-regime) adaptive conformal multipliers.\n"
        "- Multi-seed DFL/MSE replication with seed mean/std/min/max.\n"
        "- Cost sensitivity (0/5/10/20/50 bps) from fixed weights and gross returns.\n"
        "- Holm-adjusted paired block-bootstrap contrasts.\n"
        "- Automatic report, manifest with SHA-256 hashes, and environment capture.\n"
    )

    lines.append("## Panel validation\n")
    p = results["meta"]["panel"]
    lines.append(
        f"Months **{p['n_months']}**, assets **{p['n_assets']}**, asset features "
        f"**{p['n_asset_features']}**, state features **{p['n_state_features']}**, "
        f"minimum covariance eigenvalue **{_f(p['min_cov_eigenvalue'], 3)}**. "
        f"Target cross-sectional mean absolute deviation: **{_f(p['target_mean_abs'], 3)}**.\n"
    )

    lines.append("## Stronger baseline and seed training\n")
    lines.append(
        f"Ridge alpha selected on the training tail: **{results['ridge'].get('alpha')}**; "
        f"validation MSE **{_f(results['ridge'].get('val_mse'), 3)}**.\n"
    )
    tr_rows = []
    fq_rows = []
    for rec in results["seed_records"]:
        tr_rows.append(
            {
                "seed": rec["seed"],
                "MSE best epoch": rec["mse_info"].get("best_epoch"),
                "DFL-det best": rec["dfl_det_info"].get("best_epoch"),
                "DFL-ad best": rec["dfl_adaptive_info"].get("best_epoch"),
                "scale pinball": _f(rec.get("scale_pretrain_final"), 4),
                "seconds": _f(rec.get("seconds"), 1),
            }
        )
        for model_name, splits in rec["forecast_quality"].items():
            q = splits.get("test", {})
            fq_rows.append(
                {
                    "seed": rec["seed"],
                    "model": model_name,
                    "test R²": _f(q.get("r2_zero_benchmark"), 4),
                    "test rank IC": _f(q.get("mean_rank_ic"), 4),
                }
            )
    lines.append(
        _md_table(
            pd.DataFrame(tr_rows),
            [
                "seed",
                "MSE best epoch",
                "DFL-det best",
                "DFL-ad best",
                "scale pinball",
                "seconds",
            ],
        )
    )
    lines.append("")
    if fq_rows:
        lines.append("### Test forecast quality\n")
        lines.append(
            _md_table(
                pd.DataFrame(fq_rows), ["seed", "model", "test R²", "test rank IC"]
            )
        )
        lines.append("")

    lines.append("## Seed-averaged performance\n")
    lines.append(
        "Metrics below average monthly net returns across seeds for each strategy and use "
        "the common 0.30 L1 turnover cap, 10 bps baseline cost, and seed-averaged turnover.\n"
    )
    show = avg_perf.sort_values("sharpe", ascending=False).copy()
    show["strategy"] = show["strategy"].astype(str)
    show["sharpe"] = show["sharpe"].map(lambda x: _f(x))
    show["ann_geometric_return_pct"] = show["ann_geometric_return_pct"].map(
        lambda x: _f(x, 2)
    )
    show["ann_vol_pct"] = show["ann_vol_pct"].map(lambda x: _f(x, 2))
    show["max_drawdown_pct"] = show["max_drawdown_pct"].map(lambda x: _f(x, 2))
    show["cvar_5pct_month"] = show["cvar_5pct_month"].map(lambda x: _f(x, 2))
    show["avg_one_way_turnover"] = show["avg_one_way_turnover"].map(lambda x: _f(x, 3))
    lines.append(
        _md_table(
            show,
            [
                "strategy",
                "sharpe",
                "ann_geometric_return_pct",
                "ann_vol_pct",
                "max_drawdown_pct",
                "cvar_5pct_month",
                "avg_one_way_turnover",
            ],
            [
                "Strategy",
                "Sharpe",
                "Ann. geo %",
                "Vol %",
                "Max DD %",
                "CVaR 5%",
                "1-way TO",
            ],
        )
    )
    lines.append("")

    key = [
        "dfl_adaptive_calibrated",
        "dfl_adaptive_mondrian",
        "dfl_deterministic",
        "mvo_ridge_plugin",
        "mvo_plugin",
        "equal_weight",
    ]
    var = perf_summary[perf_summary["strategy"].isin(key)].copy()
    if len(var):
        lines.append("### Seed variability (Sharpe)\n")
        var_show = pd.DataFrame(
            {
                "Strategy": var["strategy"],
                "N seeds": var["n_seeds"],
                "Mean": var["sharpe_mean"].map(lambda x: _f(x)),
                "Std": var["sharpe_std"].map(lambda x: _f(x)),
                "Min": var["sharpe_min"].map(lambda x: _f(x)),
                "Max": var["sharpe_max"].map(lambda x: _f(x)),
            }
        )
        lines.append(_md_table(var_show, list(var_show.columns)))
        lines.append("")

    lines.append("## Paired block bootstrap + Holm (seed-averaged returns)\n")
    rows = []
    for name, b in boot.items():
        rows.append(
            {
                "Contrast": name,
                "ΔSharpe": _f(b["delta_sharpe"]),
                "95% CI": f"[{_f(b['delta_sharpe_ci95'][0])}, {_f(b['delta_sharpe_ci95'][1])}]",
                "Δ ret %/yr": _f(b["delta_ann_excess_return_pct"], 2),
                "p raw": _f(b.get("p_raw"), 4),
                "p Holm": _f(b.get("p_holm"), 4),
                "Holm<.05": str(b.get("holm_significant_05")),
            }
        )
    lines.append(
        _md_table(
            pd.DataFrame(rows),
            [
                "Contrast",
                "ΔSharpe",
                "95% CI",
                "Δ ret %/yr",
                "p raw",
                "p Holm",
                "Holm<.05",
            ],
        )
    )
    lines.append("")

    lines.append("## Cost sensitivity (Sharpe, seed-averaged)\n")
    key_cost = cost_df[
        cost_df["strategy"].isin(
            [
                "dfl_adaptive_calibrated",
                "dfl_deterministic",
                "mvo_ridge_plugin",
                "mvo_plugin",
                "equal_weight",
            ]
        )
    ]
    if len(key_cost):
        piv = key_cost.pivot_table(
            index="strategy", columns="cost_bps", values="sharpe"
        )
        txt = piv.round(3).to_string()
        lines.append("```text\n" + txt + "\n```\n")
    lines.append("Full table: `cost_sensitivity.csv`.\n")

    lines.append("## Subperiod robustness (seed-averaged, 10 bps)\n")
    if len(sub_df):
        key_sub = sub_df[
            sub_df["strategy"].isin(
                [
                    "dfl_adaptive_calibrated",
                    "dfl_deterministic",
                    "mvo_ridge_plugin",
                    "mvo_plugin",
                    "equal_weight",
                ]
            )
        ]
        piv2 = key_sub.pivot_table(index="window", columns="strategy", values="sharpe")
        lines.append("```text\n" + piv2.round(3).to_string() + "\n```\n")

    lines.append("## Conformal calibration and radius diagnostics\n")
    crows = []
    for c in calib_records:
        crows.append(
            {
                "seed": c["seed"],
                "factor cov": _f(c["factor_coverage"]),
                "Mondrian cov": _f(c["mondrian_coverage"]),
                "full score cov": _f(c["full_score_coverage_under_factor_radius"]),
                "raw radius CV": _f(c["raw_radius_cv_test"], 4),
                "final radius CV": _f(c["final_radius_cv_test"], 4),
                "raw radius mean cal": _f(c["raw_radius_mean_calib"], 3),
                "final radius mean": _f(c["final_radius_mean_test"], 3),
            }
        )
    lines.append(_md_table(pd.DataFrame(crows), list(pd.DataFrame(crows).columns)))
    lines.append("")

    lines.append("## Interpretation and limits\n")
    lines.append(
        "- **This is development evidence, not confirmation.** The same test path was "
        "already used by v1; the v1 confirmatory verdict remains REJECT for adoption.\n"
        "- If the radius head now varies with state, that fixes the v1 degeneracy as an "
        "engineering/methodological demonstration, but coverage remains for the projected "
        "realized-return residual, not the conditional mean or full 50-d parameter.\n"
        "- Multi-seed spread quantifies training-seed sensitivity, not sampling uncertainty "
        "across market histories; it does not fix survivorship bias or the single 2019–2026 path.\n"
        "- Cost sensitivity assumes proportional linear costs and fixed weights; it does not "
        "model market impact, capacity, or re-optimization under different costs.\n"
        "- Holm adjustment covers only the declared v2 bootstrap family; other diagnostics "
        "remain exploratory.\n"
        "- No claim here establishes investability or superiority over 1/N on a fresh universe.\n"
    )
    lines.append("## Files\n")
    lines.append(
        "`results.json`, `environment.json`, `manifest.json`, `performance_by_seed.csv`, "
        "`performance_summary.csv`, `performance_seed_averaged.csv`, "
        "`monthly_returns_by_seed.csv`, `monthly_returns_seed_averaged.csv`, "
        "`bootstrap_holm.csv`, `cost_sensitivity.csv`, `subperiod_robustness.csv`, "
        "`weights.npz`.\n"
    )
    text = "\n".join(lines) + "\n"
    (output_dir / "report.md").write_text(text, encoding="utf-8")
    return output_dir / "report.md"


def write_v3_report(
    output_dir: Path,
    results: dict,
    perf_summary: pd.DataFrame,
    avg_perf: pd.DataFrame,
    boot: dict,
    cost_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    calib_records: list[dict],
    mt_df: pd.DataFrame,
) -> Path:
    output_dir = Path(output_dir)
    lines: list[str] = []
    lines.append("# Calibrated Allocation v3 — Research-Grade Development Report\n")
    lines.append(
        "**Label:** exploratory/development suite on the same frozen 50-stock panel and "
        "2019–2026 test path previously used by v1/v2. This is **not** a fresh confirmatory "
        "holdout and does not replace the pre-registered v1 REJECT verdict.\n"
    )
    lines.append(
        f"- **Seeds:** {', '.join(str(s) for s in results['meta']['seeds'])}\n"
        f"- **Test months:** {results['meta']['n_test_months']}\n"
        f"- **Runtime:** {_f(results.get('runtime_seconds'), 1)} s\n"
        f"- **Git state:** `{results['meta'].get('git_commit', 'unknown')}`\n"
        f"- **Generated:** {results['meta']['run_date']}\n"
    )
    lines.append("## What v3 adds to v0.2\n")
    lines.append(
        "- Statistical factor covariance: top-k PCA systematic component plus diagonal residual.\n"
        "- New risk-model strategies: `minvar_factor`, `mvo_ridge_factor`.\n"
        "- Weighted conformal CQR (exponential age weights) and causal online ACI radius updates.\n"
        "- Probabilistic Sharpe Ratio (PSR) and Deflated Sharpe Ratio (DSR) with trial-count deflation.\n"
        "- Solver hierarchy: Clarabel primary, OSQP QP fallback, SCS final fallback, plus primal feasibility validation.\n"
        "- 20 strategies, 3 model seeds, Holm-adjusted contrasts, cost/subperiod sensitivity, manifest.\n"
    )
    fr = results.get("factor_risk", {})
    lines.append("## Factor risk model\n")
    lines.append(
        f"Top-k factors **{fr.get('k')}**; mean effective rank {_f(fr.get('mean_effective_rank_original'), 2)} "
        f"→ {_f(fr.get('mean_effective_rank_factor'), 2)} (1 = one factor, N = isotropic). "
        f"Ridge alpha: **{results.get('ridge', {}).get('alpha')}**; tail validation MSE "
        f"**{_f(results.get('ridge', {}).get('val_mse'), 3)}**.\n"
    )
    lines.append("## Seed-averaged performance (20 strategies, 10 bps, common cap)\n")
    show = avg_perf.sort_values("sharpe", ascending=False).copy()
    for c in (
        "sharpe",
        "ann_geometric_return_pct",
        "ann_vol_pct",
        "max_drawdown_pct",
        "cvar_5pct_month",
        "avg_one_way_turnover",
    ):
        if c in show.columns:
            show[c] = show[c].map(
                lambda x, d=(3 if c in ("sharpe", "avg_one_way_turnover") else 2): _f(
                    x, d
                )
            )
    lines.append(
        _md_table(
            show,
            [
                "strategy",
                "sharpe",
                "ann_geometric_return_pct",
                "ann_vol_pct",
                "max_drawdown_pct",
                "cvar_5pct_month",
                "avg_one_way_turnover",
            ],
            [
                "Strategy",
                "Sharpe",
                "Ann. geo %",
                "Vol %",
                "Max DD %",
                "CVaR 5%",
                "1-way TO",
            ],
        )
    )
    lines.append("")
    lines.append("## Multiple-testing-aware Sharpe inference\n")
    mt_show = mt_df.sort_values("dsr", ascending=False).copy()
    for c, d in (("psr", 3), ("dsr", 3), ("sr0_annual", 3), ("trial_sr_variance", 4)):
        mt_show[c] = mt_show[c].map(lambda x, d=d: _f(x, d))
    lines.append(
        _md_table(
            mt_show,
            ["strategy", "psr", "dsr", "sr0_annual", "n_trials"],
            ["Strategy", "PSR", "DSR", "SR0 annual", "Trials"],
        )
    )
    lines.append("")
    lines.append("## Paired block bootstrap + Holm (seed-averaged returns)\n")
    rows = []
    for name, b in boot.items():
        rows.append(
            {
                "Contrast": name,
                "ΔSharpe": _f(b["delta_sharpe"]),
                "95% CI": f"[{_f(b['delta_sharpe_ci95'][0])}, {_f(b['delta_sharpe_ci95'][1])}]",
                "Δ ret %/yr": _f(b["delta_ann_excess_return_pct"], 2),
                "p raw": _f(b.get("p_raw"), 4),
                "p Holm": _f(b.get("p_holm"), 4),
                "Holm<.05": str(b.get("holm_significant_05")),
            }
        )
    lines.append(
        _md_table(
            pd.DataFrame(rows),
            [
                "Contrast",
                "ΔSharpe",
                "95% CI",
                "Δ ret %/yr",
                "p raw",
                "p Holm",
                "Holm<.05",
            ],
        )
    )
    lines.append("")
    lines.append("## Shift-aware conformal calibration\n")
    crows = []
    for c in calib_records:
        crows.append(
            {
                "seed": c["seed"],
                "pooled": _f(c["factor_coverage"]),
                "Mondrian": _f(c["mondrian_coverage"]),
                "weighted": _f(c["weighted_coverage"]),
                "online ACI": _f(c["aci_coverage"]),
                "full score": _f(c["full_score_coverage"]),
                "raw CV": _f(c["raw_radius_cv_test"], 3),
                "ACI q init→final": f"{_f(c['aci_q_init'], 2)}→{_f(c['aci_q_final'], 2)}",
            }
        )
    lines.append(_md_table(pd.DataFrame(crows), list(pd.DataFrame(crows).columns)))
    lines.append("")
    lines.append("## Robustness: cost and subperiod (seed-averaged)\n")
    key_cost = cost_df[
        cost_df["strategy"].isin(
            [
                "dfl_adaptive_calibrated",
                "dfl_adaptive_weighted",
                "dfl_adaptive_aci",
                "mvo_ridge_plugin",
                "mvo_ridge_factor",
                "mvo_plugin",
                "equal_weight",
            ]
        )
    ]
    if len(key_cost):
        lines.append(
            "```text\n"
            + key_cost.pivot_table(
                index="strategy", columns="cost_bps", values="sharpe"
            )
            .round(3)
            .to_string()
            + "\n```\n"
        )
    key_sub = sub_df[
        sub_df["strategy"].isin(
            [
                "dfl_adaptive_calibrated",
                "dfl_adaptive_aci",
                "mvo_ridge_plugin",
                "mvo_ridge_factor",
                "equal_weight",
            ]
        )
    ]
    if len(key_sub):
        lines.append(
            "```text\n"
            + key_sub.pivot_table(index="window", columns="strategy", values="sharpe")
            .round(3)
            .to_string()
            + "\n```\n"
        )
    lines.append("## Interpretation and limits\n")
    lines.append(
        "- v3 is a **development suite on the v1 test path**; no result here is a fresh confirmatory claim.\n"
        "- PSR/DSR are computed from seed-averaged returns with trial count equal to the declared 20-strategy v3 family; they are descriptive, not a substitute for a holdout.\n"
        "- Factor covariance uses top-k spectral systematic risk plus diagonal residual; it is a statistical factor model, not a fundamental risk model.\n"
        "- Weighted CQR and online ACI are shift-aware diagnostics; online ACI uses only past realized residuals at each decision date, but has no finite-sample guarantee under arbitrary shift.\n"
        "- Coverage remains for projected realized-return residuals, not conditional means or full 50-d parameters.\n"
        "- Costs are linear and weights are fixed between rebalances; no market impact/capacity model is included.\n"
    )
    lines.append(
        "## Files\n`results.json`, `environment.json`, `manifest.json`, `performance_by_seed.csv`, `performance_summary.csv`, `performance_seed_averaged.csv`, `multiple_testing.csv`, `bootstrap_holm.csv`, `cost_sensitivity.csv`, `subperiod_robustness.csv`, `monthly_returns_*.csv`, `weights.npz`.\n"
    )
    path = output_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
