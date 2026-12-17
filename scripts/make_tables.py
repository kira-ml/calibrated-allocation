"""Generate markdown tables from artifacts/results.json and performance.csv."""

from __future__ import annotations

import json

import pandas as pd

from calibrated_allocation import config as C


def pct(x, d=2):
    if x is None:
        return "—"
    try:
        if x != x:
            return "—"
        return f"{x:.{d}f}"
    except Exception:
        return str(x)


def fmt(x, d=3):
    if x is None:
        return "—"
    try:
        if x != x:
            return "—"
        return f"{x:.{d}f}"
    except Exception:
        return str(x)


def main() -> None:
    res = json.loads((C.ARTIFACTS / "results.json").read_text(encoding="utf-8"))
    perf = pd.read_csv(C.ARTIFACTS / "performance.csv").set_index("strategy")
    order = [
        "equal_weight",
        "minvar_lw_linear",
        "minvar_lw_nonlinear",
        "minvar_rmt",
        "hrp",
        "herc",
        "black_litterman",
        "michaud",
        "mvo_plugin",
        "mvo_robust_full_fixed",
        "mvo_robust_factor_fixed",
        "dfl_deterministic",
        "dfl_adaptive_raw",
        "dfl_adaptive_calibrated",
        "oracle_mu",
    ]
    lines = ["# Generated Result Tables", ""]
    lines += [
        "All figures are out-of-sample over 94 test months (2019-01 to 2026-10), net of "
        "10 bps trading cost. The oracle uses look-ahead realized next-month returns.",
        "",
        "## Performance",
        "",
        "| Strategy | Sharpe | Ann. geo net % | Ann. vol % | Max DD % | CVaR 5% (%) | 1-way TO | Cost drag %/yr | Eff. N |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in order:
        if s not in perf.index:
            continue
        r = perf.loc[s]
        lines.append(
            f"| {s} | {fmt(r['sharpe'])} | {pct(r['ann_geometric_return_pct'])} | "
            f"{pct(r['ann_vol_pct'])} | {pct(r['max_drawdown_pct'])} | {pct(r['cvar_5pct_month'])} | "
            f"{pct(r.get('avg_one_way_turnover', float('nan')), 3)} | "
            f"{pct(r.get('ann_cost_drag_pct', float('nan')), 2)} | "
            f"{fmt(r.get('avg_effective_n', float('nan')), 1)} |"
        )
    lines += ["", "## Paired moving-block bootstrap (2000 resamples, block 6)", ""]
    lines += [
        "| Comparison | Δ Sharpe | 95% CI Sharpe | P(ΔSharpe>0) | Δ ann. excess % | 95% CI return | P(Δret>0) |",
        "|---|---:|---|---:|---:|---|---:|",
    ]
    for name, b in res["bootstrap"].items():
        lines.append(
            f"| {name} | {fmt(b['delta_sharpe'])} | [{fmt(b['delta_sharpe_ci95'][0])}, {fmt(b['delta_sharpe_ci95'][1])}] | "
            f"{pct(b['delta_sharpe_prob_gt0'], 3)} | {pct(b['delta_ann_excess_return_pct'])} | "
            f"[{pct(b['delta_ann_excess_return_ci95'][0])}, {pct(b['delta_ann_excess_return_ci95'][1])}] | "
            f"{pct(b.get('delta_ann_excess_prob_gt0', b.get('delta_ann_excess_return_prob_gt0')), 3)} |"
        )
    lines += ["", "## Forecast quality", ""]
    lines += [
        "| Model | Split | R² vs zero | MSE | Mean rank IC | Rank IC IR (ann.) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model_name, split_data in res["forecast_quality"].items():
        for split, q in split_data.items():
            lines.append(
                f"| {model_name} | {split} | {fmt(q['r2_zero_benchmark'], 4)} | {fmt(q['mse'], 3)} | "
                f"{fmt(q['mean_rank_ic'], 4)} | {fmt(q['rank_ic_ir_ann'], 3)} |"
            )
    lines += ["", "## Conformal coverage (test, nominal 90%)", ""]
    lines += [
        "| Object | Coverage | Mean score | Mean radius | N |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, c in res["conformal"]["coverage"].items():
        lines.append(
            f"| {name} | {pct(c['coverage'], 3)} | {fmt(c['mean_score'])} | {fmt(c['mean_radius'])} | {c['n']} |"
        )
    lines += ["", "### DFL-adaptive factor coverage by test year", ""]
    lines += [
        "| Year | Coverage | N | Mean score | Mean radius |",
        "|---|---:|---:|---:|---:|",
    ]
    for y, c in res["conformal"]["coverage"]["dfl_adaptive_factor"]["by_year"].items():
        lines.append(
            f"| {y} | {pct(c['coverage'], 3)} | {c['n']} | {fmt(c['mean_score'])} | {fmt(c['mean_radius'])} |"
        )
    lines += ["", "### DFL-adaptive factor coverage by ex-ante vol regime", ""]
    lines += [
        "| Regime | Coverage | N | Mean score | Mean radius |",
        "|---|---:|---:|---:|---:|",
    ]
    for y, c in res["conformal"]["coverage"]["dfl_adaptive_factor"][
        "by_regime"
    ].items():
        lines.append(
            f"| {y} | {pct(c['coverage'], 3)} | {c['n']} | {fmt(c['mean_score'])} | {fmt(c['mean_radius'])} |"
        )
    lines += ["", "## Optimizer's curse: forecast-realized optimism gap", ""]
    lines += [
        "| Strategy | Predicted gain %/yr | Realized gain %/yr | Optimism gap %/yr | t-stat | Realized/predicted | % predicted unrealized |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s, o in res["optimism"].items():
        lines.append(
            f"| {s} | {pct(o['predicted_gain_ann_pct'])} | {pct(o['realized_gain_ann_pct'])} | "
            f"{pct(o['optimism_gap_ann_pct'])} | {fmt(o['optimism_gap_t'])} | "
            f"{fmt(o['realized_to_predicted_ratio'])} | {pct(100 * o['share_predicted_unrealized'], 1)} |"
        )
    lines += ["", "## Oracle-μ regret (per-month, same w_prev, look-ahead)", ""]
    lines += [
        "| Strategy | Mean regret %/mo | Ann. regret % | Median %/mo | P90 %/mo | Worst %/mo |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, r in res["regret"].items():
        lines.append(
            f"| {s} | {pct(r['mean_regret_pct_month'], 3)} | {pct(r['ann_regret_pct'])} | "
            f"{pct(r['median_regret_pct_month'], 3)} | {pct(r['p90_regret_pct_month'], 3)} | "
            f"{pct(r['worst_regret_pct_month'], 3)} |"
        )
    lines += ["", "## Weight instability under forecast noise", ""]
    lines += [
        "| Strategy | Noise 1-way instability | Median | +5% signal sensitivity | Noise/signal | Calibration RMSE % | Perturb sigma % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s, v in res["instability"].items():
        lines.append(
            f"| {s} | {pct(v['noise_one_way_instability'], 4)} | {pct(v['noise_one_way_instability_median'], 4)} | "
            f"{pct(v['signal_5pct_one_way_sensitivity'], 4)} | {fmt(v['noise_to_signal_ratio'], 3)} | "
            f"{pct(v['rmse_calibration_pct'])} | {pct(v['perturb_sigma_pct'])} |"
        )
    text = "\n".join(lines) + "\n"
    out = C.REPORTS / "generated_tables.md"
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
