"""Print compact key numbers from results.json for report writing."""

import json

from calibrated_allocation import config as C

res = json.loads((C.ARTIFACTS / "results.json").read_text(encoding="utf-8"))
print(
    "META",
    {
        k: res["meta"][k]
        for k in ("git_commit", "run_date", "seed", "test_months", "n_assets")
    },
)
print("SPLITS", res["meta"]["splits"])
print("TRAINING", json.dumps(res["training"], indent=2))
print("\nFORECAST QUALITY (test):")
for m, splits in res["forecast_quality"].items():
    print(m, splits["test"])
print("\nPERFORMANCE sorted by Sharpe:")
rows = sorted(
    res["performance"].items(),
    key=lambda kv: -(kv[1]["sharpe"] if kv[1]["sharpe"] is not None else -99),
)
for s, r in rows:
    print(
        f"{s:28s} Sharpe {r['sharpe']:6.3f} ret {r['ann_geometric_return_pct']:6.2f}% vol {r['ann_vol_pct']:5.2f}% DD {r['max_drawdown_pct']:6.2f}% CVaR {r['cvar_5pct_month']:6.2f} TO {r.get('avg_one_way_turnover', float('nan')):.3f} EffN {r.get('avg_effective_n', float('nan')):.1f}"
    )
print("\nBOOTSTRAP:")
for k, b in res["bootstrap"].items():
    print(
        f"{k:36s} dSharpe {b['delta_sharpe']:+.3f} CI [{b['delta_sharpe_ci95'][0]:+.3f},{b['delta_sharpe_ci95'][1]:+.3f}] P>0 {b['delta_sharpe_prob_gt0']:.3f} dRet {b['delta_ann_excess_return_pct']:+.2f}% CI [{b['delta_ann_excess_return_ci95'][0]:+.2f},{b['delta_ann_excess_return_ci95'][1]:+.2f}]"
    )
print("\nCOVERAGE:")
for k, v in res["conformal"]["coverage"].items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ("by_year", "by_regime")})
print(
    "ADAPTIVE BY YEAR", res["conformal"]["coverage"]["dfl_adaptive_factor"]["by_year"]
)
print(
    "ADAPTIVE BY REGIME",
    res["conformal"]["coverage"]["dfl_adaptive_factor"]["by_regime"],
)
print(
    "CONFORMAL PARAMS",
    {k: res["conformal"][k] for k in ("fixed_full", "fixed_factor", "adaptive")},
)
print("CALIB DIAG", res["conformal"]["calibration_diagnostics"])
print("\nOPTIMISM:")
for s, o in res["optimism"].items():
    print(s, {k: round(v, 4) if isinstance(v, float) else v for k, v in o.items()})
print("\nREGRET:")
for s, r in res["regret"].items():
    print(
        f"{s:28s} mean {r['mean_regret_pct_month']:.4f}%/mo ann {r['ann_regret_pct']:.2f}% median {r['median_regret_pct_month']:.4f} p90 {r['p90_regret_pct_month']:.4f}"
    )
print("\nINSTABILITY:")
for s, v in res["instability"].items():
    print(s, {k: round(vv, 4) if isinstance(vv, float) else vv for k, vv in v.items()})
