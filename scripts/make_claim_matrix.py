"""Generate reports/claim_evidence_matrix.md from final artifacts."""

from __future__ import annotations

import json

from calibrated_allocation import config as C


def load(name):
    p = C.ARTIFACTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(x, d=3):
    if x is None:
        return "—"
    return f"{x:.{d}f}"


def pct(x, d=2):
    if x is None:
        return "—"
    return f"{x:.{d}f}%"


def ci_status(b):
    lo, hi = b["delta_sharpe_ci95"]
    if lo > 0 and b["delta_sharpe"] > 0:
        return "Supported"
    if hi < 0 and b["delta_sharpe"] < 0:
        return "Rejected"
    return "Inconclusive"


def main():
    res = load("results.json")
    over = load("overfit_diagnostic.json")
    syn = load("curse_synthetic.json")
    rob = load("robustness.json")
    boot = res["bootstrap"]
    perf = res["performance"]
    cov = res["conformal"]["coverage"]
    opt = res["optimism"]
    inst = res["instability"]
    fq = res["forecast_quality"]

    p = boot["dfl_adaptive_vs_plugin"]
    pd_ = boot["dfl_deterministic_vs_plugin"]
    rows = []
    rows.append(
        f"| C1 | DFL-adaptive (conformal) vs plug-in MVO: net Sharpe difference | Observed | "
        f"`bootstrap.dfl_adaptive_vs_plugin` | {ci_status(p)} | ΔSharpe {fmt(p['delta_sharpe'])}; "
        f"95% CI [{fmt(p['delta_sharpe_ci95'][0])}, {fmt(p['delta_sharpe_ci95'][1])}]; "
        f"P(Δ>0) {fmt(p['delta_sharpe_prob_gt0'])}; Δann excess {pct(p['delta_ann_excess_return_pct'])} | "
        f"Paired block bootstrap; single survivor universe/path |"
    )
    rows.append(
        f"| C2 | DFL deterministic vs plug-in MVO: net Sharpe difference | Observed | "
        f"`bootstrap.dfl_deterministic_vs_plugin` | {ci_status(pd_)} | ΔSharpe {fmt(pd_['delta_sharpe'])}; "
        f"95% CI [{fmt(pd_['delta_sharpe_ci95'][0])}, {fmt(pd_['delta_sharpe_ci95'][1])}]; "
        f"P(Δ>0) {fmt(pd_['delta_sharpe_prob_gt0'])} | Same as C1 |"
    )
    if "mvo_plugin" in opt:
        o = opt["mvo_plugin"]
        status = (
            "Supported"
            if (o["optimism_gap_ann_pct"] > 0 and (o["optimism_gap_t"] or 0) > 1.64)
            else ("Rejected" if o["optimism_gap_ann_pct"] <= 0 else "Inconclusive")
        )
        rows.append(
            f"| C3 | Plug-in MVO forecast-realized optimism gap (empirical optimizer's-curse proxy) | Observed | "
            f"`optimism.mvo_plugin` | {status} | Predicted gain {pct(o['predicted_gain_ann_pct'])}/yr; "
            f"realized {pct(o['realized_gain_ann_pct'])}/yr; gap {pct(o['optimism_gap_ann_pct'])}/yr; t {fmt(o['optimism_gap_t'])} | "
            f"Realized return is noisy proxy for true μ; early-stopped MSE forecasts near zero |"
        )
    c = cov["dfl_adaptive_factor"]
    status_c = (
        "Supported"
        if c["coverage"] >= 0.85
        else ("Rejected" if c["coverage"] < 0.75 else "Inconclusive")
    )
    rows.append(
        f"| C4 | Adaptive conformal radius covers projected factor error at ~90% nominal | Observed (test) + Derived (finite-sample under exchangeability) | "
        f"`conformal.coverage.dfl_adaptive_factor` | {status_c} | Test coverage {fmt(c['coverage'])} (n={c['n']}); mean score {fmt(c['mean_score'])}; mean radius {fmt(c['mean_radius'])} | "
        f"Exchangeability violated by regime shift; marginal not conditional |"
    )
    cf = cov["dfl_adaptive_full_score_under_factor_radius"]
    rows.append(
        f"| C5 | Factor-projected radius does NOT cover the full 50-d parameter | Observed | "
        f"`conformal.coverage.dfl_adaptive_full_score_under_factor_radius` | Supported limitation | Full-space coverage under factor radius {fmt(cf['coverage'])}; mean full score {fmt(cf['mean_score'])} vs radius {fmt(cf['mean_radius'])} | "
        f"Full-space baseline covers its own score at {fmt(cov['mvo_plugin_fixed_full']['coverage'])} |"
    )
    fr = perf["mvo_robust_full_fixed"]
    eq = perf["equal_weight"]
    mv = perf["minvar_lw_linear"]
    rows.append(
        f"| C6 | Full-dimensional conformal robust MVO is conservative / near risk-only portfolio | Observed | "
        f"`performance.mvo_robust_full_fixed` | Descriptive (collapse check) | Sharpe {fmt(fr['sharpe'])}; turnover {fmt(fr['avg_one_way_turnover'])}; effective N {fmt(fr['avg_effective_n'], 1)}; compare 1/N N={fmt(eq['avg_effective_n'], 1)}, minVar N={fmt(mv['avg_effective_n'], 1)} | "
        f"Full radius quantile {fmt(res['conformal']['fixed_full']['quantile'])} |"
    )
    if "mvo_plugin" in inst and "dfl_adaptive_calibrated" in inst:
        ip = inst["mvo_plugin"]["noise_one_way_instability"]
        ia = inst["dfl_adaptive_calibrated"]["noise_one_way_instability"]
        status_i = "Supported" if ia < ip else "Rejected"
        rows.append(
            f"| C7 | DFL-adaptive reduces weight instability to forecast noise vs plug-in MVO | Observed | "
            f"`instability.*` | {status_i} | Noise one-way instability: plugin {fmt(ip, 4)}, DFL-adaptive {fmt(ia, 4)}, DFL-det {fmt(inst['dfl_deterministic']['noise_one_way_instability'], 4)} | "
            f"Perturbation sigma = {fmt(res['meta']['experiment_config']['perturbation_scale'])}×RMSE; exploratory local-scale check in `instability_local.json` if present |"
        )
    rows.append(
        f"| C8 | Out-of-sample forecast skill (descriptive control) | Observed | `forecast_quality` | Descriptive | "
        f"MSE test R² {fmt(fq['mse']['test']['r2_zero_benchmark'], 4)}, rank IC {fmt(fq['mse']['test']['mean_rank_ic'], 4)}; "
        f"DFL-det R² {fmt(fq['dfl_deterministic']['test']['r2_zero_benchmark'], 4)}, IC {fmt(fq['dfl_deterministic']['test']['mean_rank_ic'], 4)}; "
        f"DFL-ad R² {fmt(fq['dfl_adaptive']['test']['r2_zero_benchmark'], 4)}, IC {fmt(fq['dfl_adaptive']['test']['mean_rank_ic'], 4)} | "
        f"Cross-sectional monthly signal is small |"
    )
    if over:
        b = over["lambda_1"]
        sc = over["shrinkage_curve"]
        best_lam = max(sc, key=lambda k: sc[k]["sharpe"])
        rows.append(
            f"| C9 | Overfit 400-epoch MSE plug-in shows large optimism gap; shrinkage helps (exploratory) | Observed | "
            f"`overfit_diagnostic.json` | Exploratory | Overfit plug-in Sharpe {fmt(b['sharpe'])}, predicted gain {pct(b['predicted_gain_ann_pct'])}/yr, realized {pct(b['realized_gain_ann_pct'])}/yr, gap {pct(b['optimism_gap_ann_pct'])}/yr; best shrink λ={best_lam} Sharpe {fmt(sc[best_lam]['sharpe'])} | "
            f"Post-hoc test-set diagnostic, not confirmatory; ridge plug-in Sharpe {fmt(over['ridge_plugin']['stats']['sharpe'])} |"
        )
    if syn:
        central = syn["by_rho"].get("0.0050")
        if central:
            rows.append(
                f"| C10 | Synthetic DGP at ρ=0.005: share of plug-in claimed gain that is illusory | Derived (assumed DGP) | "
                f"`curse_synthetic.json` | Illustrative | {pct(100 * central['share_claimed_gain_illusory'], 1)} of claimed gain illusory; curse share of oracle gain {pct(100 * central['curse_share_of_oracle_gain'], 1)}; best λ={central['best_lambda_utility']} | "
                f"Assumption-calibrated Gaussian DGP, not an estimate of real-world effect |"
            )
    lines = [
        "# Claim–Evidence Matrix (final)",
        "",
        "Each row maps a material claim to its artifact, label, verdict status, size/uncertainty, and the limitation that governs interpretation. Claim labels: observed, derived, inferred, assumed.",
        "",
        "| ID | Claim | Label | Evidence / location | Status | Effect size and uncertainty | Key limitation / independence |",
        "|---|---|---|---|---|---|---|",
    ] + rows
    if rob:
        lines += [
            "",
            "## Subperiod robustness (post-hoc, descriptive)",
            "",
            "| Window | N | DFL-adaptive Sharpe | Plug-in Sharpe | ΔSharpe |",
            "|---|---:|---:|---:|---:|",
        ]
        for w, v in rob.items():
            a = v.get("dfl_adaptive_calibrated", {})
            b = v.get("mvo_plugin", {})
            lines.append(
                f"| {w} | {v['n']} | {fmt(a.get('sharpe'))} | {fmt(b.get('sharpe'))} | {fmt(v.get('delta_sharpe_dfl_adaptive_vs_plugin'))} |"
            )
    (C.REPORTS / "claim_evidence_matrix.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("Wrote reports/claim_evidence_matrix.md")


if __name__ == "__main__":
    main()
