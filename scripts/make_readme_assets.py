"""Generate README-only figures from the committed experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

res = json.loads((ART / "results.json").read_text(encoding="utf-8"))
perf = pd.read_csv(ART / "performance.csv").set_index("strategy")
returns = pd.read_csv(ART / "monthly_net_returns.csv", parse_dates=["date"]).set_index(
    "date"
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)

COLORS = {
    "equal_weight": "#1b9e77",
    "michaud": "#66a61e",
    "herc": "#7570b3",
    "hrp": "#666666",
    "mvo_robust_full_fixed": "#8c8c8c",
    "dfl_deterministic": "#d95f02",
    "mvo_plugin": "#1f78b4",
    "dfl_adaptive_calibrated": "#e7298a",
    "minvar_lw_linear": "#999999",
}

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), constrained_layout=True)

# A. Net Sharpe by strategy
order = [
    "minvar_lw_linear",
    "minvar_lw_nonlinear",
    "minvar_rmt",
    "black_litterman",
    "dfl_adaptive_calibrated",
    "mvo_robust_factor_fixed",
    "mvo_plugin",
    "dfl_deterministic",
    "mvo_robust_full_fixed",
    "hrp",
    "herc",
    "michaud",
    "equal_weight",
]
labels = {
    "minvar_lw_linear": "MinVar LW",
    "minvar_lw_nonlinear": "MinVar NL",
    "minvar_rmt": "MinVar RMT",
    "black_litterman": "Black–Litterman",
    "dfl_adaptive_calibrated": "DFL adaptive",
    "mvo_robust_factor_fixed": "Robust factor",
    "mvo_plugin": "Plug-in MVO",
    "dfl_deterministic": "DFL deterministic",
    "mvo_robust_full_fixed": "Robust full",
    "hrp": "HRP",
    "herc": "HERC",
    "michaud": "Michaud",
    "equal_weight": "1/N",
}
vals = [perf.loc[s, "sharpe"] for s in order]
cols = [COLORS.get(s, "#b3b3b3") for s in order]
ax = axes[0, 0]
ypos = np.arange(len(order))
ax.barh(ypos, vals, color=cols, height=0.72)
ax.set_yticks(ypos, [labels[s] for s in order])
for i, v in enumerate(vals):
    ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=8.5, color="#222222")
ax.axvline(0, color="#444444", linewidth=0.8)
ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel("Annualized net Sharpe ratio (94 test months)")
ax.set_title("A. 1/N and hierarchical baselines lead; DFL adaptive is null")
ax.grid(axis="x", alpha=0.18)

# B. Cumulative growth excluding look-ahead oracle
ax = axes[0, 1]
plot_order = [
    ("equal_weight", "1/N"),
    ("michaud", "Michaud"),
    ("herc", "HERC"),
    ("dfl_deterministic", "DFL deterministic"),
    ("mvo_plugin", "Plug-in MVO"),
    ("dfl_adaptive_calibrated", "DFL adaptive (conformal)"),
    ("minvar_lw_linear", "MinVar LW"),
]
for s, lab in plot_order:
    r = returns[s].to_numpy() / 100.0
    nav = np.cumprod(1.0 + r)
    lw = 2.2 if s in ("equal_weight", "dfl_adaptive_calibrated", "mvo_plugin") else 1.4
    ax.plot(returns.index, nav, label=lab, color=COLORS.get(s, "#888888"), linewidth=lw)
r_eq = returns["equal_weight"].to_numpy() / 100.0
ax.set_yscale("linear")
ax.set_ylabel("Growth of $1 (net of 10 bps costs)")
ax.set_title("B. Cumulative net growth (look-ahead oracle omitted)")
ax.legend(fontsize=8, loc="upper left", frameon=False, ncol=2)
ax.grid(alpha=0.18)
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:.1f}"))

# C. Sharpe vs turnover
ax = axes[1, 0]
all_names = [s for s in perf.index if s != "oracle_mu"]
for s in all_names:
    x = perf.loc[s, "avg_one_way_turnover"]
    y = perf.loc[s, "sharpe"]
    ax.scatter(
        x,
        y,
        s=58,
        color=COLORS.get(s, "#b3b3b3"),
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
label_offsets = {
    "equal_weight": (0.006, 0.010),
    "michaud": (0.005, -0.040),
    "herc": (-0.012, 0.020),
    "hrp": (0.005, -0.042),
    "mvo_robust_full_fixed": (-0.030, 0.022),
    "dfl_deterministic": (0.006, 0.010),
    "mvo_plugin": (0.006, -0.035),
    "dfl_adaptive_calibrated": (-0.012, -0.055),
    "minvar_lw_linear": (0.006, -0.045),
}
for s, (dx, dy) in label_offsets.items():
    x = perf.loc[s, "avg_one_way_turnover"]
    y = perf.loc[s, "sharpe"]
    ax.text(x + dx, y + dy, labels[s], fontsize=8, color="#222222")
ax.set_xlabel("Average one-way monthly turnover")
ax.set_ylabel("Annualized net Sharpe ratio")
ax.set_title("C. Common 0.30 L1 cap; realized one-way turnover differs")
ax.grid(alpha=0.18)
ax.set_xlim(-0.005, 0.17)
ax.set_ylim(0.48, 0.93)

# D. Conformal coverage by year
ax = axes[1, 1]
by_year = res["conformal"]["coverage"]["dfl_adaptive_factor"]["by_year"]
years = sorted(by_year)
cov = [by_year[y]["coverage"] for y in years]
ax.plot(
    years,
    cov,
    marker="o",
    color="#e7298a",
    linewidth=2.2,
    label="Factor coverage (realized-return residual)",
)
ax.axhline(0.90, color="#222222", linestyle="--", linewidth=1.2, label="Nominal 90%")
ax.fill_between(years, 0.0, cov, color="#e7298a", alpha=0.08)
ax.set_ylim(0.0, 1.06)
ax.set_ylabel("Empirical coverage")
ax.set_title("D. Factor coverage 96.8%; full-space coverage 0%; radius constant")
ax.legend(fontsize=8, loc="lower right", frameon=False)
ax.grid(alpha=0.18)

fig.suptitle(
    "Calibrated Allocation — pre-registered out-of-sample evidence (2019-01 to 2026-10, 50 US large caps)",
    fontsize=13,
    fontweight="bold",
)
fig.savefig(ASSETS / "headline_results.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Wrote", ASSETS / "headline_results.png")
