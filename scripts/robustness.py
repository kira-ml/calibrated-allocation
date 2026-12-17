"""Post-hoc robustness: subperiod Sharpe ratios from saved monthly net returns."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from calibrated_allocation import config as C
from calibrated_allocation.data import load_dataset, split_indices
from calibrated_allocation.metrics import performance_stats


def main() -> None:
    ret = pd.read_csv(
        C.ARTIFACTS / "monthly_net_returns.csv", parse_dates=["date"]
    ).set_index("date")
    data = load_dataset()
    te = split_indices(data["dates"])["test"]
    rf = pd.Series(data["rf_next"][te], index=data["dates"][te])
    rf = rf.reindex(ret.index)
    windows = {
        "full": np.ones(len(ret), dtype=bool),
        "excl_2020_2021": ~ret.index.year.isin([2020, 2021]),
        "excl_covid_crash": ~(
            (ret.index >= "2020-02-01") & (ret.index <= "2020-12-31")
        ),
        "first_half_2019_2022": ret.index.year <= 2022,
        "second_half_2023_2026": ret.index.year >= 2023,
    }
    out = {}
    for wname, mask in windows.items():
        out[wname] = {"n": int(mask.sum())}
        for col in ret.columns:
            if (
                col.startswith("dfl_adaptive")
                or col.startswith("mvo_plugin")
                or col
                in (
                    "equal_weight",
                    "minvar_lw_linear",
                    "hrp",
                    "dfl_deterministic",
                    "oracle_mu",
                )
            ):
                st = performance_stats(
                    ret.loc[mask, col].to_numpy(), rf.loc[mask].to_numpy()
                )
                out[wname][col] = {
                    "sharpe": st["sharpe"],
                    "ann_geometric_return_pct": st["ann_geometric_return_pct"],
                }
        a = (
            ret.loc[mask, "dfl_adaptive_calibrated"].to_numpy()
            - rf.loc[mask].to_numpy()
        )
        b = ret.loc[mask, "mvo_plugin"].to_numpy() - rf.loc[mask].to_numpy()
        if len(a) > 2 and a.std() > 0 and b.std() > 0:
            out[wname]["delta_sharpe_dfl_adaptive_vs_plugin"] = float(
                a.mean() * 12 / (a.std(ddof=1) * np.sqrt(12))
                - b.mean() * 12 / (b.std(ddof=1) * np.sqrt(12))
            )
    (C.ARTIFACTS / "robustness.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
